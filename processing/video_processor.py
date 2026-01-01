import os
import subprocess
import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm as internal_tqdm # For internal progress

# --- CONSTANT SETTINGS ---
SEQUENCE_NAME = "seq" # Fixed name for PNG sequence

# --- SETTINGS FOR SUBTITLE REMOVAL (YOUR LOGIC) ---
REFERENCE_4K = (3840, 2160) 
CROP_AREA_REF = (990, 1840, 2846, 2088) # RELATIVE TO 4K
LOWER_WHITE = np.array([200, 100, 100]) # Lab
UPPER_WHITE = np.array([255, 155, 155]) # Lab
KERNEL_SIZE = 4
ITERATIONS = 6 
# -----------------------------------------------------------

def scale_coordinates(current_W, current_H, ref_W, ref_H, crop_ref):
    """Scales fixed coordinates according to the current image size."""
    L_ref, T_ref, R_ref, B_ref = crop_ref
    scale_x = current_W / ref_W
    scale_y = current_H / ref_H
    
    L_scaled = int(L_ref * scale_x)
    T_scaled = int(T_ref * scale_y)
    R_scaled = int(R_ref * scale_x)
    B_scaled = int(B_ref * scale_y)
    
    L_scaled = max(0, L_scaled)
    T_scaled = max(0, T_scaled)
    R_scaled = min(current_W, R_scaled)
    B_scaled = min(current_H, B_scaled)
    
    return (L_scaled, T_scaled, R_scaled, B_scaled)


class VideoProcessor:
    """Manages preparation of a single video file (MP4 -> PNG sequence) and subtitle removal."""
    
    def __init__(self, input_path: str, base_output_dir: str):
        self.input_path = input_path
        self.filename_stem = os.path.splitext(os.path.basename(input_path))[0]
        
        # Create separate folder for result with MP4 filename
        self.output_dir = os.path.join(base_output_dir, self.filename_stem) 
        os.makedirs(self.output_dir, exist_ok=True)
        
    def convert_to_png_sequence(self) -> bool:
        """Converts MP4 to PNG frame sequence with fixed name `seq_`."""
        
        # Pattern: [output_dir]/seq_00001.png
        output_pattern = os.path.join(self.output_dir, f"{SEQUENCE_NAME}_%05d.png") 
        print(f"  -> Converting to {self.output_dir}\\{SEQUENCE_NAME}_%05d.png ...")
        
        # 'rgba' format is required for your masking logic
        command = [
            'ffmpeg', '-i', self.input_path,
            '-pix_fmt', 'rgba', 
            output_pattern
        ]
        
        try:
            # Run FFmpeg
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        except (subprocess.CalledProcessError, FileNotFoundError):
            print(f"  !!! FFmpeg error. Check installation.")
            return False

    def remove_subtitles_and_mask(self) -> bool:
        """
        Step 2: Applies logic to find white color in fixed zone,
        makes found pixels transparent (RGB=0, Alpha=0).
        """
        
        # Search only files matching sequence pattern
        png_files = sorted([f for f in os.listdir(self.output_dir) 
                            if f.startswith(SEQUENCE_NAME) and f.lower().endswith('.png')])
        
        if not png_files:
            print("  !!! No PNG frames found for subtitle removal.")
            return False

        print(f"  -> Starting subtitle removal from {len(png_files)} frames...")
        
        # internal_tqdm for displaying internal progress
        for filename in internal_tqdm(png_files, desc="Removing subtitles", unit="frame", ncols=100):
            input_path = os.path.join(self.output_dir, filename)
            
            try:
                original_img = Image.open(input_path).convert("RGBA")
                W, H = original_img.size
                
                # Step 1: Scale coordinates
                L_c, T_c, R_c, B_c = scale_coordinates(W, H, REFERENCE_4K[0], REFERENCE_4K[1], CROP_AREA_REF)
                if R_c <= L_c or B_c <= T_c: continue

                # Step 2: Subtitle detection (Mask)
                full_img_cv = np.array(original_img.convert('RGB'))
                full_img_lab = cv2.cvtColor(full_img_cv, cv2.COLOR_RGB2LAB)
                full_mask = np.zeros((H, W), dtype=np.uint8) 

                cropped_lab = full_img_lab[T_c:B_c, L_c:R_c]
                mask_sub = cv2.inRange(cropped_lab, LOWER_WHITE, UPPER_WHITE)
                
                kernel = np.ones((KERNEL_SIZE, KERNEL_SIZE), np.uint8)
                mask_dilated = cv2.dilate(mask_sub, kernel, iterations=ITERATIONS)
                full_mask[T_c:B_c, L_c:R_c] = mask_dilated

                # Step 3: "Clean" removal (Clean Alpha)
                data = np.array(original_img)
                pixels_to_remove = (full_mask == 255)

                # Paint BLACK (RGB=0) and make TRANSPARENT (Alpha=0)
                data[..., :3][pixels_to_remove] = 0 
                data[..., 3][pixels_to_remove] = 0 

                final_img = Image.fromarray(data)
                final_img.save(input_path, "PNG") # Save back to same file

            except Exception as e:
                # Use print to avoid conflict with internal_tqdm
                print(f"\n!!! MASKING ERROR for file {filename}: {e}")
                return False
                
        return True