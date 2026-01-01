import numpy as np
import cv2
from PIL import Image
import os
import glob

# --- 1. Folder and File Configuration ---
INPUT_DIR = "source"       # Input folder
OUTPUT_DIR = "toInpating"  # Output folder

# File types to search for
FILE_EXTENSIONS = ('*.png', '*.jpg', '*.jpeg')

# --- 2. Processing and Scaling Parameters ---

# Reference size (4K)
REFERENCE_4K = (3840, 2160) 

# Coordinates RELATIVE TO REFERENCE SIZE (3840x2160)
CROP_AREA_REF = (990, 1840, 2846, 2088) 

# White color range in Lab
LOWER_WHITE = np.array([200, 100, 100])
UPPER_WHITE = np.array([255, 155, 155])

# "Dilation" settings
KERNEL_SIZE = 4
ITERATIONS = 6 

# -----------------------------------------------------------------------------

def scale_coordinates(current_W, current_H, ref_W, ref_H, crop_ref):
    """
    Scales fixed cropping coordinates according to the current image size.
    """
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


def process_single_image(input_path, output_path, crop_area_ref, ref_size):
    """
    Processes a single image: finds subtitles and completely erases them 
    (RGB=0, Alpha=0) to avoid problems in After Effects.
    """
    try:
        # Open image
        original_img = Image.open(input_path).convert("RGBA")
        W, H = original_img.size
        
        print(f"     Size: {W}x{H}")

        # --- Step 1: Scaling coordinates ---
        ref_W, ref_H = ref_size
        L_c, T_c, R_c, B_c = scale_coordinates(W, H, ref_W, ref_H, crop_area_ref)
        
        # Validation
        if R_c <= L_c or B_c <= T_c:
            print(f"⚠️  Skip: invalid crop area.")
            return False

        # --- Step 2: Subtitle detection (Mask) ---
        full_img_cv = np.array(original_img.convert('RGB'))
        full_img_lab = cv2.cvtColor(full_img_cv, cv2.COLOR_RGB2LAB)
        
        # Empty mask for entire image
        full_mask = np.zeros((H, W), dtype=np.uint8) 

        # Extract area for analysis
        cropped_lab = full_img_lab[T_c:B_c, L_c:R_c]

        # Find white color
        mask_sub = cv2.inRange(cropped_lab, LOWER_WHITE, UPPER_WHITE)
        
        # Expand mask
        kernel = np.ones((KERNEL_SIZE, KERNEL_SIZE), np.uint8)
        mask_dilated = cv2.dilate(mask_sub, kernel, iterations=ITERATIONS)
        
        # Insert subtitle mask into full mask
        full_mask[T_c:B_c, L_c:R_c] = mask_dilated

        # --- Step 3: "Clean" removal (Clean Alpha) ---
        # Convert image to NumPy array for direct pixel editing
        data = np.array(original_img) # Array (Height, Width, 4 channels)

        # Find pixels where mask indicates subtitles (value 255)
        pixels_to_remove = (full_mask == 255)

        # PAINT THEM BLACK (R=0, G=0, B=0)
        # This is critical for After Effects!
        data[..., 0][pixels_to_remove] = 0 # Red
        data[..., 1][pixels_to_remove] = 0 # Green
        data[..., 2][pixels_to_remove] = 0 # Blue
        
        # MAKE THEM TRANSPARENT (Alpha=0)
        data[..., 3][pixels_to_remove] = 0 # Alpha

        # Create final image from array
        final_img = Image.fromarray(data)
        
        # Save
        final_img.save(output_path, "PNG")

        return True

    except Exception as e:
        print(f"❌ Error processing file {os.path.basename(input_path)}: {e}")
        return False


def batch_process_images():
    """Main function for batch processing."""
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    all_files = []
    for ext in FILE_EXTENSIONS:
        all_files.extend(glob.glob(os.path.join(INPUT_DIR, ext)))
    
    if not all_files:
        print(f"⚠️ Warning: No files found in folder '{INPUT_DIR}'.")
        return

    print(f"🤖 Found {len(all_files)} images...")
    
    processed_count = 0
    
    for input_file_path in all_files:
        filename = os.path.basename(input_file_path)
        
        # Form output filename
        # If planning to import into After Effects as a sequence,
        # simple numbering would be better here, but keeping as requested.
        base_name, _ = os.path.splitext(filename)
        output_file_path = os.path.join(OUTPUT_DIR, base_name + "_no_subs.png")
        
        print(f" -> {filename}...", end="\r")
        
        if process_single_image(input_file_path, output_file_path, CROP_AREA_REF, REFERENCE_4K):
            processed_count += 1
            
    print(f"\n--- Processing completed ---")
    print(f"✅ Successfully processed {processed_count} files.")
    print(f"Results saved in folder: {OUTPUT_DIR}")


# Run
if __name__ == "__main__":
    batch_process_images()