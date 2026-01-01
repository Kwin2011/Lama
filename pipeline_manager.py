import os
import numpy as np
from PIL import Image
from tqdm import tqdm
from processing.video_processor import VideoProcessor, SEQUENCE_NAME

# Import LaMa
try:
    from simple_lama_inpainting import SimpleLama
except ImportError:
    print("Import error: simple-lama-inpainting not found. Install: pip install simple-lama-inpainting")
    exit()

# --- INPAINTING SETTINGS ---
INPAINT_EVERY_N_FRAME = 10 
# Suffix no longer needed as we're overwriting files for After Effects
# -------------------------------------

class PipelineManager:
    """Manages video file queue and coordinates processing."""
    
    def __init__(self, file_list: list[str], base_output_dir: str):
        self.file_list = file_list
        self.base_output_dir = base_output_dir
        
        print("Loading LaMa model...")
        self.simple_lama = SimpleLama() 
        print("LaMa model loaded.")

    def _run_lama_inpainting(self, processor: VideoProcessor) -> bool:
        png_dir = processor.output_dir
        png_files = sorted([f for f in os.listdir(png_dir) 
                            if f.startswith(SEQUENCE_NAME) and f.lower().endswith('.png')])
        
        if not png_files:
            return False

        print(f"  -> LaMa Inpainting: processing every {INPAINT_EVERY_N_FRAME}th frame...")

        for index, filename in enumerate(tqdm(png_files, desc="LaMa", unit="frame", ncols=100)):
            # Process only every N-th frame
            if index % INPAINT_EVERY_N_FRAME == 0:
                input_path = os.path.join(png_dir, filename)
                try:
                    # 1. Open file
                    img_rgba = Image.open(input_path).convert("RGBA")
                    r, g, b, a = img_rgba.split()
                    
                    # 2. Create mask: everything transparent (alpha < 255) becomes white (255) for LaMa
                    alpha_np = np.array(a)
                    if not np.any(alpha_np < 255):
                        # If no transparent pixels, skip frame
                        continue
                        
                    mask_np = np.where(alpha_np < 255, 255, 0).astype(np.uint8)
                    mask_image = Image.fromarray(mask_np, mode='L')
                    
                    # 3. Prepare RGB image (LaMa doesn't work with RGBA)
                    rgb_image = img_rgba.convert("RGB")
                    
                    # 4. RUN MODEL
                    result_rgb = self.simple_lama(rgb_image, mask_image)
                    
                    # 5. CREATE NEW ALPHA CHANNEL (fully opaque for inpainted area)
                    # We want the frame to become solid (no holes) after LaMa
                    new_alpha = Image.new("L", img_rgba.size, 255) 
                    
                    # Assemble final image (RGB from LaMa + full opacity)
                    final_result = Image.merge("RGBA", (*result_rgb.split(), new_alpha))
                    
                    # 6. Save with overwrite
                    final_result.save(input_path, "PNG")

                except Exception as e:
                    tqdm.write(f"!!! LaMa ERROR on frame {filename}: {e}")
        
        return True

    def start_processing(self):
        """Starts full processing pipeline for all files in queue."""
        
        total = len(self.file_list)
        print(f"Starting processing for {total} videos...")
        
        for i, filepath in enumerate(self.file_list):
            filename = os.path.basename(filepath)
            processor = VideoProcessor(filepath, self.base_output_dir)
            
            print("\n" + "="*80)
            print(f"*** VIDEO {i+1}/{total}: {filename} ***")
            print("="*80)

            # 1. MP4 -> PNG
            print("Stage 1/3: Video unpacking (FFmpeg)")
            if not processor.convert_to_png_sequence():
                continue 

            # 2. Subtitles -> Alpha 0
            # print("Stage 2/3: Subtitle masking")
            # if not processor.remove_subtitles_and_mask(): 
            #      continue

            # 3. LaMa
            print("Stage 3/3: Background restoration (LaMa)")
            if not self._run_lama_inpainting(processor):
                 continue

            print(f"✅ DONE: {filename}")
            
        print("\n" + "#"*80)
        print(" ALL TASKS COMPLETED SUCCESSFULLY!")
        print("#"*80)