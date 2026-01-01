import os
from PIL import Image
import numpy as np
import sys

# Try to import tqdm for nice progress bar
try:
    from tqdm import tqdm
except ImportError:
    print("For better appearance install tqdm: pip install tqdm")
    # If library is not available, create a simple replacement so code doesn't crash
    def tqdm(iterable, **kwargs): return iterable

try:
    from simple_lama_inpainting import SimpleLama
except ImportError:
    print("Error: Library 'simple_lama_inpainting' not found. Please install it.")
    exit()

# --- Settings ---
INPUT_DIR = "toInpating"
OUTPUT_DIR = "output_inpainted"

# --- NEW SETTINGS ---
INPAINT_EVERY_N_FRAME = 4 
INPAINTED_SUFFIX = "+"    
# --- End of NEW Settings ---

# Create LaMa instance
print("Loading LaMa model...")
simple_lama = SimpleLama()
print("LaMa model loaded.")

# Create output folder
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Get list of PNG files
png_files = sorted([f for f in os.listdir(INPUT_DIR) if f.lower().endswith('.png')])

print(f"Found {len(png_files)} PNG files.")
print(f"Mode: Inpainting every {INPAINT_EVERY_N_FRAME}th frame.")
print("-" * 60)

# --- MAIN CYCLE WITH TQDM ---
# tqdm automatically wraps the list and draws a progress bar
for index, filename in enumerate(tqdm(png_files, desc="Processing", unit="frame", ncols=100)):
    
    input_path = os.path.join(INPUT_DIR, filename)
    base_name, extension = os.path.splitext(filename)

    # Logic to determine: should we process this frame?
    is_inpainted = (index % INPAINT_EVERY_N_FRAME == 0)
    
    if is_inpainted:
        # --- INPAINTING ---
        output_filename = f"{base_name}{INPAINTED_SUFFIX}{extension}"
        output_path = os.path.join(OUTPUT_DIR, output_filename)
        
        try:
            image_with_alpha = Image.open(input_path).convert("RGBA")
            R, G, B, A = image_with_alpha.split()
            alpha_np = np.array(A)
            mask_np = np.where(alpha_np < 255, 255, 0).astype(np.uint8)
            mask_image = Image.fromarray(mask_np, mode='L') 
            rgb_image = image_with_alpha.convert("RGB") 
            
            result_image = simple_lama(rgb_image, mask_image)
            result_image.save(output_path)

        except Exception as e:
            # tqdm.write allows outputting messages without breaking the progress bar
            tqdm.write(f"!!! INPAINTING ERROR for file {filename}: {e}")
            
    else:
        # --- COPYING ---
        output_path = os.path.join(OUTPUT_DIR, filename)
        
        try:
            original_image = Image.open(input_path)
            original_image.save(output_path)

        except Exception as e:
            tqdm.write(f"!!! COPY ERROR for file {filename}: {e}")

print("-" * 60)
print("Processing completed.")