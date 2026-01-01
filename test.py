import os
import numpy as np
from PIL import Image
from simple_lama_inpainting import SimpleLama

# Path to your specific frame
IMAGE_PATH = r"m:\Projects\Video\TI-ITD2512005\Videos eclipse cross technical and sales\26MY_ECLIPSE_CROSS_BEV_HOW-TO_03_Motors App_1920x1080_proxy_Mid-Resolution-MP4\seq_00017.png"
# Where to save the result for checking
DEBUG_OUTPUT = "test_result_17.png"

def test_single_frame():
    if not os.path.exists(IMAGE_PATH):
        print(f"❌ File not found at path: {IMAGE_PATH}")
        return

    print("🚀 Loading LaMa model...")
    simple_lama = SimpleLama()

    print(f"📸 Opening frame: {os.path.basename(IMAGE_PATH)}")
    img_rgba = Image.open(IMAGE_PATH).convert("RGBA")
    
    # Split into channels
    r, g, b, a = img_rgba.split()
    alpha_np = np.array(a)

    # 1. Check for transparency
    holes_count = np.sum(alpha_np < 255)
    if holes_count == 0:
        print("⚠️ WARNING: Frame has no transparent areas (Alpha is always 255). LaMa won't do anything.")
        return
    print(f"🔍 Transparent pixels found: {holes_count}")

    # 2. Create mask for LaMa (white - where the hole is)
    mask_np = np.where(alpha_np < 255, 255, 0).astype(np.uint8)
    mask_image = Image.fromarray(mask_np, mode='L')
    
    # 3. Prepare RGB
    rgb_image = img_rgba.convert("RGB")

    print("🧠 Running Inpainting (this may take a few seconds)...")
    try:
        result_rgb = simple_lama(rgb_image, mask_image)
        
        # 4. Create new full alpha (opaque) to see the result
        new_alpha = Image.new("L", img_rgba.size, 255)
        final_result = Image.merge("RGBA", (*result_rgb.split(), new_alpha))

        # 5. Save
        final_result.save(DEBUG_OUTPUT)
        print(f"✅ SUCCESS! Result saved as: {os.path.abspath(DEBUG_OUTPUT)}")
        print("Open this file and check if the empty space is filled with background.")

    except Exception as e:
        print(f"❌ Error during processing: {e}")

if __name__ == "__main__":
    test_single_frame()