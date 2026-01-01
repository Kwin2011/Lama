# test_lama_quick.py
"""
Quick test of LaMa functionality without video processing.
To verify that the models work correctly.
"""

import os
import sys
import numpy as np
from PIL import Image
import traceback


def check_imports():
    """Check all required imports."""
    print("="*80)
    print("IMPORT CHECK")
    print("="*80)
    
    imports_ok = True
    
    # List of required libraries
    required_modules = [
        ("numpy", "np"),
        ("PIL", "Image"),
        ("simple_lama_inpainting", "SimpleLama")
    ]
    
    for module_name, import_name in required_modules:
        try:
            if module_name == "PIL":
                __import__("PIL.Image")
            elif module_name == "simple_lama_inpainting":
                __import__(module_name)
            else:
                __import__(module_name)
            print(f"✅ {module_name}")
        except ImportError as e:
            print(f"❌ {module_name} - NOT FOUND")
            print(f"   Error: {e}")
            imports_ok = False
    
    print("-"*80)
    if imports_ok:
        print("✅ ALL IMPORTS SUCCESSFUL")
    else:
        print("❌ IMPORT PROBLEMS")
        print("Install missing libraries:")
        print("  pip install numpy pillow simple-lama-inpainting")
    
    return imports_ok


def create_test_image():
    """Create a test image with a transparent region."""
    print("\n" + "="*80)
    print("CREATING TEST IMAGE")
    print("="*80)
    
    size = 256
    print(f"Size: {size}x{size} pixels")
    
    # Create a blue gradient
    x = np.arange(size)
    y = np.arange(size)
    xx, yy = np.meshgrid(x, y)
    
    # RGBA image
    img_array = np.zeros((size, size, 4), dtype=np.uint8)
    
    # Gradient from red to green
    img_array[:, :, 0] = (xx * 255 // size).astype(np.uint8)  # R
    img_array[:, :, 1] = (yy * 255 // size).astype(np.uint8)  # G
    img_array[:, :, 2] = 150  # B (fixed)
    img_array[:, :, 3] = 255  # Full opacity
    
    # Create a transparent hole in the shape of a circle
    center = size // 2
    radius = 40
    y_indices, x_indices = np.ogrid[:size, :size]
    distance = np.sqrt((x_indices - center)**2 + (y_indices - center)**2)
    circle_mask = distance <= radius
    
    # Make the circle area transparent
    img_array[circle_mask, 3] = 0
    
    # Additional: rectangular hole
    rect_start = 50
    rect_size = 60
    img_array[rect_start:rect_start+rect_size, 
              rect_start:rect_start+rect_size, 3] = 0
    
    test_image = Image.fromarray(img_array, 'RGBA')
    
    # Calculate statistics
    alpha_np = np.array(test_image.split()[3])
    transparent_pixels = np.sum(alpha_np < 255)
    total_pixels = size * size
    
    print(f"Total pixels: {total_pixels}")
    print(f"Transparent pixels: {transparent_pixels} ({transparent_pixels/total_pixels*100:.1f}%)")
    print(f"Opaque pixels: {total_pixels - transparent_pixels}")
    
    return test_image


def run_lama_test():
    """Run the full LaMa test."""
    print("\n" + "="*80)
    print("RUNNING LAMA INPAINTING TEST")
    print("="*80)
    
    try:
        # Import LaMa after checking
        from simple_lama_inpainting import SimpleLama
        
        # 1. Create test image
        test_image = create_test_image()
        
        # 2. Prepare mask
        r, g, b, a = test_image.split()
        alpha_np = np.array(a)
        mask_np = np.where(alpha_np < 255, 255, 0).astype(np.uint8)
        mask_image = Image.fromarray(mask_np, mode='L')
        
        print(f"\nMask created:")
        print(f"  White pixels (to be filled): {np.sum(mask_np == 255)}")
        print(f"  Black pixels: {np.sum(mask_np == 0)}")
        
        # 3. Initialize model
        print("\nInitializing LaMa model...")
        lama = SimpleLama()
        print("✅ Model loaded")
        
        # 4. Convert to RGB (LaMa works with RGB)
        print("\nConverting image to RGB...")
        rgb_image = test_image.convert("RGB")
        
        # 5. Run inpainting
        print("Running inpainting...")
        print("This may take some time on first run (model download)...")
        result_rgb = lama(rgb_image, mask_image)
        print("✅ Inpainting completed")
        
        # 6. Check result
        print("\n" + "-"*80)
        print("RESULT CHECK")
        print("-"*80)
        
        result_array = np.array(result_rgb)
        print(f"Result size: {result_array.shape}")
        print(f"Data type: {result_array.dtype}")
        print(f"Value range: [{result_array.min()}, {result_array.max()}]")
        print(f"Mean value: {result_array.mean():.1f}")
        
        # Convert back to RGBA with full opacity
        print("\nCreating final RGBA image...")
        new_alpha = Image.new("L", test_image.size, 255)
        final_result = Image.merge("RGBA", (*result_rgb.split(), new_alpha))
        
        # 7. Save files
        print("\n" + "-"*80)
        print("SAVING FILES")
        print("-"*80)
        
        # Create output directory
        output_dir = "lama_test_results"
        os.makedirs(output_dir, exist_ok=True)
        
        # Save all files
        files_to_save = [
            ("01_input_rgba.png", test_image),
            ("02_mask.png", mask_image),
            ("03_input_rgb.jpg", rgb_image),
            ("04_output_rgb.jpg", result_rgb),
            ("05_output_rgba.png", final_result)
        ]
        
        for filename, img in files_to_save:
            filepath = os.path.join(output_dir, filename)
            img.save(filepath)
            print(f"  ✅ {filename}")
        
        print(f"\nAll files saved in folder: {output_dir}/")
        
        # 8. Show results summary
        print("\n" + "="*80)
        print("SUMMARY")
        print("="*80)
        print("✅ Test passed successfully!")
        print(f"\nFiles created: {len(files_to_save)}")
        print("Check the results folder to evaluate inpainting quality.")
        
        return True
        
    except Exception as e:
        print(f"\n❌ EXECUTION ERROR: {e}")
        print("\nError details:")
        traceback.print_exc()
        return False


def main():
    """Main test function."""
    print("\n" + "="*80)
    print("QUICK LAMA INPAINTING TEST")
    print("="*80)
    
    # Check Python version
    print(f"Python version: {sys.version}")
    
    # Check imports
    if not check_imports():
        print("\n❌ Cannot continue due to import problems.")
        return
    
    # Run main test
    success = run_lama_test()
    
    print("\n" + "="*80)
    if success:
        print("🎉 TEST COMPLETED SUCCESSFULLY!")
    else:
        print("💥 TEST COMPLETED WITH ERRORS")
    print("="*80)


if __name__ == "__main__":
    main()