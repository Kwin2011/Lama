import os
from pipeline_manager import PipelineManager
# import glob
# from tkinter import filedialog
# from tkinter import Tk

def main():
    """Main function for defining paths and starting the pipeline."""
    
    # ----------------------------------------------------
    # 1. DEFINE INPUT DATA HERE
    # ----------------------------------------------------
    
    # INPUT FILES (Activate all required files)
    input_files = [
            # r"m:\Projects\Video\TI-\Videos eclipse cross technical and sales\Electrochromic Glass Roof Eclipse Cross MY26 edited.mp4",
            # r"m:\Projects\Video\TI-\Videos eclipse cross technical and sales\26MY_ECLIPSE_CROSS_BEV_HOW-TO_03_Motors App_1920x1080_proxy_Mid-Resolution-MP4.mp4",
            # r"m:\Projects\Video\TI-\Videos eclipse cross technical and sales\26MY_ECLIPSE_CROSS_BEV_HOW-TO_04_Ev_Driving_Tips_1920x1080_proxy_Mid-Resolution-MP4.mp4",
            # r"m:\Projects\Video\TI-\Videos eclipse cross technical and sales\Charging.mp4",
            # r"m:\Projects\Video\TI-\Videos eclipse cross technical and sales\Next-Generation Eclipse Cross - TRAINING_01_Ev_Technology_1920x1080.mp4",
            
            # # NEW FILES added from your list:
            # r"m:\Projects\Video\TI-\Videos eclipse cross technical and sales\Next-Generation Eclipse Cross - HOW-TO_05_Adas_Highlights_1920x1080.mp4",

            # r"m:\Projects\Video\TI-\Videos eclipse cross technical and sales\Next-Generation Eclipse Cross_Infotainment.mp4",
            # r"m:\Projects\Video\TI-\Videos eclipse cross technical and sales\Next_Generation Eclipse Cross_V2L.mp4",
            r"M:\Jun-Sep-25\ESTIMATES\Tetrapak\Done\IT-CT-90143-05\IT-CT-90143-05.aep_AME\DIMC Working Principle_compressed.mov"
    ]
    
    # BASE OUTPUT DIRECTORY 
    # (where folders will be created: [BASE_DIR]/[VIDEO_NAME]/seq_00001.png)
    base_output_directory = r"M:\Jun-Sep-25\ESTIMATES\Tetrapak\Done\IT--CT-90143-05\IT--CT-90143-05.aep_AME\new"

    # ----------------------------------------------------

    if not input_files:
        print("Error: No files selected. Terminating.")
        return
        
    if not base_output_directory or not os.path.isdir(base_output_directory):
        print(f"Error: Output directory '{base_output_directory}' is invalid or doesn't exist.")
        return

    # Start processing
    manager = PipelineManager(input_files, base_output_directory)
    manager.start_processing()

if __name__ == "__main__":
    main()