import cv2
import os

def convert_mp4_to_png(video_path, output_folder):
    # Get filename without extension
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    
    # Create output folder for frames
    output_path = os.path.join(output_folder, f"{video_name}_frames")
    os.makedirs(output_path, exist_ok=True)
    
    # Open video file
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return

    frame_count = 0
    print(f"Starting video processing: {video_path}")
    
    while True:
        # Read next frame
        ret, frame = cap.read()
        
        # If frame not read (end of video), exit loop
        if not ret:
            break
        
        # Create filename (e.g., frame_00001.png)
        frame_filename = os.path.join(output_path, f"seq_{frame_count:05d}.png")
        
        # Save frame as PNG
        cv2.imwrite(frame_filename, frame)
        
        frame_count += 1
        
    # Release VideoCapture object
    cap.release()
    print(f"Successfully exported {frame_count} frames to folder: {output_path}")

# --- Usage ---
video_file = "m:\Projects\Video\TI-ITD2512005\Videos eclipse cross technical and sales\Electrochromic Glass Roof Eclipse Cross MY26 edited.mp4"  # Replace with your path
output_directory = "source" # Folder where subfolder with frames will be created

convert_mp4_to_png(video_file, output_directory)