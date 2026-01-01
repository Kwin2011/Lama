class ProgressTracker:
    """Tracks overall progress (by files) and current processing stage."""
    
    def __init__(self, total_files):
        self.total_files = total_files
        self.completed_files = 0
        self.current_file_status = "Waiting"
        self.current_file_stage = "Start"
        
    def update_file_status(self, filename: str, stage: str):
        """Updates status of specific file and current stage."""
        self.current_file_status = filename
        self.current_file_stage = stage
        
    def complete_file(self):
        """Mark current file as completed and increment counter."""
        self.completed_files += 1
        
    def get_overall_progress(self) -> float:
        """Calculate overall progress percentage (by completed files)."""
        if self.total_files == 0:
            return 0.0
        return (self.completed_files / self.total_files) * 100.0
    
    def display_progress(self):
        """Display nice text progress bar."""
        overall_perc = self.get_overall_progress()
        
        # Create progress bar (using █ symbol)
        filled_blocks = int(overall_perc // 10)
        bar = '█' * filled_blocks + '-' * (10 - filled_blocks)
        
        print("\n" + "="*80)
        print(f"*** Overall Progress: {overall_perc:.1f}% [{bar}] ({self.completed_files}/{self.total_files})")
        print(f"  * Current File: **{self.current_file_status}**")
        print(f"  * Current Stage: **{self.current_file_stage}**")
        print("="*80 + "\n")