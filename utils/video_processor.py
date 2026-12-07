import cv2
import time
import numpy as np

class VideoProcessor:
    def __init__(self, fps=30):
        self.fps = fps
        self.frame_count = 0
    
    def process_video(self, video_path, process_func, output_path=None):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or self.fps  # some files report 0 FPS
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            processed_frame = process_func(frame)
            if writer:
                writer.write(processed_frame)
            self.frame_count += 1
        cap.release()
        if writer:
            writer.release()
