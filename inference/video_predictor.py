import cv2
import numpy as np
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from .predictor import Predictor
from utils.video_processor import VideoProcessor
from utils.visualization import Visualizer
from data.dataset import VehicleDataset

class VideoPredictor:
    def __init__(self, model, detector=None, device='cpu', confidence_threshold=0.5):
        self.predictor = Predictor(model, device, confidence_threshold)
        self.visualizer = Visualizer()
        self.video_processor = VideoProcessor()
    
    def process_frame(self, frame):
        detections = []
        processed_frame = self.visualizer.draw_detections(frame, detections)
        return processed_frame, detections
    
    def process_video(self, video_path, output_path=None):
        if output_path is None:
            output_path = f"outputs/results/{Path(video_path).stem}_output.mp4"
        def process_func(frame):
            processed_frame, _ = self.process_frame(frame)
            return cv2.cvtColor(processed_frame, cv2.COLOR_RGB2BGR)
        self.video_processor.process_video(video_path, process_func, output_path)
    
    def process_webcam(self, camera_id=0):
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            print("❌ Could not open webcam")
            return
        print("Press 'q' to quit")
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            processed_frame, _ = self.process_frame(frame)
            cv2.imshow('Vehicle Recognition', cv2.cvtColor(processed_frame, cv2.COLOR_RGB2BGR))
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()
