import argparse
import cv2
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from inference.predictor import Predictor
from inference.video_predictor import VideoPredictor
from models.model_factory import ModelFactory

def main():
    parser = argparse.ArgumentParser(description='Run vehicle recognition inference')
    parser.add_argument('--mode', choices=['image', 'video', 'webcam'], required=True)
    parser.add_argument('--input', help='Input image or video path')
    parser.add_argument('--output', help='Output path')
    parser.add_argument('--weights', default='weights/best_model.pth', help='Model weights')
    parser.add_argument('--device', default='cuda', help='Device (cuda/cpu)')
    
    args = parser.parse_args()
    
    # Load model
    model = ModelFactory.load_model(args.weights, 'cnn', 42, args.device)
    
    if args.mode == 'image':
        # Image mode
        predictor = Predictor(model, args.device)
        result = predictor.predict_image(args.input)
        print(f"Prediction: {result['top_class']['class_name']} "
              f"({result['top_class']['confidence']:.3f})")
        print(f"Vehicle type: {result['vehicle_type']}")
        
    elif args.mode == 'video':
        # Video mode
        video_predictor = VideoPredictor(model, device=args.device)
        video_predictor.process_video(args.input, args.output)
        
    elif args.mode == 'webcam':
        # Webcam mode
        video_predictor = VideoPredictor(model, device=args.device)
        video_predictor.process_webcam()

if __name__ == "__main__":
    main()