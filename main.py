import argparse
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))


def run_image(detector, input_path, output_path):
    import cv2
    image = cv2.imread(input_path)
    if image is None:
        sys.exit(f"Could not read image: {input_path}")
    detections = detector.detect(image)
    for det in detections:
        print(f"  {det['class_name']:<12} {det['confidence']:.0%}  bbox={det['bbox']}")
    print(f"Found {len(detections)} object(s)")
    output_path = output_path or str(Path(input_path).with_name(Path(input_path).stem + "_detected.jpg"))
    cv2.imwrite(output_path, detector.draw(image, detections))
    print(f"Saved: {output_path}")


def run_stream(detector, source, output_path=None, show=True):
    import cv2
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"Could not open video source: {source}")
    writer = None
    if output_path:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    print("Press 'q' in the window to quit")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        detector.draw(frame, detector.detect(frame))
        if writer:
            writer.write(frame)
        if show:
            cv2.imshow('Vehicle Recognition', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    cap.release()
    if writer:
        writer.release()
        print(f"Saved: {output_path}")
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description='Vehicle Recognition System')
    parser.add_argument('--mode', choices=['api', 'webcam', 'video', 'image'],
                       default='api', help='Run mode')
    parser.add_argument('--input', help='Input file path (image / video modes)')
    parser.add_argument('--output', help='Output file path')
    parser.add_argument('--camera', type=int, default=0, help='Webcam index (webcam mode)')
    parser.add_argument('--host', default='0.0.0.0', help='API host')
    parser.add_argument('--port', type=int, default=8000, help='API port')
    
    args = parser.parse_args()
    
    if args.mode == 'api':
        from api.app import app
        import uvicorn
        print(f'🚀 Starting API at http://{args.host}:{args.port}  (docs: /docs)')
        uvicorn.run(app, host=args.host, port=args.port)
        return

    if args.mode in ('image', 'video') and not args.input:
        parser.error(f"--input is required for --mode {args.mode}")

    from real_detector import RealVehicleDetector
    detector = RealVehicleDetector()

    if args.mode == 'image':
        run_image(detector, args.input, args.output)
    elif args.mode == 'video':
        run_stream(detector, args.input, args.output)
    else:
        run_stream(detector, args.camera, args.output)

if __name__ == '__main__':
    main()
