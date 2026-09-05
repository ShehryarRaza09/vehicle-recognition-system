import cv2
from ultralytics import YOLO
import numpy as np

model = YOLO('yolov8n.pt')

# Open video and skip to 5 seconds (150 frames at 30fps)
cap = cv2.VideoCapture('traffic.mp4')
fps = int(cap.get(cv2.CAP_PROP_FPS))
target_frame = fps * 5  # 5 seconds

cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
ret, frame = cap.read()
cap.release()

if not ret:
    print('Could not read frame')
    exit()

print(f'📹 Analyzing frame at {target_frame} frames (5 seconds)')

# Try with different confidence levels
for conf in [0.15, 0.2, 0.25, 0.3]:
    print(f'\n--- CONFIDENCE: {conf} ---')
    results = model(frame, conf=conf, verbose=False)
    
    person_count = 0
    bicycle_count = 0
    motorcycle_count = 0
    car_count = 0
    
    for result in results:
        boxes = result.boxes
        if boxes is not None:
            for box in boxes:
                cls = int(box.cls[0].cpu().numpy())
                conf_score = float(box.conf[0].cpu().numpy())
                
                class_names = {
                    0: 'Person', 1: 'Bicycle', 2: 'Car', 3: 'Motorcycle',
                    4: 'Airplane', 5: 'Bus', 6: 'Train', 7: 'Truck'
                }
                
                name = class_names.get(cls, 'Unknown')
                
                if name == 'Person':
                    person_count += 1
                    print(f'  👤 Person: {conf_score:.2%}')
                elif name == 'Bicycle':
                    bicycle_count += 1
                    print(f'  🚲 Bicycle: {conf_score:.2%}')
                elif name == 'Motorcycle':
                    motorcycle_count += 1
                    print(f'  🏍️ Motorcycle: {conf_score:.2%}')
                elif name == 'Car':
                    car_count += 1
    
    print(f'  People: {person_count}, Bikes: {bicycle_count}, Motorcycles: {motorcycle_count}, Cars: {car_count}')
