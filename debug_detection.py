import cv2
from ultralytics import YOLO
import numpy as np

# Load model
model = YOLO('yolov8n.pt')

# Read first frame of video
cap = cv2.VideoCapture('traffic.mp4')
ret, frame = cap.read()
cap.release()

if not ret:
    print('Could not read video')
    exit()

# Run detection
results = model(frame, conf=0.3, verbose=False)

print('='*60)
print('YOLO DETECTIONS IN FIRST FRAME:')
print('='*60)

person_count = 0
bicycle_count = 0
motorcycle_count = 0

for result in results:
    boxes = result.boxes
    if boxes is not None:
        for box in boxes:
            cls = int(box.cls[0].cpu().numpy())
            conf = float(box.conf[0].cpu().numpy())
            
            class_names = {
                0: 'Person', 1: 'Bicycle', 2: 'Car', 3: 'Motorcycle',
                4: 'Airplane', 5: 'Bus', 6: 'Train', 7: 'Truck', 8: 'Boat'
            }
            
            name = class_names.get(cls, 'Unknown')
            
            if name == 'Person':
                person_count += 1
            elif name == 'Bicycle':
                bicycle_count += 1
            elif name == 'Motorcycle':
                motorcycle_count += 1
            
            print(f'  {name}: {conf:.2%}')

print('='*60)
print(f'SUMMARY:')
print(f'  People: {person_count}')
print(f'  Bicycles: {bicycle_count}')
print(f'  Motorcycles: {motorcycle_count}')
print('='*60)

# Check if bikes are being detected at all
if bicycle_count == 0 and motorcycle_count == 0:
    print('❌ NO BICYCLES OR MOTORCYCLES DETECTED!')
    print('The problem is YOLO is not detecting bikes at all.')
    print('Try: conf=0.25 (lower confidence threshold)')
else:
    print('✅ Bicycles/Motorcycles ARE being detected!')
    print('The filtering logic needs adjustment.')
