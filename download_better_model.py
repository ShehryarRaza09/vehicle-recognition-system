# Install YOLOv8 traffic model
from ultralytics import YOLO

# Download a model better for traffic
model = YOLO('yolov8m.pt')  # Medium model (better than nano)
print('✅ YOLOv8m loaded (better for small objects like bikes)')
