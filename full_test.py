import subprocess
import time
import threading
import cv2
import numpy as np
import requests

# Start API in background
import uvicorn
from api.app import app

def run_api():
    uvicorn.run(app, host="0.0.0.0", port=8000)

threading.Thread(target=run_api, daemon=True).start()
time.sleep(3)

print('API started, testing...')

# Create test image
img = np.zeros((400,600,3), dtype=np.uint8)
cv2.rectangle(img, (50,200), (550,300), (0,255,0), -1)
cv2.rectangle(img, (150,130), (350,200), (0,255,0), -1)
cv2.rectangle(img, (80,180), (120,200), (255,255,255), -1)
cv2.rectangle(img, (480,180), (520,200), (255,255,255), -1)
cv2.circle(img, (120,320), 30, (0,0,0), -1)
cv2.circle(img, (480,320), 30, (0,0,0), -1)
cv2.imwrite('test.jpg', img)

# Test API
r = requests.post('http://localhost:8000/predict/image', files={'file': open('test.jpg', 'rb')})
data = r.json()
top = data.get('top_class')

if top:
    print('Vehicle:', top['class_name'])
    print('Confidence:', f'{top["confidence"]:.2%}')
else:
    print('No vehicle detected')

print('Done! Press Ctrl+C to stop')
input()
