import cv2
import numpy as np
import requests

print('Creating test video...')
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('test_video.mp4', fourcc, 30.0, (640, 480))

for frame_num in range(150):
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    x = int(50 + (frame_num / 150) * 500)
    
    cv2.rectangle(img, (0, 350), (640, 480), (100, 100, 100), -1)
    cv2.line(img, (0, 400), (640, 400), (255, 255, 255), 2)
    cv2.rectangle(img, (x, 280), (x+120, 350), (0, 255, 0), -1)
    cv2.rectangle(img, (x+30, 240), (x+90, 280), (0, 255, 0), -1)
    cv2.circle(img, (x+30, 360), 20, (0, 0, 0), -1)
    cv2.circle(img, (x+90, 360), 20, (0, 0, 0), -1)
    out.write(img)

out.release()
print('✅ Video created')

print('Sending to API...')
with open('test_video.mp4', 'rb') as f:
    r = requests.post('http://localhost:8000/predict/video', files={'file': f})

if r.status_code == 200:
    with open('processed_video.mp4', 'wb') as f:
        f.write(r.content)
    print('✅ Processed video saved')
else:
    print(f'Error: {r.text}')
