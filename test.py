import cv2
import numpy as np
import requests

img = np.zeros((400,600,3), dtype=np.uint8)
cv2.rectangle(img, (50,200), (550,300), (0,255,0), -1)
cv2.rectangle(img, (150,130), (350,200), (0,255,0), -1)
cv2.rectangle(img, (80,180), (120,200), (255,255,255), -1)
cv2.rectangle(img, (480,180), (520,200), (255,255,255), -1)
cv2.circle(img, (120,320), 30, (0,0,0), -1)
cv2.circle(img, (480,320), 30, (0,0,0), -1)
cv2.imwrite('test.jpg', img)
print('Image created')

r = requests.post('http://localhost:8000/predict/image', files={'file': open('test.jpg', 'rb')})
data = r.json()
top = data.get('top_class')

if top:
    print('Vehicle:', top['class_name'])
    print('Confidence:', f'{top["confidence"]:.2%}')
else:
    print('No vehicle detected')
