import cv2
import numpy as np
import requests

print('Creating test image...')
img = np.zeros((400,600,3), dtype=np.uint8)
cv2.rectangle(img, (50,200), (550,300), (0,255,0), -1)
cv2.rectangle(img, (150,130), (350,200), (0,255,0), -1)
cv2.rectangle(img, (80,180), (120,200), (255,255,255), -1)
cv2.rectangle(img, (480,180), (520,200), (255,255,255), -1)
cv2.circle(img, (120,320), 30, (0,0,0), -1)
cv2.circle(img, (480,320), 30, (0,0,0), -1)
cv2.imwrite('test.jpg', img)
print('✅ Image created')

print('Sending to API...')
try:
    r = requests.post('http://localhost:8000/predict/image', files={'file': open('test.jpg', 'rb')})
    print(f"Status Code: {r.status_code}")
    print(f"Response Text: {r.text}")
    
    if r.status_code == 200:
        data = r.json()
        top = data.get('top_class')
        
        print('='*50)
        print('RESULTS:')
        print('='*50)
        if top:
            print(f"🚗 Vehicle: {top['class_name']}")
            print(f"📊 Confidence: {top['confidence']:.2%}")
            print(f"📍 Type: {data.get('vehicle_type', 'unknown')}")
            print(f"\n📋 All predictions:")
            for pred in data.get('predictions', []):
                print(f"  • {pred['class_name']}: {pred['confidence']:.2%}")
        else:
            print('❌ No vehicle detected')
        print('='*50)
    else:
        print(f"❌ Error: Status {r.status_code}")
        print(f"Response: {r.text}")
except Exception as e:
    print(f"❌ Error: {e}")
