# Create the file
echo 'import cv2
import numpy as np

# Create a simple car image
img = np.zeros((400, 600, 3), dtype=np.uint8)

# Draw a car
cv2.rectangle(img, (50, 200), (550, 300), (0, 255, 0), -1)    # Body
cv2.rectangle(img, (150, 130), (350, 200), (0, 255, 0), -1)   # Roof
cv2.rectangle(img, (80, 180), (120, 200), (255, 255, 255), -1) # Window
cv2.rectangle(img, (480, 180), (520, 200), (255, 255, 255), -1) # Window
cv2.circle(img, (120, 320), 30, (0, 0, 0), -1)  # Wheel
cv2.circle(img, (480, 320), 30, (0, 0, 0), -1)  # Wheel

cv2.imwrite("car_test.jpg", img)
print("✅ Created car_test.jpg")' > create_test_image.py

# Run it
python create_test_image.py