"""Create a simple synthetic car drawing (car_test.jpg) for quick manual tests."""
import cv2
import numpy as np

img = np.zeros((400, 600, 3), dtype=np.uint8)

cv2.rectangle(img, (50, 200), (550, 300), (0, 255, 0), -1)      # Body
cv2.rectangle(img, (150, 130), (350, 200), (0, 255, 0), -1)     # Roof
cv2.rectangle(img, (80, 180), (120, 200), (255, 255, 255), -1)  # Window
cv2.rectangle(img, (480, 180), (520, 200), (255, 255, 255), -1) # Window
cv2.circle(img, (120, 320), 30, (128, 128, 128), -1)            # Wheel
cv2.circle(img, (480, 320), 30, (128, 128, 128), -1)            # Wheel

cv2.imwrite("car_test.jpg", img)
print("Created car_test.jpg")
