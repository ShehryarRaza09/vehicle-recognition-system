from torchvision import transforms
from PIL import Image
import cv2
import numpy as np

class ImageProcessor:
    def __init__(self, target_size=(224, 224)):
        self.target_size = target_size
        self.transform = transforms.Compose([
            transforms.Resize(target_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])

    @staticmethod
    def resize_with_aspect(image, target_size=(224, 224), pad_color=(0, 0, 0)):
        """Resize keeping aspect ratio, then pad (letterbox) to target_size (w, h)."""
        tw, th = target_size
        h, w = image.shape[:2]
        scale = min(tw / w, th / h)
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = cv2.resize(image, (nw, nh))
        out = np.full((th, tw, image.shape[2]), pad_color, dtype=image.dtype)
        y0, x0 = (th - nh) // 2, (tw - nw) // 2
        out[y0:y0 + nh, x0:x0 + nw] = resized
        return out
