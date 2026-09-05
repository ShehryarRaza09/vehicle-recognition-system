import os
import requests
from tqdm import tqdm
import torch

def download_pretrained_weights():
    """Download pretrained model weights"""
    
    # URLs for different models
    urls = {
        'resnet50': 'https://download.pytorch.org/models/resnet50-0676ba61.pth',
        'yolov8n': 'https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt'
    }
    
    os.makedirs('weights', exist_ok=True)
    
    for name, url in urls.items():
        print(f"Downloading {name} weights...")
        response = requests.get(url, stream=True)
        total_size = int(response.headers.get('content-length', 0))
        
        file_path = f'weights/{name}.pth'
        with open(file_path, 'wb') as f:
            with tqdm(total=total_size, unit='B', unit_scale=True) as pbar:
                for data in response.iter_content(chunk_size=1024):
                    f.write(data)
                    pbar.update(len(data))
        
        print(f"Downloaded {name} to {file_path}")

if __name__ == "__main__":
    download_pretrained_weights()