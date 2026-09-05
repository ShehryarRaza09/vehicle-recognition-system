import os
import shutil
from pathlib import Path
import random
from tqdm import tqdm

def prepare_dataset(source_dir, target_dir, train_ratio=0.8, val_ratio=0.15):
    """Prepare dataset for training"""
    
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    
    # Create splits
    splits = ['train', 'val', 'test']
    for split in splits:
        (target_dir / split).mkdir(exist_ok=True)
    
    # Get all classes
    classes = os.listdir(source_dir)
    
    for class_name in tqdm(classes, desc="Processing classes"):
        class_dir = os.path.join(source_dir, class_name)
        if not os.path.isdir(class_dir):
            continue
        
        # Get all images
        images = [f for f in os.listdir(class_dir) 
                 if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        random.shuffle(images)
        
        # Split
        n = len(images)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))
        
        splits_data = {
            'train': images[:train_end],
            'val': images[train_end:val_end],
            'test': images[val_end:]
        }
        
        # Copy images
        for split, split_images in splits_data.items():
            split_class_dir = target_dir / split / class_name
            split_class_dir.mkdir(parents=True, exist_ok=True)
            
            for img in split_images:
                src = os.path.join(class_dir, img)
                dst = split_class_dir / img
                shutil.copy2(src, dst)
    
    print(f"Dataset prepared in {target_dir}")

if __name__ == "__main__":
    prepare_dataset('raw_data', 'data/processed')