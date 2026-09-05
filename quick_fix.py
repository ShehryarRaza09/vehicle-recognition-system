import os
import sys
import shutil
from pathlib import Path

def fix_imports():
    """Fix import issues in the project"""
    
    print("🔧 Fixing imports...")
    
    # Fix api/app.py
    api_app_path = Path("api/app.py")
    if api_app_path.exists():
        print("✅ api/app.py found")
    
    # Fix api/__init__.py
    init_path = Path("api/__init__.py")
    with open(init_path, 'w') as f:
        f.write('from .app import app, create_app\n\n__all__ = ["app", "create_app"]\n')
    print("✅ Fixed api/__init__.py")
    
    # Create weights directory
    Path("weights").mkdir(exist_ok=True)
    Path("outputs/logs").mkdir(parents=True, exist_ok=True)
    Path("outputs/checkpoints").mkdir(parents=True, exist_ok=True)
    Path("outputs/results").mkdir(parents=True, exist_ok=True)
    print("✅ Created directories")
    
    # Create dummy weight file if not exists
    if not Path("weights/best_model.pth").exists():
        import torch
        from models.cnn_model import VehicleRecognitionModel
        model = VehicleRecognitionModel(num_classes=42)
        torch.save(model.state_dict(), "weights/best_model.pth")
        print("✅ Created dummy weights file for testing")
    
    print("✅ Fix complete!")

if __name__ == "__main__":
    fix_imports()
    print("\n🚀 Now run: python main.py --mode api")