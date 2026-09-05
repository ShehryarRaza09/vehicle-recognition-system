import requests
import json
import os
from PIL import Image
import io

# API URL
API_URL = "http://localhost:8000/predict/image"

def test_vehicle_recognition():
    """Test vehicle recognition with an image"""
    
    print("📸 Testing vehicle recognition...")
    print("-" * 50)
    
    # Use a local image if available, or create a simple test image
    image_path = None
    
    # Check if there's any image in current directory
    for ext in ['.jpg', '.jpeg', '.png']:
        for file in os.listdir('.'):
            if file.lower().endswith(ext):
                image_path = file
                break
        if image_path:
            break
    
    if not image_path:
        print("❌ No image found in current directory")
        print("Please place an image in this folder or use the web interface")
        return
    
    print(f"📸 Using image: {image_path}")
    
    try:
        # Send to API
        with open(image_path, 'rb') as f:
            files = {'file': (image_path, f, 'image/jpeg')}
            response = requests.post(API_URL, files=files)
        
        if response.status_code == 200:
            result = response.json()
            
            print("\n✅ Recognition Results:")
            print(json.dumps(result, indent=2))
            
            if result.get('top_class'):
                top = result['top_class']
                print(f"\n🚗 Vehicle: {top['class_name']}")
                print(f"📊 Confidence: {top['confidence']:.2%}")
                print(f"📍 Type: {result.get('vehicle_type', 'unknown')}")
                
                print("\n📋 All predictions:")
                for pred in result.get('predictions', []):
                    print(f"  • {pred['class_name']}: {pred['confidence']:.2%}")
            else:
                print("❌ No vehicle detected in the image")
                
        else:
            print(f"❌ API Error: {response.status_code}")
            print(response.text)
            
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to API. Make sure it's running on localhost:8000")
        print("Run: python main.py --mode api")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    test_vehicle_recognition()