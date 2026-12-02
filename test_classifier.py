#!/usr/bin/env python3
"""
Test script for AI Image Classifier
"""

import requests
import os
from PIL import Image
import io

def test_api(image_path, server_url="http://localhost:5000"):
    """Test the API with an image file"""
    
    if not os.path.exists(image_path):
        print(f"❌ Image file not found: {image_path}")
        return
    
    try:
        # Test health endpoint
        health_response = requests.get(f"{server_url}/health")
        print(f"🏥 Health Check: {health_response.json()}")
        
        # Test prediction endpoint
        with open(image_path, 'rb') as f:
            files = {'image': f}
            response = requests.post(f"{server_url}/predict", files=files)
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Prediction successful!")
            print(f"📊 Result: {result['result']}")
            print(f"🎯 Confidence: {result['confidence']}")
        else:
            print(f"❌ Prediction failed: {response.json()}")
            
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to server. Make sure the Flask app is running.")
    except Exception as e:
        print(f"❌ Error: {str(e)}")

def create_test_image():
    """Create a simple test image"""
    # Create a simple colored image for testing
    img = Image.new('RGB', (224, 224), color='blue')
    img.save('test_image.jpg')
    print("📸 Created test_image.jpg")
    return 'test_image.jpg'

if __name__ == "__main__":
    print("🧪 AI Image Classifier Test")
    print("=" * 30)
    
    # Check if test image exists, create one if not
    test_image = "test_image.jpg"
    if not os.path.exists(test_image):
        test_image = create_test_image()
    
    # Test the API
    test_api(test_image)
    
    print("\n💡 To test with your own images:")
    print("   python test_classifier.py your_image.jpg")