import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

class ImageClassifier:
    def __init__(self, model_path=None):
        self.model_path = (
            Path(model_path)
            if model_path is not None
            else Path(__file__).resolve().with_name('ai_image_classifier_model.h5')
        )
        self.model = None
        self.load_model()
    
    def load_model(self):
        """Load the trained model"""
        if self.model_path.exists():
            self.model = tf.keras.models.load_model(str(self.model_path))
            print("Model loaded successfully!")
        else:
            print(f"Model not found at {self.model_path}")
    
    def preprocess_image(self, image_path_or_pil):
        """Preprocess image for prediction"""
        if isinstance(image_path_or_pil, str):
            image = Image.open(image_path_or_pil)
        else:
            image = image_path_or_pil
        
        # Resize to model input size
        image = image.resize((224, 224))
        
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Convert to numpy array and normalize
        image_array = np.array(image) / 255.0
        
        # Add batch dimension
        image_array = np.expand_dims(image_array, axis=0)
        
        return image_array
    
    def predict(self, image_path_or_pil):
        """Make prediction on image"""
        if self.model is None:
            raise ValueError("Model not loaded")
        
        # Preprocess image
        processed_image = self.preprocess_image(image_path_or_pil)
        
        # Make prediction
        prediction = self.model.predict(processed_image)[0][0]
        confidence = float(prediction)
        
        # Determine result (0 = AI-generated, 1 = Real)
        if confidence > 0.5:
            result = "✅ Real Image"
            confidence_score = confidence
        else:
            result = "🤖 AI-Generated Image"
            confidence_score = 1 - confidence
        
        return {
            'result': result,
            'confidence': f"{confidence_score * 100:.2f}%",
            'raw_prediction': confidence
        }

# Example usage
if __name__ == "__main__":
    classifier = ImageClassifier()
    
    # Test with an image (replace with actual image path)
    # result = classifier.predict("test_image.jpg")
    # print(result)