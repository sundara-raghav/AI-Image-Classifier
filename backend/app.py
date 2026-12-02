from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image
import io
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
app = Flask(__name__, template_folder=str(PROJECT_ROOT / 'frontend'))
CORS(app)

# Load the trained model
MODEL_PATH = PROJECT_ROOT / 'model' / 'ai_image_classifier_model.h5'
model = None

def load_model():
    """Load the trained model"""
    global model
    if MODEL_PATH.exists():
        model = tf.keras.models.load_model(str(MODEL_PATH))
        print("Model loaded successfully!")
    else:
        print("Model not found. Please train the model first.")

def preprocess_image(image):
    """Preprocess image for prediction"""
    # Resize image to 224x224
    image = image.resize((224, 224))
    
    # Convert to RGB if needed
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Convert to numpy array and normalize
    image_array = np.array(image) / 255.0
    
    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)
    
    return image_array

@app.route('/')
def index():
    """Serve the main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload and prediction"""
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image uploaded'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No image selected'}), 400
        
        # Read and preprocess image
        image = Image.open(io.BytesIO(file.read()))
        processed_image = preprocess_image(image)
        
        # Make prediction
        if model is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        prediction = model.predict(processed_image)[0][0]
        confidence = float(prediction)
        
        # Determine result (0 = AI-generated, 1 = Real)
        if confidence > 0.5:
            result = "✅ Real Image"
            confidence_score = confidence
        else:
            result = "🤖 AI-Generated Image"
            confidence_score = 1 - confidence
        
        return jsonify({
            'result': result,
            'confidence': f"{confidence_score * 100:.2f}%",
            'raw_prediction': confidence
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'model_loaded': model is not None})

if __name__ == '__main__':
    load_model()
    app.run(debug=True, host='0.0.0.0', port=5000)