# 🔍 AI Image Classifier

A complete Python full-stack application that classifies uploaded images as "Real Image" or "AI-Generated Image" using Machine Learning and Deep Learning.

## 🎯 Features

- **Binary Image Classification**: Real vs AI-generated images
- **Deep Learning**: CNN with MobileNetV2 transfer learning
- **Web Interface**: Simple drag-and-drop image upload
- **Real-time Prediction**: Instant classification with confidence scores
- **No Database Required**: Lightweight and portable

## 🏗️ Architecture

```
ai_image_classifier/
├── model/
│   ├── train_model.py          # Model training script
│   ├── inference.py            # Inference utility
│   └── ai_image_classifier_model.h5  # Trained model (after training)
├── backend/
│   └── app.py                  # Flask API server
├── frontend/
│   └── index.html              # Web interface
├── requirements.txt            # Dependencies
├── run.py                      # Setup and run script
└── README.md                   # This file
```

## 🚀 Quick Start

### Option 1: Using the Setup Script
```bash
python run.py
# Choose option 4 for full setup or option 5 for quick start
```

### Option 2: Manual Setup

1. **Install Dependencies**
```bash
pip install -r requirements.txt
```

2. **Train the Model**
```bash
cd model
python train_model.py
cd ..
```

3. **Run the Application**
```bash
cd backend
python app.py
```

4. **Open Browser**
Navigate to `http://localhost:5000`

## 📊 Model Details

### Architecture
- **Base Model**: MobileNetV2 (pre-trained on ImageNet)
- **Transfer Learning**: Frozen base layers + custom classification head
- **Input Size**: 224x224x3 RGB images
- **Output**: Binary classification (sigmoid activation)

### Training Features
- **Data Augmentation**: Rotation, shifts, horizontal flip
- **Validation Split**: 80/20 train/validation
- **Early Stopping**: Prevents overfitting
- **Learning Rate Reduction**: Adaptive learning rate

### Dataset
- **Source**: KaggleHub - "AI Generated Images vs Real Images"
- **Classes**: Real images vs AI-generated images
- **Preprocessing**: Normalization, resizing, augmentation

## 🌐 API Endpoints

### `GET /`
Serves the main web interface

### `POST /predict`
Upload and classify an image
- **Input**: Form data with 'image' file
- **Output**: JSON with result and confidence

```json
{
  "result": "✅ Real Image",
  "confidence": "87.45%",
  "raw_prediction": 0.8745
}
```

### `GET /health`
Health check endpoint

## 💻 Usage

1. **Upload Image**: Drag and drop or click to select
2. **Get Results**: Instant classification with confidence score
3. **Interpret Output**:
   - ✅ **Real Image**: Human-captured photograph
   - 🤖 **AI-Generated Image**: Synthetic/artificial image

## 🔧 Technical Requirements

- Python 3.7+
- TensorFlow 2.x
- Flask
- PIL/Pillow
- NumPy
- KaggleHub

## 📈 Model Performance

The model achieves high accuracy on the validation set:
- **Architecture**: MobileNetV2 + Custom Head
- **Training**: Transfer learning with data augmentation
- **Evaluation**: Accuracy, loss, confusion matrix
- **Optimization**: Early stopping, learning rate scheduling

## 🎨 Frontend Features

- **Modern UI**: Gradient backgrounds, smooth animations
- **Drag & Drop**: Intuitive image upload
- **Real-time Preview**: Image preview before classification
- **Loading States**: Visual feedback during processing
- **Error Handling**: User-friendly error messages
- **Responsive Design**: Works on desktop and mobile

## 🔒 AI Ethics & Detection

This application addresses the important challenge of detecting synthetic media:
- **Transparency**: Helps identify AI-generated content
- **Media Literacy**: Educates users about synthetic media
- **Content Verification**: Assists in verifying image authenticity

## 🚀 Deployment Options

### Local Development
```bash
python backend/app.py
```

### Production Deployment
- Use WSGI server (Gunicorn, uWSGI)
- Configure reverse proxy (Nginx)
- Set environment variables for production

## 🔄 Workflow

1. **Data Download**: KaggleHub automatically downloads dataset
2. **Preprocessing**: Image normalization and augmentation
3. **Model Training**: Transfer learning with MobileNetV2
4. **Model Saving**: Trained model saved as .h5 file
5. **Web Interface**: Flask serves HTML frontend
6. **Image Upload**: User uploads image via web interface
7. **Prediction**: Model classifies image in real-time
8. **Result Display**: Classification result with confidence

## 📝 Example Output

```
Input: uploaded_image.jpg
Output: "✅ Real Image" (Confidence: 92.34%)
```

```
Input: ai_generated.png
Output: "🤖 AI-Generated Image" (Confidence: 88.76%)
```

## 🤝 Contributing

1. Fork the repository
2. Create feature branch
3. Make changes
4. Test thoroughly
5. Submit pull request

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- KaggleHub for the dataset
- TensorFlow team for the framework
- MobileNetV2 authors for the architecture
- Flask community for the web framework