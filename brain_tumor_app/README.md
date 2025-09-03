# Brain Tumor Detection AI Web Application

A modern Flask web application that integrates a TensorFlow brain tumor classification model with advanced UI features, allowing users to upload CT scan images and visualize tumor locations with interactive circling functionality.

## Features

- **AI-Powered Analysis**: Advanced deep learning model trained for accurate brain tumor detection
- **Modern UI**: Beautiful, responsive interface with gradient backgrounds and smooth animations
- **File Upload**: Drag-and-drop or browse file upload functionality
- **Real-time Analysis**: Instant brain scan analysis with confidence scores
- **Tumor Localization**: Grad-CAM heatmap visualization for tumor detection
- **Interactive Circling**: Manual tumor marking with drawing tools
- **Responsive Design**: Works seamlessly on desktop and mobile devices
- **Secure Processing**: Medical data processed securely without storage

## Technology Stack

- **Backend**: Flask, TensorFlow/Keras, OpenCV, NumPy
- **Frontend**: HTML5, CSS3, JavaScript (Vanilla)
- **AI Model**: Custom CNN with MultiHeadSelfAttention layers
- **Visualization**: Grad-CAM for tumor localization
- **Styling**: Modern CSS with gradients, animations, and Font Awesome icons

## Project Structure

```
brain_tumor_app/
├── src/
│   ├── main.py                 # Flask application entry point
│   ├── routes/
│   │   ├── prediction.py       # Brain tumor prediction API routes
│   │   └── user.py            # User management routes (template)
│   ├── models/
│   │   └── user.py            # Database models (template)
│   ├── static/
│   │   └── index.html         # Modern frontend interface
│   └── database/
│       └── app.db             # SQLite database
├── gradcam_utils.py           # Grad-CAM utilities for tumor localization
├── tumor_model.h5             # Pre-trained TensorFlow model
├── model_info.json            # Model metadata
├── requirements.txt           # Python dependencies
├── venv/                      # Virtual environment
└── README.md                  # This file
```

## Installation & Setup

### Prerequisites

- Python 3.11+
- pip package manager
- Virtual environment support

### Local Development Setup

1. **Clone or extract the project**:
   ```bash
   cd brain_tumor_app
   ```

2. **Activate the virtual environment**:
   ```bash
   source venv/bin/activate  # On Linux/Mac
   # or
   venv\Scripts\activate     # On Windows
   ```

3. **Install dependencies** (already installed in venv):
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application**:
   ```bash
   python src/main.py
   ```

5. **Access the application**:
   Open your browser and navigate to `http://localhost:5000`

## API Endpoints

### Health Check
- **GET** `/api/health`
- Returns the health status of the application and model

### Brain Tumor Prediction
- **POST** `/api/predict`
- Upload a brain CT scan image for analysis
- **Input**: Form data with `image` file or JSON with `image_data` (base64)
- **Output**: JSON with prediction results, confidence scores, and localization data

### Model Information
- **GET** `/api/model-info`
- Returns information about the loaded TensorFlow model

## Usage Instructions

1. **Upload Image**: 
   - Drag and drop a CT scan image onto the upload area
   - Or click "Browse Files" to select an image
   - Supported formats: JPG, PNG, DICOM

2. **Analyze**: 
   - Click "Analyze Image" to start the AI analysis
   - Wait for the processing to complete (usually 2-5 seconds)

3. **View Results**:
   - See the prediction (Tumor/No Tumor) with confidence scores
   - View probability distribution for both classes
   - If tumor detected, see Grad-CAM heatmap overlay

4. **Interactive Features**:
   - Enable drawing mode to manually circle suspected areas
   - Clear circles to start over
   - AI-detected regions are automatically highlighted

## Model Details

- **Architecture**: Custom CNN with MultiHeadSelfAttention layers
- **Input Size**: 224x224x3 RGB images
- **Output**: 2-class classification (No Tumor, Tumor)
- **Preprocessing**: Automatic resizing and normalization
- **Localization**: Grad-CAM visualization for tumor regions

## Deployment Options

### Option 1: Local Development Server
```bash
python src/main.py
```
Access at `http://localhost:5000`

### Option 2: Production Deployment
For production deployment, consider using:
- **Gunicorn**: `gunicorn -w 4 -b 0.0.0.0:5000 src.main:app`
- **Docker**: Create a Dockerfile for containerized deployment
- **Cloud Platforms**: Deploy to AWS, Google Cloud, or Azure

### Environment Variables
- `FLASK_ENV`: Set to `production` for production deployment
- `SECRET_KEY`: Change the default secret key for security

## Security Considerations

- Change the default `SECRET_KEY` in production
- Implement proper authentication for sensitive deployments
- Consider HTTPS for production use
- Validate and sanitize all file uploads
- Implement rate limiting for API endpoints

## Performance Optimization

- **Model Loading**: Model is loaded once and cached in memory
- **Image Processing**: Efficient preprocessing pipeline
- **Frontend**: Optimized CSS and JavaScript
- **Caching**: Consider implementing Redis for session management

## Troubleshooting

### Common Issues

1. **Model Loading Errors**:
   - Ensure `tumor_model.h5` is in the correct location
   - Check TensorFlow version compatibility

2. **Memory Issues**:
   - Reduce batch size or image resolution for low-memory systems
   - Consider model quantization for deployment

3. **File Upload Issues**:
   - Check file size limits (default: 16MB)
   - Verify supported file formats

4. **CORS Issues**:
   - CORS is enabled by default for all origins
   - Modify CORS settings in `main.py` if needed

## Development Notes

- The application uses a custom `MultiHeadSelfAttention` layer
- Grad-CAM implementation provides tumor localization
- Frontend uses vanilla JavaScript for maximum compatibility
- Responsive design works on all device sizes

## License

This project is for educational and research purposes. Please ensure compliance with medical software regulations for clinical use.

## Support

For technical support or questions about the implementation, please refer to the code comments and documentation within the source files.

---

**Note**: This application is designed for research and educational purposes. For clinical use, additional validation, regulatory approval, and security measures would be required.

