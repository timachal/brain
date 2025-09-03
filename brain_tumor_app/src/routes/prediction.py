from flask import Blueprint, jsonify, request
import tensorflow as tf
from tensorflow import keras
import numpy as np
import cv2
from PIL import Image
import io
import base64
import json
import os
import sys

# Add the parent directory to the path to import gradcam_utils
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from gradcam_utils import generate_gradcam_heatmap, find_tumor_regions, get_last_conv_layer_name

# Define custom MultiHeadSelfAttention layer
class MultiHeadSelfAttention(keras.layers.Layer):
    def __init__(self, embed_dim, num_heads=8, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embedding dimension = {embed_dim} should be divisible by number of heads = {num_heads}"
            )
        self.projection_dim = embed_dim // num_heads
        self.query_dense = keras.layers.Dense(embed_dim)
        self.key_dense = keras.layers.Dense(embed_dim)
        self.value_dense = keras.layers.Dense(embed_dim)
        self.combine_heads = keras.layers.Dense(embed_dim)

    def attention(self, query, key, value):
        score = tf.matmul(query, key, transpose_b=True)
        dim_key = tf.cast(tf.shape(key)[-1], tf.float32)
        scaled_score = score / tf.math.sqrt(dim_key)
        weights = tf.nn.softmax(scaled_score, axis=-1)
        output = tf.matmul(weights, value)
        return output, weights

    def separate_heads(self, x, batch_size):
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.projection_dim))
        return tf.transpose(x, perm=[0, 2, 1, 3])

    def call(self, inputs):
        batch_size = tf.shape(inputs)[0]
        query = self.query_dense(inputs)
        key = self.key_dense(inputs)
        value = self.value_dense(inputs)
        query = self.separate_heads(query, batch_size)
        key = self.separate_heads(key, batch_size)
        value = self.separate_heads(value, batch_size)
        attention, weights = self.attention(query, key, value)
        attention = tf.transpose(attention, perm=[0, 2, 1, 3])
        concat_attention = tf.reshape(attention, (batch_size, -1, self.embed_dim))
        output = self.combine_heads(concat_attention)
        return output

    def get_config(self):
        config = super().get_config()
        config.update({
            "embed_dim": self.embed_dim,
            "num_heads": self.num_heads,
        })
        return config

prediction_bp = Blueprint('prediction', __name__)

# Global variable to store the loaded model
model = None

def load_model():
    global model
    if model is None:
        model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'tumor_model.h5')
        try:
            with keras.utils.custom_object_scope({'MultiHeadSelfAttention': MultiHeadSelfAttention}):
                model = keras.models.load_model(model_path)
            print("Model loaded successfully!")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise e
    return model

def preprocess_image(image_data):
    """
    Preprocess the uploaded image for model prediction
    """
    try:
        # Convert base64 to PIL Image if needed
        if isinstance(image_data, str):
            # Remove data URL prefix if present
            if image_data.startswith('data:image'):
                image_data = image_data.split(',')[1]
            image_bytes = base64.b64decode(image_data)
            image = Image.open(io.BytesIO(image_bytes))
        else:
            image = Image.open(io.BytesIO(image_data))
        
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Resize to model input size (224x224)
        image = image.resize((224, 224))
        
        # Convert to numpy array and normalize
        image_array = np.array(image, dtype=np.float32)
        image_array = image_array / 255.0  # Normalize to [0, 1]
        
        # Add batch dimension
        image_array = np.expand_dims(image_array, axis=0)
        
        return image_array, image
    except Exception as e:
        raise ValueError(f"Error preprocessing image: {str(e)}")

def array_to_base64(img_array):
    """
    Convert numpy array to base64 string
    """
    # Convert to PIL Image
    if img_array.dtype != np.uint8:
        img_array = (img_array * 255).astype(np.uint8)
    
    img = Image.fromarray(img_array)
    
    # Convert to base64
    buffer = io.BytesIO()
    img.save(buffer, format='PNG')
    img_str = base64.b64encode(buffer.getvalue()).decode()
    
    return f"data:image/png;base64,{img_str}"

@prediction_bp.route('/predict', methods=['POST'])
def predict_tumor():
    try:
        # Load model if not already loaded
        model = load_model()
        
        # Get image from request
        if 'image' not in request.files and 'image_data' not in request.json:
            return jsonify({'error': 'No image provided'}), 400
        
        if 'image' in request.files:
            # Handle file upload
            file = request.files['image']
            if file.filename == '':
                return jsonify({'error': 'No file selected'}), 400
            
            image_data = file.read()
        else:
            # Handle base64 image data
            image_data = request.json['image_data']
        
        # Preprocess image
        processed_image, original_image = preprocess_image(image_data)
        
        # Make prediction
        prediction = model.predict(processed_image, verbose=0)
        
        # Process results
        if prediction.shape[-1] == 2:
            # Multi-class (2 classes: No Tumor, Tumor)
            class_names = ['No Tumor', 'Tumor']
            predicted_class_idx = np.argmax(prediction[0])
            predicted_class = class_names[predicted_class_idx]
            confidence = float(prediction[0][predicted_class_idx])
            probabilities = {
                class_names[i]: float(prediction[0][i]) 
                for i in range(len(class_names))
            }
        else:
            # Binary classification
            confidence = float(prediction[0][0])
            predicted_class = 'Tumor' if confidence > 0.5 else 'No Tumor'
            probabilities = {
                'No Tumor': 1.0 - confidence,
                'Tumor': confidence
            }
        
        result = {
            'predicted_class': predicted_class,
            'confidence': confidence,
            'probabilities': probabilities,
            'success': True
        }
        
        # Add tumor localization if tumor is detected
        if predicted_class == 'Tumor':
            try:
                # Find the last convolutional layer
                last_conv_layer_name = get_last_conv_layer_name(model)
                
                if last_conv_layer_name:
                    # Generate Grad-CAM heatmap
                    heatmap = generate_gradcam_heatmap(
                        model, processed_image, last_conv_layer_name, pred_index=1
                    )
                    
                    # Find tumor regions
                    tumor_regions = find_tumor_regions(heatmap, threshold=0.5)
                    
                    # Convert heatmap to base64 for frontend display
                    heatmap_colored = cv2.applyColorMap(
                        (heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET
                    )
                    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
                    
                    result['localization'] = {
                        'heatmap': array_to_base64(heatmap_colored),
                        'tumor_regions': tumor_regions,
                        'has_localization': True
                    }
                else:
                    result['localization'] = {
                        'has_localization': False,
                        'error': 'Could not find convolutional layer for localization'
                    }
            except Exception as e:
                print(f"Error generating localization: {e}")
                result['localization'] = {
                    'has_localization': False,
                    'error': str(e)
                }
        else:
            result['localization'] = {
                'has_localization': False,
                'reason': 'No tumor detected'
            }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({
            'error': str(e),
            'success': False
        }), 500

@prediction_bp.route('/model-info', methods=['GET'])
def get_model_info():
    """
    Get information about the loaded model
    """
    try:
        model_info_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'model_info.json')
        with open(model_info_path, 'r') as f:
            model_info = json.load(f)
        return jsonify(model_info)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@prediction_bp.route('/health', methods=['GET'])
def health_check():
    """
    Health check endpoint
    """
    try:
        model = load_model()
        return jsonify({
            'status': 'healthy',
            'model_loaded': model is not None
        })
    except Exception as e:
        return jsonify({
            'status': 'unhealthy',
            'error': str(e)
        }), 500

