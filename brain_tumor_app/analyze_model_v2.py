import tensorflow as tf
from tensorflow import keras
import numpy as np
import os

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

# Load the model with custom objects
model_path = "/home/ubuntu/upload/tumor_model.h5"
print(f"Loading model from: {model_path}")

try:
    # Load model with custom objects
    with keras.utils.custom_object_scope({'MultiHeadSelfAttention': MultiHeadSelfAttention}):
        model = keras.models.load_model(model_path)
    
    print("Model loaded successfully!")
    
    # Print model summary
    print("\n=== MODEL SUMMARY ===")
    model.summary()
    
    # Get input shape
    input_shape = model.input_shape
    print(f"\nInput shape: {input_shape}")
    
    # Get output shape
    output_shape = model.output_shape
    print(f"Output shape: {output_shape}")
    
    # Check number of classes
    if len(output_shape) > 1:
        num_classes = output_shape[-1]
        print(f"Number of classes: {num_classes}")
    
    # Test with dummy input
    if input_shape[1:3] == (None, None):
        # Variable input size, use common size
        test_input = np.random.random((1, 224, 224, input_shape[-1]))
    else:
        test_input = np.random.random((1,) + input_shape[1:])
    
    print(f"\nTesting with dummy input shape: {test_input.shape}")
    
    # Make prediction
    prediction = model.predict(test_input, verbose=0)
    print(f"Prediction shape: {prediction.shape}")
    print(f"Sample prediction: {prediction}")
    
    # Check if it's binary or multi-class
    if prediction.shape[-1] == 1:
        print("Binary classification model (sigmoid output)")
        print(f"Prediction probability: {prediction[0][0]:.4f}")
        print(f"Predicted class: {'Tumor' if prediction[0][0] > 0.5 else 'No Tumor'}")
    else:
        print(f"Multi-class classification model ({prediction.shape[-1]} classes)")
        predicted_class = np.argmax(prediction[0])
        print(f"Predicted class index: {predicted_class}")
        print(f"Class probabilities: {prediction[0]}")
    
    # Save model info to file
    model_info = {
        'input_shape': input_shape,
        'output_shape': output_shape,
        'num_classes': prediction.shape[-1] if len(prediction.shape) > 1 else 1,
        'model_type': 'binary' if prediction.shape[-1] == 1 else 'multi-class',
        'has_custom_layers': True,
        'custom_layers': ['MultiHeadSelfAttention']
    }
    
    print(f"\nModel info: {model_info}")
    
    # Save model info to JSON file for later use
    import json
    with open('/home/ubuntu/model_info.json', 'w') as f:
        json.dump(model_info, f, indent=2)
    
    print("Model analysis complete! Info saved to model_info.json")
    
except Exception as e:
    print(f"Error loading model: {e}")
    import traceback
    traceback.print_exc()

