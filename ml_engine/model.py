'''Aim of the Project
The goal of this project is to develop an automated model that accurately 
classifies aircraft damage from images. By the end of the project, you will 
have trained and evaluated a model that utilizes feature extraction from 
VGG16 for damage classification. This model will be applicable in real-world
damage detection within the aviation industry. Furthermore, the project will
showcase how we can use a Transformer-based model to caption and summarize 
images, providing a detailed description of the damage.
'''

import os
import random
import shutil
import tarfile
import urllib.request
import ssl
import numpy as np
import matplotlib.pyplot as plt

# Deep Learning Imports
import tensorflow as tf
from keras.models import Model
from keras.layers import Dense, Flatten
from keras.applications import VGG16
from keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image

# macOS SSL Bypass to guarantee dataset download
ssl._create_default_https_context = ssl._create_unverified_context

# Set seed for reproducibility
seed_value = 42
random.seed(seed_value)
np.random.seed(seed_value)
tf.random.set_seed(seed_value)

# Set the batch size, epochs
batch_size = 32
n_epochs = 5
img_rows, img_cols = 224, 224
input_shape = (img_rows, img_cols, 3)

DATASET_DIR = "aircraft_damage_dataset_v1"

# ==========================================
# LAZY-LOAD BLIP MODEL (MEMORY OPTIMIZATION)
# ==========================================
_blip_processor = None
_blip_model = None

def get_blip_models():
    """Only loads the heavy BLIP model into RAM when explicitly called, preventing crashes during VGG16 training."""
    global _blip_processor, _blip_model
    if _blip_processor is None or _blip_model is None:
        print("\nLoading BLIP Model into memory...")
        _blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        _blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    return _blip_processor, _blip_model

# ==========================================
# DATA SETUP & DOWNLOADING
# ==========================================
def setup_dataset():
    """Downloads and extracts the dataset if it doesn't already exist."""
    url = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/ZjXM4RKxlBK9__ZjHBLl5A/aircraft-damage-dataset-v1.tar"
    tar_filename = "aircraft_damage_dataset_v1.tar"

    if not os.path.exists(DATASET_DIR):
        print(f"Downloading dataset from {url}...")
        urllib.request.urlretrieve(url, tar_filename)
        print(f"Downloaded {tar_filename}. Extraction will begin now.")
        
        print("Extracting dataset...")
        with tarfile.open(tar_filename, "r") as tar_ref:
            tar_ref.extractall()
        print(f"Extracted {tar_filename} successfully.")
    else:
        print("Dataset already exists locally.")

# ==========================================
# VGG16 CLASSIFICATION PIPELINE
# ==========================================
def train_classification_model():
    """Builds, trains, and plots the VGG16 binary classification model."""
    train_dir = os.path.join(DATASET_DIR, 'train')
    valid_dir = os.path.join(DATASET_DIR, 'valid')     
    
    # Create ImageDataGenerators to preprocess the data
    train_datagen = ImageDataGenerator(rescale=1./255)
    valid_datagen = ImageDataGenerator(rescale=1./255)
    
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(img_rows, img_cols),   
        batch_size=batch_size,
        seed=seed_value,
        class_mode='binary',
        shuffle=True                        
    )

    valid_generator = valid_datagen.flow_from_directory(
        directory=valid_dir,
        class_mode='binary',
        seed=seed_value,
        batch_size=batch_size,
        shuffle=False,
        target_size=(img_rows, img_cols)
    )

    # Calling the pretrained model
    base_model = VGG16(
        weights='imagenet', 
        include_top=False, 
        input_shape=(img_rows, img_cols, 3)
    )
    
    # Freeze the convolutional base layers
    base_model.trainable = False 
    
    # Construct Custom Dense Classification Head
    x = Flatten()(base_model.output)
    x = Dense(128, activation='relu')(x)
    output = Dense(1, activation='sigmoid')(x)
    
    model = Model(inputs=base_model.input, outputs=output)

    # Compile the complete Model architecture
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    # Train the model
    print("\nStarting VGG16 Training...")
    history = model.fit(
        train_generator,
        epochs=n_epochs,
        validation_data=valid_generator
    )

    # Dynamic key mapping to prevent matplotlib crashes
    acc_metric = 'accuracy' if 'accuracy' in history.history else 'acc'
    val_acc_metric = 'val_accuracy' if 'val_accuracy' in history.history else 'val_acc'

    # Plot the loss for both training and validation
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.title("Training and Validation Loss")
    plt.ylabel("Loss")
    plt.xlabel('Epoch')
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.title('Accuracy Curve')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.plot(history.history[acc_metric], label='Training Accuracy')
    plt.plot(history.history[val_acc_metric], label='Validation Accuracy')
    plt.legend()
    
    plt.show()

    return model

# ==========================================
# CUSTOM BLIP KERAS LAYER
# ==========================================
class BlipCaptionSummaryLayer(tf.keras.layers.Layer):
    def __init__(self, processor, model, **kwargs):
        super().__init__(**kwargs)
        self.processor = processor
        self.model = model

    def call(self, image_path, task):
        return tf.py_function(self.process_image, [image_path, task], tf.string)

    def process_image(self, image_path, task):
        try:
            image_path_str = image_path.numpy().decode("utf-8")
            image = Image.open(image_path_str).convert("RGB")

            if task.numpy().decode("utf-8") == "caption":
                prompt = "This is a picture of"  
            else:
                prompt = "This is a detailed photo showing"  

            inputs = self.processor(images=image, text=prompt, return_tensors="pt")
            output = self.model.generate(**inputs, max_new_tokens=50)

            result = self.processor.decode(output[0], skip_special_tokens=True)
            return result
        except Exception as e:
            print(f"Error: {e}")
            return "Error processing image"

# Helper function for text generation
def generate_text(image_path, task):
    # Retrieve the dynamically loaded models
    proc, mod = get_blip_models()
    
    blip_layer = BlipCaptionSummaryLayer(proc, mod)
    generated_output = blip_layer(image_path, task)
    return generated_output

# ==========================================
# MAIN EXECUTION BLOCK
# ==========================================
if __name__ == "__main__":
    
    # 1. Download and Extract Data
    setup_dataset()
    
    # 2. Train VGG16 Model
    trained_model = train_classification_model()
    trained_model.save("vgg16_damage_classifier.keras")
    print("Model saved successfully!")
    
    # 3. Test the BLIP Transformer
    test_image_path = os.path.join(DATASET_DIR, "test/dent/149_22_JPG_jpg.rf.4899cbb6f4aad9588fa3811bb886c34d.jpg")
    
    if os.path.exists(test_image_path):
        print("\n--- Running Inference Verification ---")
        image_tensor = tf.constant(test_image_path)
        
        # Generate Caption
        caption_output = generate_text(image_tensor, tf.constant("caption"))
        print(f"Caption: {caption_output.numpy().decode('utf-8')}")
        
        # Generate Summary
        summary_output = generate_text(image_tensor, tf.constant("summary"))
        print(f"Summary: {summary_output.numpy().decode('utf-8')}")
        
        # Display the tested image
        img = plt.imread(test_image_path)
        plt.imshow(img)
        plt.axis('off')
        plt.title("Tested Damage Asset")
        plt.show()
    else:
        print(f"Warning: Test asset not located at target path: {test_image_path}")