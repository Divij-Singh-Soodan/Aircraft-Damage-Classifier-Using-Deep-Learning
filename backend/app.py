from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
from keras.models import load_model
from tensorflow.keras.preprocessing import image
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import numpy as np
import shutil
import os
import ssl

# Bypass Mac SSL just in case Hugging Face needs to verify weights
ssl._create_default_https_context = ssl._create_unverified_context

app = FastAPI(title="Aircraft Damage API")

# Essential: Allows your frontend port to talk to your backend port
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. Load VGG16 globally on startup
print("Warming up VGG16 Classification Engine...")
try:
    vgg_model = load_model("vgg16_damage_classifier.keras")
    print("VGG16 Loaded Successfully.")
except Exception as e:
    print(f"CRITICAL ERROR loading VGG16: {e}")

# 2. Lazy-Load BLIP to save RAM
_blip_processor = None
_blip_model = None

def get_blip():
    global _blip_processor, _blip_model
    if _blip_processor is None:
        print("Initializing BLIP Vision-Language Engine...")
        _blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        _blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    return _blip_processor, _blip_model

@app.post("/analyze")
async def analyze_damage(file: UploadFile = File(...)):
    temp_path = f"temp_{file.filename}"
    
    # Write incoming network image to disk
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    try:
        # --- PHASE 1: VGG16 INFERENCE ---
        img = image.load_img(temp_path, target_size=(224, 224))
        img_array = image.img_to_array(img) / 255.0 
        img_array = np.expand_dims(img_array, axis=0)
        
        prediction = vgg_model.predict(img_array)[0][0]
        
        # 0 = Crack, 1 = Dent (Based on alphabetical folder mapping)
        damage_class = "DENT DETECTED" if prediction > 0.5 else "CRACK DETECTED"
        confidence = float(prediction) if prediction > 0.5 else float(1.0 - prediction)
        confidence_str = f"{confidence * 100:.2f}%"

        # --- PHASE 2: BLIP TRANSFORMER ---
        processor, blip = get_blip()
        pil_image = Image.open(temp_path).convert("RGB")
        
        caption_inputs = processor(images=pil_image, text="This is a picture of", return_tensors="pt")
        caption_out = blip.generate(**caption_inputs, max_new_tokens=50)
        caption = processor.decode(caption_out[0], skip_special_tokens=True)
        
        summary_inputs = processor(images=pil_image, text="This is a detailed photo showing", return_tensors="pt")
        summary_out = blip.generate(**summary_inputs, max_new_tokens=50)
        summary = processor.decode(summary_out[0], skip_special_tokens=True)

        return {
            "status": "success",
            "classification": damage_class,
            "confidence": confidence_str,
            "caption": caption.capitalize(),
            "summary": summary.capitalize()
        }

    finally:
        # Erase temporary file to prevent storage bloat
        if os.path.exists(temp_path):
            os.remove(temp_path)