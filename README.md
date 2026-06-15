# Aircraft-Damage-Classifier-Using-Deep-Learning
This repository contains a full-stack web application designed to automate the detection and reporting of aircraft surface damage. By uploading an image of an aircraft chassis, the system utilizes a dual-engine deep learning pipeline to instantly classify the threat level (Dent vs. Crack) and generate a human-readable summary of the visual data.
The Technology Stack:
•	Deep Learning (Classification): TensorFlow & Keras. The core vision engine is a VGG16 neural network, utilizing transfer learning and custom dense layers to isolate damage features.
•	Deep Learning (Generative Text): PyTorch & Hugging Face transformers. Integrated the Salesforce BLIP (Bootstrapping Language-Image Pretraining) model to generate contextual captions and summaries based on the visual input.
•	Backend Server: FastAPI & Uvicorn. A lightweight, high-performance Python API that handles multipart/form-data image uploads, manages CORS, and executes the AI inference logic.
•	Frontend Interface: Vanilla HTML5, CSS3, and JavaScript. A zero-dependency, responsive dashboard featuring a custom aerospace-inspired UI, asynchronous fetch() API integration, and dynamic DOM manipulation.
Key Engineering Features:
•	Memory Optimization: Implemented a Lazy-Load Singleton pattern for the 1GB+ BLIP Transformer, ensuring the heavy model only mounts to RAM during active inference, preventing Out-Of-Memory (OOM) server crashes.
•	Decoupled Architecture: Strict separation of concerns between the client-side UI and the server-side AI engine, allowing the backend to act as a standalone microservice.
