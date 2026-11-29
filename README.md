# Multimodal Bird Species Classification on Wearable Smart Glasses

**Undergraduate Honors Thesis | University of Dayton**

**Author:** Hazem Usman  
**Advisor:** Dr. Mehdi Zargham  
**Duration:** August 2026 – Present  
**Research Status:** Ongoing

## Overview

This repository documents my ongoing undergraduate honors thesis investigating multimodal bird species classification using visual and audio data for deployment on wearable smart glasses.

The repository currently contains two preliminary visual classification prototypes, collectively referred to as BirdSpot, developed to explore bird detection, species classification, ecological information retrieval, and integration with Meta Ray-Ban Display smart glasses.

These implementations represent an initial stage of the research and will continue to evolve throughout the project.

## Thesis Abstract

In many real-world settings, observers often see birds but are not provided with immediate information about them, limiting timely identification and learning. This thesis investigates the development of a multimodal system for bird species classification using both visual and audio data. The project will design and evaluate three approaches: (1) classification using visual data, (2) classification using audio data, and (3) a combined approach integrating both modalities. Various machine learning models will be explored to determine which approach provides the most accurate and efficient classification, considering trade-offs between prediction accuracy, inference speed, and model efficiency. Comparative analysis will examine whether integrating visual and audio information improves classification performance relative to single-modality approaches, providing insights into the benefits of multimodal learning for real-world species identification tasks. Following model evaluation, the best-performing approach will be adapted for deployment on wearable smart glasses. The system will enable real-time species identification and display relevant ecological information, including habitat, feeding behavior, and historical background, directly within the user’s field of view. By combining advanced machine learning techniques with wearable computing, this research aims to create a practical tool for field-based environmental education and birdwatching applications. The study contributes to understanding how multimodal approaches can enhance classification accuracy and performance while supporting deployment on resource-constrained devices, with potential applications in other fields involving both visual and audio data.

## Research Objectives

- Investigate visual-only bird species classification.
- Investigate audio-only bird species classification.
- Develop a multimodal classification approach integrating visual and audio data.
- Compare classification accuracy, inference speed, and model efficiency across the three approaches.
- Adapt the best-performing approach for deployment on wearable smart glasses.

## Initial Prototypes

### Webcam Prototype

A standalone Python application that uses a computer webcam to detect birds, classify their species, and retrieve relevant ecological information.

Features include:

- Live webcam input using OpenCV.
- Bird detection using YOLOv8n.
- Automatic image capture following stable bird detection.
- Species classification using a pretrained EfficientNet-B2 model.
- Ecological information retrieval through Wikipedia.
- Graphical user interface developed using Tkinter.

### Smart Glasses Prototype

A proof-of-concept application designed for Meta Ray-Ban Display smart glasses. The current implementation uses a phone-relay workflow to transfer captured images to a Flask backend server for processing.

Features include:

- Image capture using Meta Ray-Ban Display smart glasses.
- Photo synchronization and upload through a mobile device.
- Server-side bird detection and species classification.
- Bounding box visualization and digital image cropping.
- Species predictions and confidence scores.
- Ecological information retrieval through Wikipedia.
- Web-based interface designed for the smart glasses display.

## System Architecture

The smart glasses prototype follows the pipeline below:

1. The user captures a photo using the smart glasses.
2. The photo is synchronized to the Meta AI mobile application.
3. The user uploads the photo through a mobile web interface.
4. The Flask backend processes the image using YOLOv8n to detect birds.
5. The detected bird is cropped and upscaled when necessary.
6. A pretrained EfficientNet-B2 model predicts the bird species.
7. Relevant ecological information is retrieved from Wikipedia.
8. The smart glasses web interface retrieves and displays the identification results.

## Technologies Used

### Machine Learning and Computer Vision

- PyTorch
- YOLOv8n
- EfficientNet-B2
- Hugging Face Transformers
- OpenCV
- NumPy
- Pillow

### Application Development

- Python
- Flask
- Tkinter
- HTML, CSS, and JavaScript

### Hardware and Integration

- Meta Ray-Ban Display smart glasses
- Meta AI mobile application
- ngrok
- Wikipedia API

## Repository Structure

```text
multimodal-bird-species-classification/
├── prototypes/
│   ├── webcam-prototype/
│   │   └── bird_spotter.py
│   └── smart-glasses-prototype/
│       ├── bird_server.py
│       └── bird-id-glasses.html
├── docs/
│   └── birdspot-prototype-presentation.pdf
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/hazem-usman/multimodal-bird-species-classification.git
cd multimodal-bird-species-classification
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the virtual environment on Windows using PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install opencv-python ultralytics transformers torch pillow wikipedia requests flask flask-cors numpy
```

The webcam prototype also requires Tkinter, which is included with standard Windows Python installations.

The pretrained model weights are downloaded automatically during the initial execution. An internet connection is required for the initial model downloads and Wikipedia information retrieval.

## How to Run

### Webcam Prototype

From the repository root, navigate to the webcam prototype directory:

```bash
cd prototypes/webcam-prototype
python bird_spotter.py
```

The application will initialize the machine learning models and open a graphical interface displaying the live webcam feed.

When a bird is detected, the application captures and classifies the bird and attempts to retrieve relevant ecological information.

### Smart Glasses Prototype

#### Step 1: Start the Flask Server

From the repository root, navigate to the smart glasses prototype directory:

```bash
cd prototypes/smart-glasses-prototype
python bird_server.py
```

Wait for the machine learning models to initialize.

The server will be available locally at:

```text
http://localhost:8000
```

The mobile photo upload interface is available at:

```text
http://localhost:8000/upload
```

#### Step 2: Establish External Connectivity

The original prototype uses ngrok to establish an HTTPS tunnel between the mobile device, smart glasses web interface, and local Flask server.

After installing and configuring ngrok, open a separate terminal:

```bash
ngrok http 8000
```

Copy the generated HTTPS forwarding URL.

The current Flask server is an experimental implementation without authentication. External access should be restricted to controlled testing environments. Do not expose the server publicly without appropriate access controls.

#### Step 3: Configure the Smart Glasses Application

Using a compatible wearable web application setup, configure the BirdSpot application to load the HTTPS forwarding URL generated by ngrok.

Launch BirdSpot on the smart glasses. The application should display a waiting screen until an identification result becomes available.

#### Step 4: Capture and Upload a Bird Photo

1. Capture a photo using the smart glasses shutter button.
2. Allow the photo to synchronize with the Meta AI mobile application.
3. Save the photo to the mobile device.
4. Open the mobile upload interface using the generated HTTPS URL followed by `/upload`.
5. Select the captured photo and click **Identify Bird**.

#### Step 5: View Identification Results

The Flask server processes the uploaded image and makes the identification results available to the smart glasses web interface.

The interface polls the server every two seconds for updated results and displays available information, including:

- Predicted bird species.
- Classification confidence score.
- Captured image with detection bounding box.
- Cropped bird image.
- Wikipedia thumbnail and ecological information, when available.

## Known Limitations

- The current smart glasses prototype requires manual photo uploading through a mobile device.
- Audio-based and multimodal classification have not yet been implemented in these prototypes.
- The current implementations rely on pretrained models rather than models selected through formal comparative evaluation.
- Classification performance is limited by the pretrained models and their supported species.
- Wikipedia information retrieval requires an internet connection and may occasionally fail.
- The smart glasses prototype relies on an external server for inference.
- Displayed confidence scores represent individual model predictions, not experimentally measured classification accuracy.

## Research Progress

- [x] Initial webcam-based visual classification prototype
- [x] Initial smart glasses application prototype
- [ ] Visual classification model evaluation
- [ ] Audio classification model development and evaluation
- [ ] Multimodal classification development
- [ ] Comparative accuracy and efficiency analysis
- [ ] Real-time wearable system integration
- [ ] Final research evaluation

## Supporting Documentation

[BirdSpot Prototype Presentation (PDF)](docs/birdspot-prototype-presentation.pdf)

The presentation provides an overview of the initial smart glasses prototype, system architecture, machine learning pipeline, preliminary demonstration, known limitations, and future research directions.

## Research Status

This research is ongoing. The current implementations are preliminary prototypes and do not represent the final thesis methodology, evaluated models, or research findings.
