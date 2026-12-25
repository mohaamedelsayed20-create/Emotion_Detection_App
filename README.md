[README.md](https://github.com/user-attachments/files/36852402/README.md)
# Facial Expression Detection App

A real-time facial expression recognition web application built with **Streamlit**, **MediaPipe Tasks**, **DeepFace**, and **OpenCV**. The app detects faces and estimates visible facial expressions from webcam video or a captured photo.

## Live Demo

**[Try the Streamlit app](https://emotiondetectionapp-k4ny4kfxhmcwsrqsn3jj3f.streamlit.app/)**

> **Note:** Facial expression predictions are not a reliable measure of a person's internal emotional state. This is a demonstration project, not a medical or psychological assessment tool.

## Features

- **Live Camera:** Detect faces and display predicted expressions over the webcam feed.
- **Take Photo:** Capture an image and view the detected face(s) and predicted expression(s).
- **Face bounding boxes:** Highlight detected faces using MediaPipe.
- **Emotion scores:** Display the model's score for the dominant predicted expression.
- **Multiple faces:** Process each face detected in a frame.

The expression classes are **angry, disgust, fear, happy, neutral, sad,** and **surprise**.

## How It Works

1. The browser captures a photo or sends webcam frames to Streamlit.
2. **MediaPipe Face Detector** locates faces using the `blaze_face_short_range.tflite` model.
3. **OpenCV** crops each detected face.
4. **DeepFace** estimates the facial expression for each crop, using `detector_backend="skip"` to avoid detecting the face twice.
5. The app draws a bounding box and the predicted expression on the image.

The live video mode processes selected frames rather than every frame to reduce computational load. Performance depends on server resources and network conditions.

## Tech Stack

- Python
- Streamlit and streamlit-webrtc
- MediaPipe Tasks API (Face Detector)
- DeepFace (pretrained expression analysis)
- TensorFlow / tf-keras
- OpenCV and NumPy

## Project Structure

```text
Emotion_Detection/
├── app.py                         # Streamlit interface and inference pipeline
├── blaze_face_short_range.tflite  # MediaPipe face detection model
├── requirements.txt               # Python dependencies
├── packages.txt                   # Linux system dependencies for cloud deployment
├── .gitignore
└── README.md
```

## Run Locally

**Prerequisites:** Python, pip, and a webcam for camera features. Use a dedicated virtual environment to keep project dependencies separate.

1. Clone your GitHub repository, or download the project files.
2. Open a terminal in the folder containing `app.py`.
3. Create and activate a virtual environment (example for Windows):

   ```powershell
   py -3.11 -m venv .venv
   .venv\Scripts\activate
   ```

4. Install Python dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

5. Confirm `blaze_face_short_range.tflite` is in the same folder as `app.py`.
6. Start the app:

   ```bash
   python -m streamlit run app.py
   ```

7. Open the local URL displayed in the terminal (typically `http://localhost:8501`).

## Usage

- **Take Photo:** Select the photo mode, allow camera access, and capture a picture. The annotated image and prediction scores appear below.
- **Live Camera:** Select the live mode, click **START**, and allow browser camera access. The app displays processed video frames with face annotations.

Browser camera access typically requires **localhost** or an **HTTPS** connection. The hosted app uses Streamlit Community Cloud; live video uses WebRTC and may need additional network configuration in restricted environments.

## Deployment

This project is deployed with **Streamlit Community Cloud** from the GitHub repository's `main` branch, using `app.py` as the entry point.

- `requirements.txt` installs Python packages.
- `packages.txt` installs Linux libraries required by MediaPipe/OpenGL on the hosting environment.
- The `.tflite` model file must be included in the deployed project.

## Limitations

- Facial expression labels are estimates and may be incorrect, especially with poor lighting, occlusion, unusual angles, or low-resolution images.
- DeepFace inference can be slow on CPU-only hosting, so live video may have noticeable delay.
- A camera stream working in the browser does not necessarily mean every frame was successfully analyzed.
- This application uses **pretrained** models. The custom CNN experiments and FER2013 evaluation performed during development are **not part of this deployed app**.
- Avoid using predictions to make decisions about a person's wellbeing, intent, or suitability.

## Future Improvements

- Image upload from disk
- Full seven-class score visualization
- Improved error reporting and live-stream performance
- Optional comparison with a separately trained CNN

## Acknowledgments

Built using the open-source Streamlit, MediaPipe, DeepFace, and OpenCV ecosystems. Refer to each project's documentation and license for details.
