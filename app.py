import os
import threading
import cv2
import numpy as np
import streamlit as st
import mediapipe as mp
from deepface import DeepFace
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'blaze_face_short_range.tflite')
st.set_page_config(page_title='Facial Expression Detection', layout='wide')
st.title('Facial Expression Detection')
st.caption('Estimates visible facial expressions, not a person\'s internal emotional state.')

if not os.path.isfile(MODEL_PATH):
    st.error('Missing blaze_face_short_range.tflite. Download it from your Kaggle notebook Output and put it next to app.py.')
    st.stop()

@st.cache_resource
def make_detector():
    opts = vision.FaceDetectorOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.IMAGE,
        min_detection_confidence=0.5,
    )
    return vision.FaceDetector.create_from_options(opts)

# MediaPipe detector may be shared across callback threads, so serialize access.
_detector_lock = threading.Lock()

def analyze_frame(frame_bgr):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    with _detector_lock:
        detections = make_detector().detect(image).detections
    h, w = frame_bgr.shape[:2]
    output = frame_bgr.copy()
    results = []
    for det in detections:
        box = det.bounding_box
        x1, y1 = max(0, box.origin_x), max(0, box.origin_y)
        x2 = min(w, box.origin_x + box.width)
        y2 = min(h, box.origin_y + box.height)
        if x2 <= x1 or y2 <= y1:
            continue
        crop = frame_bgr[y1:y2, x1:x2]
        try:
            analysis = DeepFace.analyze(
                img_path=crop, actions=['emotion'],
                detector_backend='skip', enforce_detection=False, silent=True
            )[0]
            emotion = analysis['dominant_emotion']
            score = float(analysis['emotion'][emotion])
            results.append((emotion, score))
            label = f'{emotion}: {score:.1f}%'
        except Exception:
            label = 'Analysis unavailable'
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(output, label, (x1, max(18, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return output, results

mode = st.radio('Mode', ['Take Photo', 'Live Camera'], horizontal=True)
if mode == 'Take Photo':
    shot = st.camera_input('Take a picture')
    if shot is not None:
        array = np.frombuffer(shot.getvalue(), np.uint8)
        bgr = cv2.imdecode(array, cv2.IMREAD_COLOR)
        if bgr is None:
            st.error('Could not read image.')
        else:
            result, predictions = analyze_frame(bgr)
            st.image(cv2.cvtColor(result, cv2.COLOR_BGR2RGB), channels='RGB')
            if predictions:
                for emotion, score in predictions:
                    st.write(f'{emotion}: {score:.1f}%')
            else:
                st.info('No face detected.')
else:
    st.info('Click START and allow camera access. Processing may be slow on CPU.')
    class EmotionProcessor(VideoProcessorBase):
        def __init__(self):
            self.counter = 0
            self.last_frame = None
        def recv(self, frame):
            bgr = frame.to_ndarray(format='bgr24')
            self.counter += 1
            # Analyze every 8th frame; reuse the last annotated frame in between.
            if self.counter % 8 == 1 or self.last_frame is None:
                try:
                    self.last_frame, _ = analyze_frame(bgr)
                except Exception:
                    self.last_frame = bgr
            # Display current frame with the last known result if dimensions match.
            if self.last_frame is not None and self.last_frame.shape == bgr.shape:
                display = self.last_frame
            else:
                display = bgr
            import av
            return av.VideoFrame.from_ndarray(display, format='bgr24')
    webrtc_streamer(
        key='emotion-live',
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=EmotionProcessor,
        media_stream_constraints={'video': True, 'audio': False},
        async_processing=True,
    )
