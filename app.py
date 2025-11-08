import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
from scipy.spatial import distance
import time
import base64
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, RTCConfiguration
import av

st.set_page_config(
    page_title="Détection de Somnolence",
    page_icon="🚗",
    layout="wide"
)

mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

EAR_THRESHOLD = 0.25
CLOSED_EYES_TIME = 10

RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)


def calculate_ear(eye_points):
    """Calcule l'Eye Aspect Ratio (EAR) pour détecter les yeux fermés"""
    A = distance.euclidean(eye_points[1], eye_points[5])
    B = distance.euclidean(eye_points[2], eye_points[4])
    C = distance.euclidean(eye_points[0], eye_points[3])
    ear = (A + B) / (2.0 * C)
    return ear


def get_eye_points(landmarks, eye_indices, frame_width, frame_height):
    """Extrait les coordonnées des points de l'œil"""
    points = []
    for idx in eye_indices:
        point = landmarks[idx]
        x = int(point.x * frame_width)
        y = int(point.y * frame_height)
        points.append((x, y))
    return np.array(points)


def autoplay_audio(file_path):
    """Joue automatiquement un fichier audio côté client"""
    with open(file_path, "rb") as f:
        data = f.read()
        b64 = base64.b64encode(data).decode()
        md = f"""
            <audio autoplay loop>
            <source src="data:audio/wav;base64,{b64}" type="audio/wav">
            </audio>
            """
        st.markdown(md, unsafe_allow_html=True)


class DrowsinessDetector(VideoTransformerBase):
    """Détecteur de somnolence basé sur MediaPipe Face Mesh"""
    
    def __init__(self):
        self.face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.eyes_closed_start = None
        self.alert_active = False
        self.current_ear = 0.0
        self.elapsed_time = 0.0
        self.face_detected = False
    
    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")
        
        frame_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        frame_height, frame_width = img.shape[:2]
        
        results = self.face_mesh.process(frame_rgb)
        
        if results.multi_face_landmarks:
            self.face_detected = True
            for face_landmarks in results.multi_face_landmarks:
                mp_drawing.draw_landmarks(
                    image=img,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing.DrawingSpec(
                        color=(0, 255, 0), thickness=1, circle_radius=1
                    )
                )
                
                left_eye_points = get_eye_points(
                    face_landmarks.landmark, LEFT_EYE, frame_width, frame_height
                )
                right_eye_points = get_eye_points(
                    face_landmarks.landmark, RIGHT_EYE, frame_width, frame_height
                )
                
                left_ear = calculate_ear(left_eye_points)
                right_ear = calculate_ear(right_eye_points)
                avg_ear = (left_ear + right_ear) / 2.0
                self.current_ear = avg_ear
                
                cv2.polylines(img, [left_eye_points], True, (255, 0, 0), 2)
                cv2.polylines(img, [right_eye_points], True, (255, 0, 0), 2)
                
                if avg_ear < EAR_THRESHOLD:
                    if self.eyes_closed_start is None:
                        self.eyes_closed_start = time.time()
                    
                    self.elapsed_time = time.time() - self.eyes_closed_start
                    
                    cv2.putText(
                        img, "YEUX FERMES!", 
                        (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                        1, (0, 0, 255), 2
                    )
                    
                    if self.elapsed_time >= CLOSED_EYES_TIME:
                        self.alert_active = True
                        
                        cv2.putText(
                            img, "!!! ALERTE !!!", 
                            (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 
                            1.5, (0, 0, 255), 3
                        )
                else:
                    self.eyes_closed_start = None
                    self.alert_active = False
                    self.elapsed_time = 0.0
                    
                    cv2.putText(
                        img, "YEUX OUVERTS", 
                        (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                        1, (0, 255, 0), 2
                    )
        else:
            self.face_detected = False
            self.eyes_closed_start = None
            self.alert_active = False
            self.elapsed_time = 0.0
            self.current_ear = 0.0
            
            cv2.putText(
                img, "Aucun visage detecte", 
                (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                1, (0, 255, 255), 2
            )
        
        return av.VideoFrame.from_ndarray(img, format="bgr24")


def main():
    st.title("🚗 Système de Détection de Somnolence")
    st.markdown("### Surveillance de l'état du conducteur")
    
    if 'last_alert_state' not in st.session_state:
        st.session_state.last_alert_state = False
    
    col1, col2 = st.columns([2, 1])
    
    with col2:
        st.markdown("### 📊 État actuel")
        status_placeholder = st.empty()
        ear_placeholder = st.empty()
        timer_placeholder = st.empty()
        alert_placeholder = st.empty()
        audio_placeholder = st.empty()
    
    with col1:
        st.markdown("### 📹 Caméra en temps réel")
        st.info("💡 Autorisez l'accès à votre caméra dans votre navigateur pour commencer la surveillance.")
        
        webrtc_ctx = webrtc_streamer(
            key="drowsiness-detection",
            video_transformer_factory=DrowsinessDetector,
            rtc_configuration=RTC_CONFIGURATION,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )
    
    if webrtc_ctx.video_transformer:
        detector = webrtc_ctx.video_transformer
        
        if detector.face_detected:
            if detector.elapsed_time > 0:
                status_placeholder.error("👁️ YEUX FERMÉS")
                timer_placeholder.warning(f"⏱️ Durée: {detector.elapsed_time:.1f}s / {CLOSED_EYES_TIME}s")
            else:
                status_placeholder.success("✅ YEUX OUVERTS")
                timer_placeholder.info(f"⏱️ Durée: 0.0s / {CLOSED_EYES_TIME}s")
            
            ear_placeholder.metric("EAR (Eye Aspect Ratio)", f"{detector.current_ear:.3f}")
            
            if detector.alert_active:
                alert_placeholder.error("🚨 ALERTE! RÉVEILLEZ-VOUS! 🚨")
                if not st.session_state.last_alert_state:
                    with audio_placeholder.container():
                        autoplay_audio("alert.wav")
                    st.session_state.last_alert_state = True
            else:
                alert_placeholder.empty()
                if st.session_state.last_alert_state:
                    audio_placeholder.empty()
                    st.session_state.last_alert_state = False
        else:
            status_placeholder.warning("⚠️ Aucun visage détecté")
            ear_placeholder.empty()
            timer_placeholder.empty()
            alert_placeholder.empty()
            if st.session_state.last_alert_state:
                audio_placeholder.empty()
                st.session_state.last_alert_state = False
    else:
        status_placeholder.info("⏸️ En attente de connexion caméra...")
        ear_placeholder.empty()
        timer_placeholder.empty()
        alert_placeholder.empty()
    
    st.markdown("---")
    st.markdown("""
    ### 📋 Comment ça fonctionne:
    1. **Accès caméra**: Autorisez l'accès à votre caméra dans votre navigateur
    2. **Détection du visage**: L'application utilise MediaPipe pour détecter votre visage
    3. **Surveillance des yeux**: Elle surveille en permanence l'état de vos yeux
    4. **Calcul EAR**: L'Eye Aspect Ratio (EAR) détermine si les yeux sont ouverts ou fermés
    5. **Alerte**: Si vos yeux restent fermés pendant 10 secondes, une alerte est déclenchée
    
    ### ⚙️ Paramètres:
    - **Seuil EAR**: {:.2f} (en dessous = yeux fermés)
    - **Temps d'alerte**: {} secondes
    
    ### 💡 Note:
    Cette application accède à la caméra de votre navigateur grâce à WebRTC, ce qui permet son utilisation dans Replit.
    """.format(EAR_THRESHOLD, CLOSED_EYES_TIME))


if __name__ == "__main__":
    main()
