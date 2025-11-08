import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
from scipy.spatial import distance
import time
import base64

# Configuration de la page
st.set_page_config(
    page_title="Détection de Somnolence",
    page_icon="🚗",
    layout="wide"
)

# Initialisation de MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

# Points de repère des yeux dans MediaPipe Face Mesh
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

# Seuil EAR pour détecter les yeux fermés
EAR_THRESHOLD = 0.25
CLOSED_EYES_TIME = 10  # 10 secondes


def calculate_ear(eye_points):
    """Calcule l'Eye Aspect Ratio (EAR) pour détecter les yeux fermés"""
    # Distances verticales
    A = distance.euclidean(eye_points[1], eye_points[5])
    B = distance.euclidean(eye_points[2], eye_points[4])
    # Distance horizontale
    C = distance.euclidean(eye_points[0], eye_points[3])
    
    # Formule EAR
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


def cleanup_resources():
    """Nettoie les ressources (caméra et face_mesh)"""
    if st.session_state.cap is not None:
        st.session_state.cap.release()
        st.session_state.cap = None
    if st.session_state.face_mesh is not None:
        st.session_state.face_mesh.close()
        st.session_state.face_mesh = None


def initialize_session_state():
    """Initialise les variables de session state"""
    if 'running' not in st.session_state:
        st.session_state.running = False
    if 'cap' not in st.session_state:
        st.session_state.cap = None
    if 'face_mesh' not in st.session_state:
        st.session_state.face_mesh = None
    if 'eyes_closed_start' not in st.session_state:
        st.session_state.eyes_closed_start = None
    if 'alert_active' not in st.session_state:
        st.session_state.alert_active = False
    if 'audio_played' not in st.session_state:
        st.session_state.audio_played = False


def main():
    st.title("🚗 Système de Détection de Somnolence")
    st.markdown("### Surveillance de l'état du conducteur")
    
    initialize_session_state()
    
    # Colonnes pour l'interface
    col1, col2 = st.columns([2, 1])
    
    with col2:
        st.markdown("### 📊 État actuel")
        status_placeholder = st.empty()
        ear_placeholder = st.empty()
        timer_placeholder = st.empty()
        alert_placeholder = st.empty()
    
    with col1:
        st.markdown("### 📹 Caméra en temps réel")
        frame_placeholder = st.empty()
    
    # Boutons de contrôle
    start_button = st.button("▶️ Démarrer la surveillance", type="primary")
    stop_button = st.button("⏹️ Arrêter")
    
    if start_button:
        st.session_state.running = True
        st.session_state.eyes_closed_start = None
        st.session_state.alert_active = False
        st.session_state.audio_played = False
        
        if st.session_state.cap is None:
            st.session_state.cap = cv2.VideoCapture(0)
        
        if st.session_state.face_mesh is None:
            st.session_state.face_mesh = mp_face_mesh.FaceMesh(
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
    
    if stop_button:
        st.session_state.running = False
        cleanup_resources()
        st.session_state.eyes_closed_start = None
        st.session_state.alert_active = False
        st.session_state.audio_played = False
    
    if st.session_state.running and st.session_state.cap is not None:
        if not st.session_state.cap.isOpened():
            st.error("❌ Impossible d'accéder à la caméra. Vérifiez que votre caméra est connectée.")
            st.warning("ℹ️ Cliquez sur 'Démarrer la surveillance' pour réessayer.")
            st.session_state.running = False
            cleanup_resources()
        else:
            ret, frame = st.session_state.cap.read()
            
            if not ret:
                st.error("❌ Erreur lors de la lecture de la caméra")
                st.warning("ℹ️ Cliquez sur 'Démarrer la surveillance' pour réessayer.")
                st.session_state.running = False
                cleanup_resources()
            else:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_height, frame_width = frame.shape[:2]
                
                results = st.session_state.face_mesh.process(frame_rgb)
                
                if results.multi_face_landmarks:
                    for face_landmarks in results.multi_face_landmarks:
                        mp_drawing.draw_landmarks(
                            image=frame_rgb,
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
                        
                        cv2.polylines(frame_rgb, [left_eye_points], True, (255, 0, 0), 2)
                        cv2.polylines(frame_rgb, [right_eye_points], True, (255, 0, 0), 2)
                        
                        if avg_ear < EAR_THRESHOLD:
                            if st.session_state.eyes_closed_start is None:
                                st.session_state.eyes_closed_start = time.time()
                            
                            elapsed_time = time.time() - st.session_state.eyes_closed_start
                            
                            status_placeholder.error("👁️ YEUX FERMÉS")
                            ear_placeholder.metric("EAR (Eye Aspect Ratio)", f"{avg_ear:.3f}")
                            timer_placeholder.warning(f"⏱️ Durée: {elapsed_time:.1f}s / {CLOSED_EYES_TIME}s")
                            
                            cv2.putText(
                                frame_rgb, "YEUX FERMES!", 
                                (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                                1, (255, 0, 0), 2
                            )
                            
                            if elapsed_time >= CLOSED_EYES_TIME:
                                if not st.session_state.alert_active:
                                    st.session_state.alert_active = True
                                    st.session_state.audio_played = False
                                
                                alert_placeholder.error("🚨 ALERTE! RÉVEILLEZ-VOUS! 🚨")
                                cv2.putText(
                                    frame_rgb, "!!! ALERTE !!!", 
                                    (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 
                                    1.5, (0, 0, 255), 3
                                )
                                
                                if not st.session_state.audio_played:
                                    autoplay_audio("alert.wav")
                                    st.session_state.audio_played = True
                        else:
                            st.session_state.eyes_closed_start = None
                            st.session_state.alert_active = False
                            st.session_state.audio_played = False
                            
                            status_placeholder.success("✅ YEUX OUVERTS")
                            ear_placeholder.metric("EAR (Eye Aspect Ratio)", f"{avg_ear:.3f}")
                            timer_placeholder.info("⏱️ Durée: 0.0s / 10.0s")
                            alert_placeholder.empty()
                            
                            cv2.putText(
                                frame_rgb, "YEUX OUVERTS", 
                                (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                                1, (0, 255, 0), 2
                            )
                else:
                    status_placeholder.warning("⚠️ Aucun visage détecté")
                    ear_placeholder.empty()
                    timer_placeholder.empty()
                    alert_placeholder.empty()
                    st.session_state.eyes_closed_start = None
                    st.session_state.alert_active = False
                    
                    cv2.putText(
                        frame_rgb, "Aucun visage detecte", 
                        (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                        1, (255, 255, 0), 2
                    )
                
                frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
                
                time.sleep(0.03)
                st.rerun()
    else:
        st.info("👆 Cliquez sur 'Démarrer la surveillance' pour commencer la détection")
        st.markdown("""
        ### 📋 Comment ça fonctionne:
        1. **Détection du visage**: L'application utilise MediaPipe pour détecter votre visage
        2. **Surveillance des yeux**: Elle surveille en permanence l'état de vos yeux
        3. **Calcul EAR**: L'Eye Aspect Ratio (EAR) détermine si les yeux sont ouverts ou fermés
        4. **Alerte**: Si vos yeux restent fermés pendant 10 secondes, une alerte est déclenchée
        
        ### ⚙️ Paramètres:
        - **Seuil EAR**: {:.2f} (en dessous = yeux fermés)
        - **Temps d'alerte**: {} secondes
        """.format(EAR_THRESHOLD, CLOSED_EYES_TIME))


if __name__ == "__main__":
    main()
