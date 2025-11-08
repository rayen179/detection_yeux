# Drowsiness Detection System

## Overview

This is a real-time drowsiness detection application built with Streamlit that monitors a user's eyes using computer vision to detect signs of drowsiness. The system uses MediaPipe's Face Mesh to track facial landmarks and calculates the Eye Aspect Ratio (EAR) to determine if eyes are closed for extended periods. When drowsiness is detected (eyes closed for 10+ seconds), the system triggers an alert with audio notifications.

The application uses WebRTC technology via streamlit-webrtc to access the user's browser camera, making it fully functional in cloud environments like Replit without requiring local camera hardware on the server.

The primary use case is driver safety monitoring, helping prevent accidents caused by drowsy driving.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
- **Framework**: Streamlit web application
- **UI Layout**: Wide layout configuration for better camera feed display
- **Real-time Display**: Video stream processing with overlay annotations showing eye tracking and EAR metrics
- **Visual Feedback**: Color-coded alerts (red for drowsiness detection) and on-screen status indicators

**Rationale**: Streamlit was chosen for rapid prototyping and ease of deployment, providing a simple way to create an interactive web interface with minimal code. The wide layout maximizes the camera feed visibility.

### Computer Vision Pipeline
- **Face Detection**: MediaPipe Face Mesh for real-time facial landmark detection
- **Eye Tracking**: Monitors 6 specific landmarks per eye (LEFT_EYE: [362, 385, 387, 263, 373, 380], RIGHT_EYE: [33, 160, 158, 133, 153, 144])
- **Drowsiness Algorithm**: Eye Aspect Ratio (EAR) calculation
  - Formula: EAR = (A + B) / (2.0 * C), where A and B are vertical eye distances, C is horizontal
  - Threshold: EAR < 0.25 indicates closed eyes
  - Time-based detection: 10 consecutive seconds of closed eyes triggers alert

**Rationale**: MediaPipe provides robust, cross-platform face mesh detection with good performance. The EAR algorithm is a well-established method in drowsiness detection research, offering reliable results with minimal computational overhead. The 10-second threshold balances between false positives (normal blinking) and genuine drowsiness detection.

**Alternatives Considered**: 
- Dlib face detection (rejected due to heavier computational requirements)
- Haar Cascades (rejected due to lower accuracy)

### Alert System
- **Audio Generation**: Programmatic beep generation using NumPy wave synthesis
- **Alert Pattern**: Three-tone sequence (1000Hz → 1200Hz → 1000Hz) with 0.3s beeps and 0.2s silence intervals
- **File Format**: 44.1kHz WAV file for broad compatibility

**Rationale**: Generating alerts programmatically eliminates external audio file dependencies and ensures consistent alert sounds across deployments. The three-beep pattern is attention-grabbing without being overly jarring.

### Video Streaming Architecture
- **WebRTC Integration**: streamlit-webrtc for browser-to-server real-time video streaming
- **VideoTransformer Pattern**: Custom DrowsinessDetector class inheriting from VideoTransformerBase
- **Threading Model**: Async processing with state exposed via transformer attributes
- **Client-Side Camera Access**: WebRTC accesses the user's browser camera, eliminating need for server-side hardware

**Rationale**: WebRTC enables the application to run in cloud environments (like Replit) by accessing the user's local camera through their browser. The VideoTransformer pattern provides a clean abstraction for frame-by-frame processing while respecting Streamlit's threading constraints.

### Data Processing
- **Image Processing**: OpenCV (cv2) for frame manipulation and annotation
- **Numerical Computations**: NumPy for array operations and audio synthesis
- **Spatial Calculations**: SciPy's distance module for Euclidean distance calculations in EAR formula

**Rationale**: These libraries are industry-standard for computer vision and numerical processing, providing optimized implementations and extensive community support.

### Architecture Patterns
- **Modular Function Design**: Separate functions for EAR calculation, eye point extraction, and alert generation
- **Stateful Processing**: Time-based tracking requires maintaining state across frames to count consecutive seconds of closed eyes
- **Real-time Processing**: Frame-by-frame analysis pipeline optimized for low latency

**Pros**:
- Lightweight and fast processing
- No external API dependencies for core functionality
- Can run entirely client-side

**Cons**:
- Limited to single-user monitoring
- Requires consistent lighting conditions
- No historical data storage or analytics

## External Dependencies

### Core Libraries
- **Streamlit**: Web application framework for UI and deployment
- **streamlit-webrtc**: WebRTC integration for browser camera access
- **OpenCV (cv2)**: Image processing operations and frame annotation
- **MediaPipe**: Google's ML solution for face mesh detection and landmark tracking
- **NumPy**: Numerical computations, array operations, and audio wave generation
- **SciPy**: Spatial distance calculations for EAR metric
- **av (PyAV)**: Video frame encoding/decoding for WebRTC pipeline

### Hardware Requirements
- Browser with webcam access (Chrome, Firefox, Edge recommended)
- Audio output capability for alert playback
- Stable internet connection for WebRTC communication

### No External Services
This application runs without external API calls, databases, or cloud services. Video processing happens in real-time between the browser and server, ensuring privacy. The WebRTC connection is peer-to-peer style with STUN servers for NAT traversal only.

### Future Integration Considerations
- Could integrate with cloud storage for logging drowsiness events
- Potential integration with vehicle systems (CAN bus) for automotive deployment
- Mobile deployment considerations for smartphone-based monitoring