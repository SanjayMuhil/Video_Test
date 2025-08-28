#!/usr/bin/env python3
"""
AI-Powered Proctoring System
Complete Python implementation with face detection, eye tracking, voice analysis, and reporting
"""

import cv2
import numpy as np
import mediapipe as mp
import threading
import queue
import json
import time
import os
import sqlite3
from datetime import datetime
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import librosa
import scipy.signal
from sklearn.cluster import DBSCAN
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import pygame
import warnings
warnings.filterwarnings("ignore")

class DatabaseManager:
    """Handles all database operations for the proctoring system"""
    
    def __init__(self, db_path="proctoring.db"):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Initialize database with required tables"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Sessions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                candidate_name TEXT NOT NULL,
                start_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                end_time TIMESTAMP,
                duration INTEGER,
                status TEXT DEFAULT 'active',
                video_path TEXT,
                total_alerts INTEGER DEFAULT 0
            )
        ''')
        
        # Alerts table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER,
                alert_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                message TEXT NOT NULL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                metadata TEXT,
                FOREIGN KEY (session_id) REFERENCES sessions (id)
            )
        ''')
        
        # Detection results table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS detection_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                face_count INTEGER,
                eye_gaze_direction TEXT,
                head_pose TEXT,
                attention_score REAL,
                noise_level REAL,
                voice_activity BOOLEAN,
                FOREIGN KEY (session_id) REFERENCES sessions (id)
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def create_session(self, candidate_name):
        """Create a new proctoring session"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO sessions (candidate_name) VALUES (?)",
            (candidate_name,)
        )
        session_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return session_id
    
    def add_alert(self, session_id, alert_type, severity, message, metadata=None):
        """Add an alert to the database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO alerts (session_id, alert_type, severity, message, metadata)
            VALUES (?, ?, ?, ?, ?)
        ''', (session_id, alert_type, severity, message, json.dumps(metadata) if metadata else None))
        conn.commit()
        conn.close()
    
    def add_detection_result(self, session_id, face_count, eye_gaze, head_pose, 
                           attention_score, noise_level, voice_activity):
        """Add detection results to database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO detection_results 
            (session_id, face_count, eye_gaze_direction, head_pose, attention_score, noise_level, voice_activity)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (session_id, face_count, eye_gaze, head_pose, attention_score, noise_level, voice_activity))
        conn.commit()
        conn.close()
    
    def end_session(self, session_id):
        """End a proctoring session"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Update session end time and calculate duration
        cursor.execute('''
            UPDATE sessions 
            SET end_time = CURRENT_TIMESTAMP,
                status = 'completed',
                duration = (julianday(CURRENT_TIMESTAMP) - julianday(start_time)) * 24 * 60 * 60
            WHERE id = ?
        ''', (session_id,))
        
        # Update total alerts count
        cursor.execute('''
            UPDATE sessions 
            SET total_alerts = (SELECT COUNT(*) FROM alerts WHERE session_id = ?)
            WHERE id = ?
        ''', (session_id, session_id))
        
        conn.commit()
        conn.close()

class FaceDetectionSystem:
    """Advanced face detection and analysis using MediaPipe"""
    
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_drawing = mp.solutions.drawing_utils
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=5,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=0, min_detection_confidence=0.5
        )
        
        # Eye landmark indices
        self.LEFT_EYE_LANDMARKS = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        self.RIGHT_EYE_LANDMARKS = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        
        # Head pose estimation points
        self.FACE_3D_POINTS = np.array([
            (0.0, 0.0, 0.0),          # Nose tip
            (0.0, -330.0, -65.0),     # Chin
            (-225.0, 170.0, -135.0),  # Left eye left corner
            (225.0, 170.0, -135.0),   # Right eye right corner
            (-150.0, -150.0, -125.0), # Left mouth corner
            (150.0, -150.0, -125.0)   # Right mouth corner
        ])
        
    def detect_faces(self, image):
        """Detect faces and return count with bounding boxes"""
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_detection.process(rgb_image)
        
        faces = []
        if results.detections:
            for detection in results.detections:
                bboxC = detection.location_data.relative_bounding_box
                h, w, _ = image.shape
                bbox = int(bboxC.xmin * w), int(bboxC.ymin * h), \
                       int(bboxC.width * w), int(bboxC.height * h)
                confidence = detection.score[0]
                faces.append({
                    'bbox': bbox,
                    'confidence': confidence
                })
        
        return len(faces), faces
    
    def analyze_eye_gaze(self, image):
        """Analyze eye gaze direction and attention level"""
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_image)
        
        if not results.multi_face_landmarks:
            return "no_face", 0.0
        
        landmarks = results.multi_face_landmarks[0]
        h, w, _ = image.shape
        
        # Get eye landmarks
        left_eye_points = [(landmarks.landmark[i].x * w, landmarks.landmark[i].y * h) 
                          for i in self.LEFT_EYE_LANDMARKS]
        right_eye_points = [(landmarks.landmark[i].x * w, landmarks.landmark[i].y * h) 
                           for i in self.RIGHT_EYE_LANDMARKS]
        
        # Calculate eye aspect ratio (EAR)
        left_ear = self.calculate_ear(left_eye_points)
        right_ear = self.calculate_ear(right_eye_points)
        avg_ear = (left_ear + right_ear) / 2.0
        
        # Determine gaze direction (simplified)
        nose_tip = landmarks.landmark[1]
        left_eye_center = np.mean(left_eye_points, axis=0)
        right_eye_center = np.mean(right_eye_points, axis=0)
        
        eye_center = (left_eye_center + right_eye_center) / 2
        nose_pos = (nose_tip.x * w, nose_tip.y * h)
        
        # Calculate horizontal deviation
        horizontal_deviation = (nose_pos[0] - eye_center[0]) / w
        
        if abs(horizontal_deviation) < 0.02:
            gaze_direction = "center"
        elif horizontal_deviation < -0.02:
            gaze_direction = "left"
        else:
            gaze_direction = "right"
        
        # Attention score based on EAR and gaze stability
        attention_score = min(1.0, avg_ear * 5.0) if avg_ear > 0.15 else 0.0
        
        return gaze_direction, attention_score
    
    def calculate_ear(self, eye_points):
        """Calculate Eye Aspect Ratio"""
        if len(eye_points) < 6:
            return 0.0
        
        # Vertical distances
        A = np.linalg.norm(np.array(eye_points[1]) - np.array(eye_points[5]))
        B = np.linalg.norm(np.array(eye_points[2]) - np.array(eye_points[4]))
        
        # Horizontal distance
        C = np.linalg.norm(np.array(eye_points[0]) - np.array(eye_points[3]))
        
        if C == 0:
            return 0.0
        
        ear = (A + B) / (2.0 * C)
        return ear
    
    def estimate_head_pose(self, image):
        """Estimate head pose using facial landmarks"""
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_image)
        
        if not results.multi_face_landmarks:
            return "unknown", (0, 0, 0)
        
        landmarks = results.multi_face_landmarks[0]
        h, w, _ = image.shape
        
        # 2D image points
        image_points = np.array([
            (landmarks.landmark[1].x * w, landmarks.landmark[1].y * h),     # Nose tip
            (landmarks.landmark[152].x * w, landmarks.landmark[152].y * h), # Chin
            (landmarks.landmark[226].x * w, landmarks.landmark[226].y * h), # Left eye left corner
            (landmarks.landmark[446].x * w, landmarks.landmark[446].y * h), # Right eye right corner
            (landmarks.landmark[57].x * w, landmarks.landmark[57].y * h),   # Left mouth corner
            (landmarks.landmark[287].x * w, landmarks.landmark[287].y * h)  # Right mouth corner
        ], dtype="double")
        
        # Camera matrix
        focal_length = w
        center = (w/2, h/2)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype="double")
        
        # Distortion coefficients
        dist_coeffs = np.zeros((4, 1))
        
        # Solve PnP
        (success, rotation_vector, translation_vector) = cv2.solvePnP(
            self.FACE_3D_POINTS, image_points, camera_matrix, dist_coeffs, 
            flags=cv2.SOLVEPNP_ITERATIVE
        )
        
        if success:
            # Convert rotation vector to angles
            rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
            angles, _, _, _, _, _ = cv2.RQDecomp3x3(rotation_matrix)
            
            x_angle, y_angle, z_angle = angles[0] * 180 / np.pi, angles[1] * 180 / np.pi, angles[2] * 180 / np.pi
            
            # Determine head pose
            if abs(y_angle) > 20:
                pose = "turned_away"
            elif abs(x_angle) > 15:
                pose = "tilted"
            else:
                pose = "forward"
            
            return pose, (x_angle, y_angle, z_angle)
        
        return "unknown", (0, 0, 0)

class AudioAnalysisSystem:
    """Advanced audio analysis for voice detection and background noise analysis"""
    
    def __init__(self, sample_rate=44100, chunk_size=1024):
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.audio_buffer = []
        pygame.mixer.init(frequency=sample_rate, size=-16, channels=2, buffer=chunk_size)
        
    def analyze_audio_file(self, audio_file_path):
        """Analyze uploaded audio file for voice activity and speaker detection"""
        try:
            # Load audio file
            audio, sr = librosa.load(audio_file_path, sr=self.sample_rate)
            
            # Voice Activity Detection
            voice_activity = self.detect_voice_activity(audio, sr)
            
            # Background noise analysis
            noise_level = self.analyze_background_noise(audio)
            
            # Speaker diarization (simplified)
            speaker_segments = self.detect_multiple_speakers(audio, sr)
            
            # Audio quality metrics
            quality_metrics = self.calculate_audio_quality(audio, sr)
            
            return {
                'voice_activity': voice_activity,
                'noise_level': noise_level,
                'speaker_count': len(speaker_segments),
                'speaker_segments': speaker_segments,
                'quality_metrics': quality_metrics,
                'duration': len(audio) / sr
            }
            
        except Exception as e:
            print(f"Audio analysis error: {e}")
            return None
    
    def detect_voice_activity(self, audio, sr):
        """Detect voice activity in audio signal"""
        # Calculate short-time energy
        frame_length = int(0.025 * sr)  # 25ms frames
        hop_length = int(0.010 * sr)    # 10ms hop
        
        # Calculate energy
        energy = np.array([
            sum(abs(audio[i:i+frame_length]**2))
            for i in range(0, len(audio), hop_length)
        ])
        
        # Voice activity detection threshold
        energy_threshold = np.mean(energy) * 0.1
        voice_frames = energy > energy_threshold
        
        # Calculate voice activity percentage
        voice_activity_ratio = np.sum(voice_frames) / len(voice_frames)
        
        return {
            'voice_activity_ratio': voice_activity_ratio,
            'total_voice_time': np.sum(voice_frames) * hop_length / sr,
            'is_voice_detected': voice_activity_ratio > 0.1
        }
    
    def analyze_background_noise(self, audio):
        """Analyze background noise level"""
        # Calculate noise floor (bottom 10th percentile)
        noise_floor = np.percentile(np.abs(audio), 10)
        
        # Calculate signal-to-noise ratio
        signal_power = np.mean(audio**2)
        noise_power = noise_floor**2
        snr = 10 * np.log10(signal_power / noise_power) if noise_power > 0 else float('inf')
        
        # Spectral analysis for noise characteristics
        n_fft = 2048
        stft = librosa.stft(audio, n_fft=n_fft)
        magnitude = np.abs(stft)
        
        # Detect consistent background noise
        noise_consistency = np.std(np.mean(magnitude, axis=1))
        
        return {
            'noise_floor': float(noise_floor),
            'snr_db': float(snr),
            'noise_consistency': float(noise_consistency),
            'has_background_noise': noise_floor > 0.01
        }
    
    def detect_multiple_speakers(self, audio, sr):
        """Simplified speaker diarization"""
        # Extract MFCC features
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
        
        # Segment audio into chunks
        segment_length = sr * 2  # 2-second segments
        segments = []
        
        for i in range(0, len(audio), segment_length):
            segment = audio[i:i+segment_length]
            if len(segment) >= sr:  # At least 1 second
                segment_mfcc = librosa.feature.mfcc(y=segment, sr=sr, n_mfcc=13)
                segments.append(np.mean(segment_mfcc, axis=1))
        
        if len(segments) < 2:
            return [{'start': 0, 'end': len(audio)/sr, 'speaker': 1}]
        
        # Clustering for speaker identification
        segments = np.array(segments)
        clustering = DBSCAN(eps=0.5, min_samples=1).fit(segments)
        
        # Create speaker segments
        speaker_segments = []
        for i, label in enumerate(clustering.labels_):
            start_time = i * 2
            end_time = min((i + 1) * 2, len(audio) / sr)
            speaker_segments.append({
                'start': start_time,
                'end': end_time,
                'speaker': label + 1
            })
        
        return speaker_segments
    
    def calculate_audio_quality(self, audio, sr):
        """Calculate audio quality metrics"""
        # Dynamic range
        dynamic_range = np.max(audio) - np.min(audio)
        
        # Zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(audio)[0]
        avg_zcr = np.mean(zcr)
        
        # Spectral centroid
        spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
        avg_spectral_centroid = np.mean(spectral_centroid)
        
        return {
            'dynamic_range': float(dynamic_range),
            'zero_crossing_rate': float(avg_zcr),
            'spectral_centroid': float(avg_spectral_centroid),
            'quality_score': min(1.0, dynamic_range * 2)  # Simplified quality score
        }

class VideoAnalysisSystem:
    """Video analysis for uploaded video files"""
    
    def __init__(self):
        self.face_detector = FaceDetectionSystem()
        self.audio_analyzer = AudioAnalysisSystem()
    
    def analyze_video_file(self, video_path, progress_callback=None):
        """Comprehensive video analysis"""
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            return None
        
        # Video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0
        
        # Analysis results
        results = {
            'video_info': {
                'fps': fps,
                'total_frames': total_frames,
                'duration': duration
            },
            'face_analysis': [],
            'violations': [],
            'summary': {}
        }
        
        frame_count = 0
        violation_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Analyze every 30th frame (1 FPS analysis)
            if frame_count % int(fps) == 0:
                # Face detection
                face_count, faces = self.face_detector.detect_faces(frame)
                
                # Eye gaze analysis
                gaze_direction, attention_score = self.face_detector.analyze_eye_gaze(frame)
                
                # Head pose estimation
                head_pose, pose_angles = self.face_detector.estimate_head_pose(frame)
                
                # Record analysis
                frame_analysis = {
                    'timestamp': frame_count / fps,
                    'face_count': face_count,
                    'gaze_direction': gaze_direction,
                    'head_pose': head_pose,
                    'attention_score': attention_score,
                    'pose_angles': pose_angles
                }
                
                results['face_analysis'].append(frame_analysis)
                
                # Check for violations
                if face_count == 0:
                    violation_count += 1
                    results['violations'].append({
                        'type': 'no_face',
                        'timestamp': frame_count / fps,
                        'severity': 'high',
                        'description': 'No face detected - candidate may be away'
                    })
                elif face_count > 1:
                    violation_count += 1
                    results['violations'].append({
                        'type': 'multiple_faces',
                        'timestamp': frame_count / fps,
                        'severity': 'high',
                        'description': f'Multiple faces detected ({face_count})'
                    })
                
                if gaze_direction != 'center' and attention_score < 0.5:
                    violation_count += 1
                    results['violations'].append({
                        'type': 'attention',
                        'timestamp': frame_count / fps,
                        'severity': 'medium',
                        'description': f'Low attention - looking {gaze_direction}'
                    })
                
                if head_pose == 'turned_away':
                    violation_count += 1
                    results['violations'].append({
                        'type': 'head_pose',
                        'timestamp': frame_count / fps,
                        'severity': 'high',
                        'description': 'Head turned away from camera'
                    })
            
            frame_count += 1
            
            # Progress callback
            if progress_callback:
                progress = (frame_count / total_frames) * 100
                progress_callback(progress)
        
        cap.release()
        
        # Generate summary
        results['summary'] = {
            'total_violations': violation_count,
            'violation_rate': violation_count / (total_frames / fps) * 60,  # violations per minute
            'avg_attention_score': np.mean([f['attention_score'] for f in results['face_analysis']]),
            'face_detection_rate': np.mean([1 if f['face_count'] > 0 else 0 for f in results['face_analysis']]) * 100
        }
        
        return results

class ProctoringGUI:
    """Main GUI application for the proctoring system"""
    
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("AI Proctoring System")
        self.root.geometry("1200x800")
        
        # Initialize systems
        self.db_manager = DatabaseManager()
        self.face_detector = FaceDetectionSystem()
        self.audio_analyzer = AudioAnalysisSystem()
        self.video_analyzer = VideoAnalysisSystem()
        
        # State variables
        self.current_session_id = None
        self.is_monitoring = False
        self.camera_thread = None
        self.cap = None
        
        self.setup_gui()
        
    def setup_gui(self):
        """Setup the GUI interface"""
        # Main notebook for tabs
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Live Monitoring Tab
        self.monitoring_frame = ttk.Frame(notebook)
        notebook.add(self.monitoring_frame, text="Live Monitoring")
        self.setup_monitoring_tab()
        
        # Video Analysis Tab
        self.analysis_frame = ttk.Frame(notebook)
        notebook.add(self.analysis_frame, text="Video Analysis")
        self.setup_analysis_tab()
        
        # Reports Tab
        self.reports_frame = ttk.Frame(notebook)
        notebook.add(self.reports_frame, text="Reports")
        self.setup_reports_tab()
        
    def setup_monitoring_tab(self):
        """Setup live monitoring interface"""
        # Control panel
        control_frame = ttk.Frame(self.monitoring_frame)
        control_frame.pack(fill="x", padx=5, pady=5)
        
        # Candidate name
        ttk.Label(control_frame, text="Candidate Name:").pack(side="left")
        self.candidate_name_var = tk.StringVar()
        ttk.Entry(control_frame, textvariable=self.candidate_name_var, width=20).pack(side="left", padx=5)
        
        # Start/Stop buttons
        self.start_btn = ttk.Button(control_frame, text="Start Monitoring", command=self.start_monitoring)
        self.start_btn.pack(side="left", padx=5)
        
        self.stop_btn = ttk.Button(control_frame, text="Stop Monitoring", command=self.stop_monitoring, state="disabled")
        self.stop_btn.pack(side="left", padx=5)
        
        # Video display frame
        video_frame = ttk.Frame(self.monitoring_frame)
        video_frame.pack(fill="both", expand=True, padx=5, pady=5)
        
        # Video canvas
        self.video_canvas = tk.Canvas(video_frame, bg="black", width=640, height=480)
        self.video_canvas.pack(side="left", padx=5)
        
        # Status panel
        status_frame = ttk.Frame(video_frame)
        status_frame.pack(side="right", fill="y", padx=5)
        
        ttk.Label(status_frame, text="Detection Status", font=("Arial", 12, "bold")).pack()
        
        # Status indicators
        self.status_vars = {
            'face_count': tk.StringVar(value="Face Count: 0"),
            'gaze_direction': tk.StringVar(value="Gaze: Unknown"),
            'head_pose': tk.StringVar(value="Head Pose: Unknown"),
            'attention_score': tk.StringVar(value="Attention: 0%"),
            'alerts_count': tk.StringVar(value="Alerts: 0")
        }
        
        for var in self.status_vars.values():
            ttk.Label(status_frame, textvariable=var).pack(anchor="w", pady=2)
        
        # Alerts display
        ttk.Label(status_frame, text="Recent Alerts", font=("Arial", 10, "bold")).pack(pady=(10, 5))
        
        self.alerts_listbox = tk.Listbox(status_frame, height=10, width=30)
        self.alerts_listbox.pack(fill="both", expand=True)
        
        scrollbar = ttk.Scrollbar(status_frame, orient="vertical", command=self.alerts_listbox.yview)
        scrollbar.pack(side="right", fill="y")
        self.alerts_listbox.configure(yscrollcommand=scrollbar.set)
    
    def setup_analysis_tab(self):
        """Setup video analysis interface"""
        # File selection
        file_frame = ttk.Frame(self.analysis_frame)
        file_frame.pack(fill="x", padx=5, pady=5)
        
        ttk.Label(file_frame, text="Select Video File:").pack(side="left")
        self.video_path_var = tk.StringVar()
        ttk.Entry(file_frame, textvariable=self.video_path_var, width=50).pack(side="left", padx=5)
        
        ttk.Button(file_frame, text="Browse", command=self.browse_video_file).pack(side="left", padx=5)
        ttk.Button(file_frame, text="Analyze Video", command=self.analyze_video).pack(side="left", padx=5)
        
        # Progress bar
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(self.analysis_frame, variable=self.progress_var, maximum=100)
        self.progress_bar.pack(fill="x", padx=5, pady=5)
        
        # Results display
        results_frame = ttk.Frame(self.analysis_frame)
        results_frame.pack(fill="both", expand=True, padx=5, pady=5)
        
        self.results_text = tk.Text(results_frame, wrap="word")
        self.results_text.pack(side="left", fill="both", expand=True)
        
        results_scrollbar = ttk.Scrollbar(results_frame, orient="vertical", command=self.results_text.yview)
        results_scrollbar.pack(side="right", fill="y")
        self.results_text.configure(yscrollcommand=results_scrollbar.set)
    
    def setup_reports_tab(self):
        """Setup reports interface"""
        # Session selection
        session_frame = ttk.Frame(self.reports_frame)
        session_frame.pack(fill="x", padx=5, pady=5)
        
        ttk.Label(session_frame, text="Select Session:").pack(side="left")
        self.session_var = tk.StringVar()
        self.session_combo = ttk.Combobox(session_frame, textvariable=self.session_var, width=30)
        self.session_combo.pack(side="left", padx=5)
        
        ttk.Button(session_frame, text="Refresh", command=self.refresh_sessions).pack(side="left", padx=5)
        ttk.Button(session_frame, text="Generate Report", command=self.generate_report).pack(side="left", padx=5)
        
        # Report display
        self.report_text = tk.Text(self.reports_frame, wrap="word")
        self.report_text.pack(fill="both", expand=True, padx=5, pady=5)
        
        report_scrollbar = ttk.Scrollbar(self.reports_frame, orient="vertical", command=self.report_text.yview)
        report_scrollbar.pack(side="right", fill="y")
        self.report_text.configure(yscrollcommand=report_scrollbar.set)
        
        # Initialize session list
        self.refresh_sessions()
    
    def start_monitoring(self):
        """Start live monitoring session"""
        candidate_name = self.candidate_name_var.get().strip()
        if not candidate_name:
            messagebox.showerror("Error", "Please enter candidate name")
            return
        
        # Create new session
        self.current_session_id = self.db_manager.create_session(candidate_name)
        
        # Initialize camera
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Could not open camera")
            return
        
        self.is_monitoring = True
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        
        # Start monitoring thread
        self.camera_thread = threading.Thread(target=self.monitoring_loop)
        self.camera_thread.daemon = True
        self.camera_thread.start()
        
        messagebox.showinfo("Success", f"Monitoring started for {candidate_name}")
    
    def stop_monitoring(self):
        """Stop live monitoring session"""
        self.is_monitoring = False
        
        if self.cap:
            self.cap.release()
        
        if self.current_session_id:
            self.db_manager.end_session(self.current_session_id)
        
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        
        messagebox.showinfo("Success", "Monitoring session ended")
    
    def monitoring_loop(self):
        """Main monitoring loop"""
        alert_count = 0
        
        while self.is_monitoring:
            ret, frame = self.cap.read()
            if not ret:
                continue
            
            try:
                # Face detection
                face_count, faces = self.face_detector.detect_faces(frame)
                
                # Eye gaze analysis
                gaze_direction, attention_score = self.face_detector.analyze_eye_gaze(frame)
                
                # Head pose estimation
                head_pose, pose_angles = self.face_detector.estimate_head_pose(frame)
                
                # Update status display
                self.root.after(0, self.update_status_display, 
                              face_count, gaze_direction, head_pose, attention_score, alert_count)
                
                # Store detection results
                self.db_manager.add_detection_result(
                    self.current_session_id, face_count, gaze_direction, 
                    head_pose, attention_score, 0.0, True
                )
                
                # Check for violations and generate alerts
                alerts = self.check_violations(face_count, gaze_direction, head_pose, attention_score)
                
                for alert in alerts:
                    alert_count += 1
                    self.db_manager.add_alert(
                        self.current_session_id, alert['type'], 
                        alert['severity'], alert['message']
                    )
                    self.root.after(0, self.add_alert_to_display, alert)
                
                # Draw detection results on frame
                annotated_frame = self.draw_annotations(frame, faces, gaze_direction, head_pose)
                
                # Display frame
                self.root.after(0, self.update_video_display, annotated_frame)
                
            except Exception as e:
                print(f"Monitoring error: {e}")
            
            time.sleep(0.1)  # 10 FPS processing
    
    def check_violations(self, face_count, gaze_direction, head_pose, attention_score):
        """Check for proctoring violations"""
        alerts = []
        current_time = datetime.now().strftime("%H:%M:%S")
        
        if face_count == 0:
            alerts.append({
                'type': 'no_face',
                'severity': 'high',
                'message': f'{current_time} - No face detected',
                'timestamp': current_time
            })
        elif face_count > 1:
            alerts.append({
                'type': 'multiple_faces',
                'severity': 'high',
                'message': f'{current_time} - Multiple faces detected ({face_count})',
                'timestamp': current_time
            })
        
        if gaze_direction != 'center' and attention_score < 0.3:
            alerts.append({
                'type': 'attention',
                'severity': 'medium',
                'message': f'{current_time} - Low attention, looking {gaze_direction}',
                'timestamp': current_time
            })
        
        if head_pose == 'turned_away':
            alerts.append({
                'type': 'head_pose',
                'severity': 'high',
                'message': f'{current_time} - Head turned away from camera',
                'timestamp': current_time
            })
        
        return alerts
    
    def update_status_display(self, face_count, gaze_direction, head_pose, attention_score, alert_count):
        """Update status display in GUI"""
        self.status_vars['face_count'].set(f"Face Count: {face_count}")
        self.status_vars['gaze_direction'].set(f"Gaze: {gaze_direction}")
        self.status_vars['head_pose'].set(f"Head Pose: {head_pose}")
        self.status_vars['attention_score'].set(f"Attention: {int(attention_score*100)}%")
        self.status_vars['alerts_count'].set(f"Alerts: {alert_count}")
    
    def add_alert_to_display(self, alert):
        """Add alert to the alerts listbox"""
        alert_text = f"[{alert['severity'].upper()}] {alert['message']}"
        self.alerts_listbox.insert(0, alert_text)
        
        # Keep only last 50 alerts
        if self.alerts_listbox.size() > 50:
            self.alerts_listbox.delete(50, tk.END)
        
        # Color coding
        if alert['severity'] == 'high':
            self.alerts_listbox.itemconfig(0, {'fg': 'red'})
        elif alert['severity'] == 'medium':
            self.alerts_listbox.itemconfig(0, {'fg': 'orange'})
    
    def draw_annotations(self, frame, faces, gaze_direction, head_pose):
        """Draw detection annotations on frame"""
        annotated_frame = frame.copy()
        
        # Draw face bounding boxes
        for face in faces:
            x, y, w, h = face['bbox']
            confidence = face['confidence']
            
            # Draw bounding box
            cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Draw confidence
            cv2.putText(annotated_frame, f"Face: {confidence:.2f}", 
                       (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Draw status text
        cv2.putText(annotated_frame, f"Gaze: {gaze_direction}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(annotated_frame, f"Pose: {head_pose}", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return annotated_frame
    
    def update_video_display(self, frame):
        """Update video display in GUI"""
        # Convert frame to PhotoImage
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_resized = cv2.resize(frame_rgb, (640, 480))
        
        from PIL import Image, ImageTk
        image = Image.fromarray(frame_resized)
        photo = ImageTk.PhotoImage(image=image)
        
        # Update canvas
        self.video_canvas.delete("all")
        self.video_canvas.create_image(320, 240, image=photo)
        self.video_canvas.image = photo  # Keep a reference
    
    def browse_video_file(self):
        """Browse for video file"""
        file_path = filedialog.askopenfilename(
            title="Select Video File",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")]
        )
        if file_path:
            self.video_path_var.set(file_path)
    
    def analyze_video(self):
        """Analyze uploaded video file"""
        video_path = self.video_path_var.get()
        if not video_path or not os.path.exists(video_path):
            messagebox.showerror("Error", "Please select a valid video file")
            return
        
        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(tk.END, "Analyzing video, please wait...\n")
        self.root.update()
        
        # Start analysis in thread to prevent GUI freezing
        analysis_thread = threading.Thread(target=self.run_video_analysis, args=(video_path,))
        analysis_thread.daemon = True
        analysis_thread.start()
    
    def run_video_analysis(self, video_path):
        """Run video analysis in separate thread"""
        try:
            # Progress callback
            def progress_callback(progress):
                self.root.after(0, lambda: self.progress_var.set(progress))
            
            # Analyze video
            results = self.video_analyzer.analyze_video_file(video_path, progress_callback)
            
            if results:
                # Format results for display
                report = self.format_video_analysis_results(results)
                self.root.after(0, self.display_video_results, report)
            else:
                self.root.after(0, lambda: messagebox.showerror("Error", "Video analysis failed"))
                
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Error", f"Analysis error: {e}"))
        finally:
            self.root.after(0, lambda: self.progress_var.set(0))
    
    def format_video_analysis_results(self, results):
        """Format video analysis results for display"""
        report = []
        report.append("=" * 60)
        report.append("VIDEO ANALYSIS REPORT")
        report.append("=" * 60)
        report.append("")
        
        # Video information
        video_info = results['video_info']
        report.append("VIDEO INFORMATION:")
        report.append(f"Duration: {video_info['duration']:.2f} seconds")
        report.append(f"FPS: {video_info['fps']:.2f}")
        report.append(f"Total Frames: {video_info['total_frames']}")
        report.append("")
        
        # Summary
        summary = results['summary']
        report.append("ANALYSIS SUMMARY:")
        report.append(f"Total Violations: {summary['total_violations']}")
        report.append(f"Violation Rate: {summary['violation_rate']:.2f} per minute")
        report.append(f"Average Attention Score: {summary['avg_attention_score']:.2f}")
        report.append(f"Face Detection Rate: {summary['face_detection_rate']:.1f}%")
        report.append("")
        
        # Violations breakdown
        if results['violations']:
            report.append("VIOLATIONS DETECTED:")
            report.append("-" * 40)
            
            violation_types = {}
            for violation in results['violations']:
                v_type = violation['type']
                if v_type not in violation_types:
                    violation_types[v_type] = []
                violation_types[v_type].append(violation)
            
            for v_type, violations in violation_types.items():
                report.append(f"\n{v_type.upper().replace('_', ' ')} ({len(violations)} occurrences):")
                for violation in violations[:10]:  # Show first 10
                    timestamp = violation['timestamp']
                    mins, secs = divmod(int(timestamp), 60)
                    report.append(f"  [{mins:02d}:{secs:02d}] {violation['description']}")
                
                if len(violations) > 10:
                    report.append(f"  ... and {len(violations) - 10} more")
        else:
            report.append("No violations detected in the video.")
        
        return "\n".join(report)
    
    def display_video_results(self, report):
        """Display video analysis results"""
        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(tk.END, report)
    
    def refresh_sessions(self):
        """Refresh session list for reports"""
        conn = sqlite3.connect(self.db_manager.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            SELECT id, candidate_name, start_time, status, total_alerts 
            FROM sessions 
            ORDER BY start_time DESC
        """)
        sessions = cursor.fetchall()
        conn.close()
        
        session_list = []
        for session in sessions:
            session_id, name, start_time, status, alerts = session
            session_text = f"{session_id} - {name} ({start_time}) [{status}] - {alerts} alerts"
            session_list.append(session_text)
        
        self.session_combo['values'] = session_list
    
    def generate_report(self):
        """Generate detailed report for selected session"""
        selected_session = self.session_var.get()
        if not selected_session:
            messagebox.showerror("Error", "Please select a session")
            return
        
        # Extract session ID
        session_id = int(selected_session.split(' - ')[0])
        
        # Generate report
        report = self.create_session_report(session_id)
        
        # Display report
        self.report_text.delete(1.0, tk.END)
        self.report_text.insert(tk.END, report)
    
    def create_session_report(self, session_id):
        """Create detailed session report"""
        conn = sqlite3.connect(self.db_manager.db_path)
        cursor = conn.cursor()
        
        # Get session info
        cursor.execute("SELECT * FROM sessions WHERE id = ?", (session_id,))
        session = cursor.fetchone()
        
        # Get alerts
        cursor.execute("""
            SELECT alert_type, severity, message, timestamp 
            FROM alerts 
            WHERE session_id = ? 
            ORDER BY timestamp
        """, (session_id,))
        alerts = cursor.fetchall()
        
        # Get detection results
        cursor.execute("""
            SELECT face_count, eye_gaze_direction, head_pose, attention_score, timestamp
            FROM detection_results 
            WHERE session_id = ? 
            ORDER BY timestamp
        """, (session_id,))
        detections = cursor.fetchall()
        
        conn.close()
        
        # Format report
        report = []
        report.append("=" * 70)
        report.append("PROCTORING SESSION REPORT")
        report.append("=" * 70)
        report.append("")
        
        if session:
            report.append("SESSION INFORMATION:")
            report.append(f"Session ID: {session[0]}")
            report.append(f"Candidate: {session[1]}")
            report.append(f"Start Time: {session[2]}")
            report.append(f"End Time: {session[3] if session[3] else 'Ongoing'}")
            report.append(f"Duration: {session[4] if session[4] else 'N/A'} seconds")
            report.append(f"Status: {session[5]}")
            report.append(f"Total Alerts: {session[6]}")
            report.append("")
        
        # Alert summary
        if alerts:
            report.append("ALERT SUMMARY:")
            alert_counts = {}
            severity_counts = {'high': 0, 'medium': 0, 'low': 0}
            
            for alert in alerts:
                alert_type, severity, message, timestamp = alert
                alert_counts[alert_type] = alert_counts.get(alert_type, 0) + 1
                severity_counts[severity] = severity_counts.get(severity, 0) + 1
            
            report.append("By Type:")
            for alert_type, count in alert_counts.items():
                report.append(f"  {alert_type.replace('_', ' ').title()}: {count}")
            
            report.append("\nBy Severity:")
            for severity, count in severity_counts.items():
                report.append(f"  {severity.title()}: {count}")
            report.append("")
            
            # Recent alerts
            report.append("RECENT ALERTS (Last 20):")
            report.append("-" * 50)
            for alert in alerts[-20:]:
                alert_type, severity, message, timestamp = alert
                report.append(f"[{severity.upper()}] {timestamp} - {message}")
        else:
            report.append("No alerts recorded for this session.")
        
        # Detection statistics
        if detections:
            report.append("\nDETECTION STATISTICS:")
            face_counts = [d[0] for d in detections]
            attention_scores = [d[3] for d in detections if d[3] is not None]
            
            report.append(f"Average Face Count: {np.mean(face_counts):.2f}")
            report.append(f"Face Detection Rate: {(sum(1 for f in face_counts if f > 0) / len(face_counts) * 100):.1f}%")
            
            if attention_scores:
                report.append(f"Average Attention Score: {np.mean(attention_scores):.2f}")
                report.append(f"Minimum Attention Score: {min(attention_scores):.2f}")
        
        report.append("\n" + "=" * 70)
        report.append("End of Report")
        
        return "\n".join(report)
    
    def run(self):
        """Run the GUI application"""
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.root.mainloop()
    
    def on_closing(self):
        """Handle application closing"""
        if self.is_monitoring:
            self.stop_monitoring()
        self.root.destroy()

# Additional utility functions and classes

class ReportGenerator:
    """Generate detailed reports in various formats"""
    
    @staticmethod
    def generate_pdf_report(session_data, output_path):
        """Generate PDF report (requires reportlab)"""
        try:
            from reportlab.lib.pagesizes import letter
            from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
            from reportlab.lib.styles import getSampleStyleSheet
            
            doc = SimpleDocTemplate(output_path, pagesize=letter)
            styles = getSampleStyleSheet()
            story = []
            
            # Title
            title = Paragraph("Proctoring Session Report", styles['Title'])
            story.append(title)
            story.append(Spacer(1, 12))
            
            # Content
            content = Paragraph(session_data, styles['Normal'])
            story.append(content)
            
            doc.build(story)
            return True
        except ImportError:
            print("ReportLab not installed. Install with: pip install reportlab")
            return False
    
    @staticmethod
    def generate_csv_alerts(session_id, db_path, output_path):
        """Export alerts to CSV format"""
        import csv
        
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("""
            SELECT alert_type, severity, message, timestamp 
            FROM alerts 
            WHERE session_id = ? 
            ORDER BY timestamp
        """, (session_id,))
        alerts = cursor.fetchall()
        conn.close()
        
        with open(output_path, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['Alert Type', 'Severity', 'Message', 'Timestamp'])
            writer.writerows(alerts)

def install_requirements():
    """Install required Python packages"""
    requirements = [
        'opencv-python',
        'mediapipe',
        'numpy',
        'librosa',
        'scikit-learn',
        'matplotlib',
        'pygame',
        'pillow',
        'reportlab'  # Optional for PDF reports
    ]
    
    print("Installing required packages...")
    import subprocess
    import sys
    
    for package in requirements:
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
            print(f"✓ {package} installed successfully")
        except subprocess.CalledProcessError:
            print(f"✗ Failed to install {package}")

def main():
    """Main function to run the proctoring system"""
    print("AI Proctoring System")
    print("===================")
    
    # Check if running for the first time
    if not os.path.exists("proctoring.db"):
        print("First time setup detected.")
        install_choice = input("Do you want to install required packages? (y/n): ")
        if install_choice.lower() == 'y':
            install_requirements()
    
    try:
        # Create and run the GUI application
        app = ProctoringGUI()
        app.run()
    except Exception as e:
        print(f"Error starting application: {e}")
        print("\nTroubleshooting:")
        print("1. Make sure you have a camera connected")
        print("2. Install required packages: pip install opencv-python mediapipe numpy librosa scikit-learn matplotlib pygame pillow")
        print("3. Check that your Python version is 3.7 or higher")

if __name__ == "__main__":
    main()