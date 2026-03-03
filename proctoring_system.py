import cv2
import numpy as np
import mediapipe as mp
import time
import json
import os
from datetime import datetime
import argparse
import sys

class FaceDetectionAnalyzer:
    """Advanced face detection and analysis system without GUI"""
    
    def __init__(self):
        # Initialize MediaPipe components
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_drawing = mp.solutions.drawing_utils
        
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=5,  # Detect up to 5 faces
            refine_landmarks=True,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=1,
            min_detection_confidence=0.7
        )
        
        # Eye landmark indices for eye tracking
        self.LEFT_EYE_LANDMARKS = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        self.RIGHT_EYE_LANDMARKS = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        
        # Analysis results storage
        self.analysis_results = []
        self.session_stats = {
            'total_frames': 0,
            'faces_detected_frames': 0,
            'multiple_faces_frames': 0,
            'no_face_frames': 0,
            'max_faces_in_frame': 0,
            'total_faces_detected': 0,
            'eye_tracking_successful_frames': 0,
            'average_face_confidence': 0,
            'average_attention_score': 0
        }
    
    def analyze_frame(self, frame):
        """Comprehensive frame analysis"""
        frame_result = {
            'timestamp': time.time(),
            'faces': [],
            'face_count': 0,
            'eye_tracking_data': [],
            'frame_quality': self._assess_frame_quality(frame),
            'alerts': []
        }
        
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, _ = frame.shape
        
        # Face detection
        detection_results = self.face_detection.process(rgb_frame)
        mesh_results = self.face_mesh.process(rgb_frame)
        
        if detection_results.detections:
            frame_result['face_count'] = len(detection_results.detections)
            
            for i, detection in enumerate(detection_results.detections):
                face_data = self._analyze_single_face(detection, mesh_results, i, w, h, frame)
                frame_result['faces'].append(face_data)
                
                # Extract eye tracking data
                if face_data.get('eye_tracking'):
                    frame_result['eye_tracking_data'].append(face_data['eye_tracking'])
        
        # Generate alerts based on analysis
        frame_result['alerts'] = self._generate_frame_alerts(frame_result)
        
        # Update session statistics
        self._update_session_stats(frame_result)
        
        return frame_result
    
    def _analyze_single_face(self, detection, mesh_results, face_index, w, h, frame):
        """Detailed analysis of a single face"""
        # Bounding box
        bboxC = detection.location_data.relative_bounding_box
        bbox = (
            int(bboxC.xmin * w),
            int(bboxC.ymin * h),
            int(bboxC.width * w),
            int(bboxC.height * h)
        )
        
        confidence = detection.score[0]
        
        face_data = {
            'face_id': face_index,
            'bbox': bbox,
            'confidence': float(confidence),
            'center_x': bbox[0] + bbox[2] // 2,
            'center_y': bbox[1] + bbox[3] // 2,
            'area': bbox[2] * bbox[3],
            'position_score': self._calculate_position_score(bbox, w, h)
        }
        
        # Advanced analysis with mesh landmarks
        if mesh_results.multi_face_landmarks and face_index < len(mesh_results.multi_face_landmarks):
            landmarks = mesh_results.multi_face_landmarks[face_index]
            
            # Eye tracking analysis
            eye_analysis = self._perform_eye_tracking(landmarks, w, h)
            face_data['eye_tracking'] = eye_analysis
            
            # Head pose estimation
            head_pose = self._estimate_head_pose(landmarks, w, h)
            face_data['head_pose'] = head_pose
            
            # Attention scoring
            face_data['attention_score'] = self._calculate_attention_score(face_data)
            
            # Facial feature analysis
            face_data['facial_features'] = self._analyze_facial_features(landmarks, w, h)
        
        return face_data
    
    def _perform_eye_tracking(self, landmarks, w, h):
        """Comprehensive eye tracking analysis"""
        try:
            # Extract eye coordinates
            left_eye_points = [(landmarks.landmark[i].x * w, landmarks.landmark[i].y * h) 
                              for i in self.LEFT_EYE_LANDMARKS]
            right_eye_points = [(landmarks.landmark[i].x * w, landmarks.landmark[i].y * h) 
                               for i in self.RIGHT_EYE_LANDMARKS]
            
            # Calculate Eye Aspect Ratios
            left_ear = self._calculate_ear(left_eye_points)
            right_ear = self._calculate_ear(right_eye_points)
            avg_ear = (left_ear + right_ear) / 2.0
            
            # Eye state classification
            eye_state = "open" if avg_ear > 0.25 else "closed" if avg_ear < 0.15 else "partially_closed"
            
            # Gaze direction estimation
            gaze_direction = self._estimate_gaze_direction(landmarks, w, h)
            
            # Eye tracking quality assessment
            tracking_quality = self._assess_eye_tracking_quality(left_eye_points, right_eye_points)
            
            return {
                'left_ear': float(left_ear),
                'right_ear': float(right_ear),
                'average_ear': float(avg_ear),
                'eye_state': eye_state,
                'gaze_direction': gaze_direction,
                'tracking_quality': tracking_quality,
                'eye_symmetry': abs(left_ear - right_ear),
                'successful_tracking': tracking_quality > 0.7
            }
        except Exception as e:
            return {
                'error': f"Eye tracking failed: {str(e)}",
                'successful_tracking': False
            }
    
    def _calculate_ear(self, eye_points):
        """Calculate Eye Aspect Ratio"""
        if len(eye_points) < 6:
            return 0.3
        
        try:
            # Vertical distances
            A = np.linalg.norm(np.array(eye_points[1]) - np.array(eye_points[5]))
            B = np.linalg.norm(np.array(eye_points[2]) - np.array(eye_points[4]))
            
            # Horizontal distance
            C = np.linalg.norm(np.array(eye_points[0]) - np.array(eye_points[3]))
            
            if C == 0:
                return 0.3
            
            ear = (A + B) / (2.0 * C)
            return max(0.0, min(1.0, ear))
        except:
            return 0.3
    
    def _estimate_gaze_direction(self, landmarks, w, h):
        """Estimate gaze direction"""
        try:
            nose_tip = landmarks.landmark[1]
            left_eye_center = landmarks.landmark[33]
            right_eye_center = landmarks.landmark[263]
            
            eye_center_x = (left_eye_center.x + right_eye_center.x) / 2
            horizontal_deviation = nose_tip.x - eye_center_x
            
            if abs(horizontal_deviation) < 0.015:
                return 'center'
            elif horizontal_deviation < -0.03:
                return 'looking_right'
            elif horizontal_deviation > 0.03:
                return 'looking_left'
            else:
                return 'slightly_off_center'
        except:
            return 'unknown'
    
    def _estimate_head_pose(self, landmarks, w, h):
        """Estimate head pose angles"""
        try:
            # 3D model points (approximate)
            model_points = np.array([
                (0.0, 0.0, 0.0),          # Nose tip
                (0.0, -330.0, -65.0),     # Chin
                (-225.0, 170.0, -135.0),  # Left eye left corner
                (225.0, 170.0, -135.0),   # Right eye right corner
            ], dtype=np.float64)
            
            # 2D image points
            image_points = np.array([
                (landmarks.landmark[1].x * w, landmarks.landmark[1].y * h),     # Nose tip
                (landmarks.landmark[152].x * w, landmarks.landmark[152].y * h), # Chin
                (landmarks.landmark[226].x * w, landmarks.landmark[226].y * h), # Left eye corner
                (landmarks.landmark[446].x * w, landmarks.landmark[446].y * h)  # Right eye corner
            ], dtype=np.float64)
            
            # Camera matrix
            focal_length = w
            center = (w/2, h/2)
            camera_matrix = np.array([
                [focal_length, 0, center[0]],
                [0, focal_length, center[1]],
                [0, 0, 1]
            ], dtype=np.float64)
            
            dist_coeffs = np.zeros((4, 1))
            
            success, rotation_vector, _ = cv2.solvePnP(
                model_points, image_points, camera_matrix, dist_coeffs
            )
            
            if success:
                rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
                angles, _, _, _, _, _ = cv2.RQDecomp3x3(rotation_matrix)
                
                return {
                    'yaw': float(angles[1]),    # Left-right rotation
                    'pitch': float(angles[0]),  # Up-down rotation
                    'roll': float(angles[2]),   # Tilt rotation
                    'pose_quality': 'good' if abs(angles[1]) < 20 and abs(angles[0]) < 15 else 'poor'
                }
        except:
            pass
        
        return {
            'yaw': 0, 'pitch': 0, 'roll': 0,
            'pose_quality': 'failed'
        }
    
    def _analyze_facial_features(self, landmarks, w, h):
        """Analyze facial features for additional insights"""
        try:
            # Mouth analysis
            mouth_landmarks = [78, 81, 13, 311, 308, 324, 318]
            mouth_points = [(landmarks.landmark[i].x * w, landmarks.landmark[i].y * h) 
                           for i in mouth_landmarks]
            
            if len(mouth_points) >= 4:
                mouth_height = abs(mouth_points[3][1] - mouth_points[1][1])
                mouth_width = abs(mouth_points[0][0] - mouth_points[2][0])
                mouth_ratio = mouth_height / mouth_width if mouth_width > 0 else 0
                mouth_state = 'open' if mouth_ratio > 0.03 else 'closed'
            else:
                mouth_ratio = 0
                mouth_state = 'unknown'
            
            return {
                'mouth_ratio': float(mouth_ratio),
                'mouth_state': mouth_state
            }
        except:
            return {'mouth_ratio': 0, 'mouth_state': 'unknown'}
    
    def _calculate_attention_score(self, face_data):
        """Calculate comprehensive attention score"""
        score = 1.0
        
        # Face detection confidence
        score *= face_data.get('confidence', 0.5)
        
        # Position score (centered faces get higher scores)
        score *= face_data.get('position_score', 0.5)
        
        # Eye tracking quality
        eye_tracking = face_data.get('eye_tracking', {})
        if eye_tracking.get('successful_tracking'):
            if eye_tracking['eye_state'] == 'open':
                score *= 1.0
            elif eye_tracking['eye_state'] == 'partially_closed':
                score *= 0.7
            else:
                score *= 0.3
            
            # Gaze direction bonus
            if eye_tracking['gaze_direction'] == 'center':
                score *= 1.0
            elif eye_tracking['gaze_direction'] in ['slightly_off_center']:
                score *= 0.8
            else:
                score *= 0.6
        else:
            score *= 0.5
        
        # Head pose bonus
        head_pose = face_data.get('head_pose', {})
        if head_pose.get('pose_quality') == 'good':
            score *= 1.0
        else:
            score *= 0.7
        
        return max(0.0, min(1.0, score))
    
    def _calculate_position_score(self, bbox, w, h):
        """Calculate how well positioned the face is in frame"""
        face_center_x = bbox[0] + bbox[2] // 2
        face_center_y = bbox[1] + bbox[3] // 2
        
        # Distance from center
        center_distance = np.sqrt((face_center_x - w//2)**2 + (face_center_y - h//2)**2)
        max_distance = np.sqrt((w//2)**2 + (h//2)**2)
        
        position_score = 1.0 - (center_distance / max_distance)
        return max(0.0, min(1.0, position_score))
    
    def _assess_frame_quality(self, frame):
        """Assess frame quality for analysis"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Calculate sharpness using Laplacian variance
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # Calculate brightness
        brightness = np.mean(gray)
        
        # Quality assessment
        if laplacian_var > 500 and 50 < brightness < 200:
            quality = 'excellent'
        elif laplacian_var > 200 and 30 < brightness < 220:
            quality = 'good'
        elif laplacian_var > 100:
            quality = 'fair'
        else:
            quality = 'poor'
        
        return {
            'sharpness_score': float(laplacian_var),
            'brightness_score': float(brightness),
            'overall_quality': quality
        }
    
    def _assess_eye_tracking_quality(self, left_eye_points, right_eye_points):
        """Assess quality of eye tracking"""
        try:
            # Check if we have enough points
            if len(left_eye_points) < 6 or len(right_eye_points) < 6:
                return 0.0
            
            # Calculate eye point spread (better tracking = more spread points)
            left_spread = np.std([p[0] for p in left_eye_points]) + np.std([p[1] for p in left_eye_points])
            right_spread = np.std([p[0] for p in right_eye_points]) + np.std([p[1] for p in right_eye_points])
            
            avg_spread = (left_spread + right_spread) / 2
            
            # Normalize to 0-1 scale
            quality = min(1.0, avg_spread / 10.0)
            return quality
        except:
            return 0.0
    
    def _generate_frame_alerts(self, frame_result):
        """Generate alerts based on frame analysis"""
        alerts = []
        
        face_count = frame_result['face_count']
        
        if face_count == 0:
            alerts.append({
                'type': 'no_face_detected',
                'severity': 'high',
                'message': 'No face detected in frame'
            })
        elif face_count > 1:
            alerts.append({
                'type': 'multiple_faces_detected',
                'severity': 'critical',
                'message': f'Multiple faces detected: {face_count} faces'
            })
        
        # Check individual face alerts
        for face in frame_result['faces']:
            if face.get('attention_score', 0) < 0.3:
                alerts.append({
                    'type': 'low_attention',
                    'severity': 'medium',
                    'message': f'Low attention score: {face["attention_score"]:.3f}'
                })
            
            eye_tracking = face.get('eye_tracking', {})
            if not eye_tracking.get('successful_tracking'):
                alerts.append({
                    'type': 'eye_tracking_failed',
                    'severity': 'medium',
                    'message': 'Eye tracking failed for detected face'
                })
            elif eye_tracking.get('gaze_direction') not in ['center', 'slightly_off_center']:
                alerts.append({
                    'type': 'gaze_away',
                    'severity': 'medium',
                    'message': f'Looking away: {eye_tracking["gaze_direction"]}'
                })
        
        return alerts
    
    def _update_session_stats(self, frame_result):
        """Update session statistics"""
        self.session_stats['total_frames'] += 1
        
        face_count = frame_result['face_count']
        if face_count > 0:
            self.session_stats['faces_detected_frames'] += 1
            self.session_stats['total_faces_detected'] += face_count
            
            if face_count > 1:
                self.session_stats['multiple_faces_frames'] += 1
            
            if face_count > self.session_stats['max_faces_in_frame']:
                self.session_stats['max_faces_in_frame'] = face_count
        else:
            self.session_stats['no_face_frames'] += 1
        
        # Eye tracking success rate
        successful_eye_tracking = any(
            face.get('eye_tracking', {}).get('successful_tracking', False) 
            for face in frame_result['faces']
        )
        if successful_eye_tracking:
            self.session_stats['eye_tracking_successful_frames'] += 1
        
        # Average calculations
        if frame_result['faces']:
            face_confidences = [face['confidence'] for face in frame_result['faces']]
            attention_scores = [face.get('attention_score', 0) for face in frame_result['faces']]
            
            self.session_stats['average_face_confidence'] = (
                (self.session_stats['average_face_confidence'] * (self.session_stats['total_frames'] - 1) + 
                 np.mean(face_confidences)) / self.session_stats['total_frames']
            )
            
            self.session_stats['average_attention_score'] = (
                (self.session_stats['average_attention_score'] * (self.session_stats['total_frames'] - 1) + 
                 np.mean(attention_scores)) / self.session_stats['total_frames']
            )
    
    def analyze_camera_live(self, duration_seconds=30, camera_index=0):
        """Analyze live camera feed"""
        print(f"Starting live camera analysis for {duration_seconds} seconds...")
        print(f"Using camera index: {camera_index}")
        
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            print(f"Error: Could not open camera {camera_index}")
            return None
        
        start_time = time.time()
        frame_count = 0
        
        try:
            while (time.time() - start_time) < duration_seconds:
                ret, frame = cap.read()
                if not ret:
                    print("Failed to capture frame")
                    continue
                
                # Analyze frame
                result = self.analyze_frame(frame)
                self.analysis_results.append(result)
                
                frame_count += 1
                
                # Print progress
                elapsed = time.time() - start_time
                if frame_count % 30 == 0:  # Print every 30 frames
                    print(f"Progress: {elapsed:.1f}s / {duration_seconds}s - Frames processed: {frame_count}")
        
        except KeyboardInterrupt:
            print("\nAnalysis interrupted by user")
        
        finally:
            cap.release()
        
        print(f"\nAnalysis completed. Processed {frame_count} frames in {time.time() - start_time:.2f} seconds")
        return self.analysis_results
    
    def analyze_video_file(self, video_path):
        """Analyze video file"""
        if not os.path.exists(video_path):
            print(f"Error: Video file not found: {video_path}")
            return None
        
        print(f"Analyzing video file: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("Error: Could not open video file")
            return None
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0
        
        print(f"Video properties: {total_frames} frames, {fps:.2f} FPS, {duration:.2f}s duration")
        
        frame_count = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Analyze every nth frame to speed up processing
                if frame_count % max(1, int(fps // 2)) == 0:  # Analyze 2 frames per second
                    result = self.analyze_frame(frame)
                    result['video_timestamp'] = frame_count / fps
                    self.analysis_results.append(result)
                
                frame_count += 1
                
                # Progress update
                if frame_count % int(fps * 10) == 0:  # Every 10 seconds
                    progress = (frame_count / total_frames) * 100
                    print(f"Progress: {progress:.1f}% - {frame_count}/{total_frames} frames")
        
        except KeyboardInterrupt:
            print("\nAnalysis interrupted by user")
        
        finally:
            cap.release()
        
        print(f"Analysis completed. Processed {len(self.analysis_results)} analysis points")
        return self.analysis_results
    
    def generate_comprehensive_report(self):
        """Generate comprehensive analysis report"""
        if not self.analysis_results:
            return "No analysis data available"
        
        report = []
        report.append("=" * 80)
        report.append("COMPREHENSIVE FACE DETECTION & EYE TRACKING ANALYSIS REPORT")
        report.append("=" * 80)
        report.append("")
        
        # Session Overview
        report.append("SESSION OVERVIEW:")
        report.append("-" * 40)
        report.append(f"Total Frames Analyzed: {self.session_stats['total_frames']:,}")
        report.append(f"Frames with Faces Detected: {self.session_stats['faces_detected_frames']:,} "
                     f"({self.session_stats['faces_detected_frames']/self.session_stats['total_frames']*100:.1f}%)")
        report.append(f"Frames with No Faces: {self.session_stats['no_face_frames']:,} "
                     f"({self.session_stats['no_face_frames']/self.session_stats['total_frames']*100:.1f}%)")
        report.append(f"Frames with Multiple Faces: {self.session_stats['multiple_faces_frames']:,} "
                     f"({self.session_stats['multiple_faces_frames']/self.session_stats['total_frames']*100:.1f}%)")
        report.append(f"Maximum Faces in Single Frame: {self.session_stats['max_faces_in_frame']}")
        report.append(f"Total Faces Detected: {self.session_stats['total_faces_detected']:,}")
        report.append("")
        
        # Detection Quality Metrics
        report.append("DETECTION QUALITY METRICS:")
        report.append("-" * 40)
        report.append(f"Average Face Detection Confidence: {self.session_stats['average_face_confidence']:.3f}")
        report.append(f"Average Attention Score: {self.session_stats['average_attention_score']:.3f}")
        report.append(f"Eye Tracking Success Rate: "
                     f"{self.session_stats['eye_tracking_successful_frames']/self.session_stats['total_frames']*100:.1f}%")
        report.append("")
        
        # Eye Tracking Analysis
        eye_tracking_data = []
        gaze_directions = {}
        eye_states = {}
        
        for result in self.analysis_results:
            for face in result['faces']:
                eye_data = face.get('eye_tracking', {})
                if eye_data.get('successful_tracking'):
                    eye_tracking_data.append(eye_data)
                    
                    gaze_dir = eye_data.get('gaze_direction', 'unknown')
                    gaze_directions[gaze_dir] = gaze_directions.get(gaze_dir, 0) + 1
                    
                    eye_state = eye_data.get('eye_state', 'unknown')
                    eye_states[eye_state] = eye_states.get(eye_state, 0) + 1
        
        report.append("EYE TRACKING ANALYSIS:")
        report.append("-" * 40)
        if eye_tracking_data:
            avg_left_ear = np.mean([data['left_ear'] for data in eye_tracking_data])
            avg_right_ear = np.mean([data['right_ear'] for data in eye_tracking_data])
            avg_ear = np.mean([data['average_ear'] for data in eye_tracking_data])
            
            report.append(f"Average Eye Aspect Ratio: {avg_ear:.3f}")
            report.append(f"Left Eye Average EAR: {avg_left_ear:.3f}")
            report.append(f"Right Eye Average EAR: {avg_right_ear:.3f}")
            report.append("")
            
            report.append("Gaze Direction Distribution:")
            for gaze_dir, count in sorted(gaze_directions.items()):
                percentage = (count / len(eye_tracking_data)) * 100
                report.append(f"  {gaze_dir.replace('_', ' ').title()}: {count} ({percentage:.1f}%)")
            report.append("")
            
            report.append("Eye State Distribution:")
            for eye_state, count in sorted(eye_states.items()):
                percentage = (count / len(eye_tracking_data)) * 100
                report.append(f"  {eye_state.replace('_', ' ').title()}: {count} ({percentage:.1f}%)")
        else:
            report.append("No successful eye tracking data available")
        report.append("")
        
        # Multiple Face Detection Analysis
        report.append("MULTIPLE FACE DETECTION ANALYSIS:")
        report.append("-" * 40)
        
        face_count_distribution = {}
        for result in self.analysis_results:
            count = result['face_count']
            face_count_distribution[count] = face_count_distribution.get(count, 0) + 1
        
        for count, frames in sorted(face_count_distribution.items()):
            percentage = (frames / len(self.analysis_results)) * 100
            if count == 0:
                report.append(f"0 Faces: {frames} frames ({percentage:.1f}%)")
            elif count == 1:
                report.append(f"1 Face: {frames} frames ({percentage:.1f}%)")
            else:
                report.append(f"{count} Faces: {frames} frames ({percentage:.1f}%) [MULTIPLE FACES]")
        report.append("")
        
        # Alert Summary
        all_alerts = []
        for result in self.analysis_results:
            all_alerts.extend(result.get('alerts', []))
        
        report.append("ALERT SUMMARY:")
        report.append("-" * 40)
        report.append(f"Total Alerts Generated: {len(all_alerts)}")
        
        if all_alerts:
            alert_types = {}
            alert_severities = {}
            
            for alert in all_alerts:
                alert_type = alert['type']
                alert_types[alert_type] = alert_types.get(alert_type, 0) + 1
                
                severity = alert['severity']
                alert_severities[severity] = alert_severities.get(severity, 0) + 1
            
            report.append("")
            report.append("Alert Types:")
            for alert_type, count in sorted(alert_types.items()):
                percentage = (count / len(all_alerts)) * 100
                report.append(f"  {alert_type.replace('_', ' ').title()}: {count} ({percentage:.1f}%)")
            
            report.append("")
            report.append("Alert Severities:")
            for severity, count in sorted(alert_severities.items()):
                percentage = (count / len(all_alerts)) * 100
                report.append(f"  {severity.title()}: {count} ({percentage:.1f}%)")
        report.append("")
        
        # Frame Quality Analysis
        frame_qualities = [result.get('frame_quality', {}).get('overall_quality', 'unknown') 
                          for result in self.analysis_results]
        quality_distribution = {}
        for quality in frame_qualities:
            quality_distribution[quality] = quality_distribution.get(quality, 0) + 1
        
        report.append("FRAME QUALITY ANALYSIS:")
        report.append("-" * 40)
        for quality, count in sorted(quality_distribution.items()):
            percentage = (count / len(frame_qualities)) * 100
            report.append(f"  {quality.title()}: {count} frames ({percentage:.1f}%)")
        report.append("")
        
        # Detailed Timeline (sample)
        report.append("DETAILED ANALYSIS TIMELINE (First 10 detections):")
        report.append("-" * 40)
        for i, result in enumerate(self.analysis_results[:10]):
            timestamp = result.get('video_timestamp', result.get('timestamp', i))
            face_count = result['face_count']
            
            if isinstance(timestamp, float):
                if 'video_timestamp' in result:
                    time_str = f"{int(timestamp//60):02d}:{int(timestamp%60):02d}"
                else:
                    time_str = f"Frame {i}"
            else:
                time_str = f"Frame {i}"
            
            report.append(f"[{time_str}] Faces: {face_count}")
            
            for j, face in enumerate(result.get('faces', [])):
                confidence = face.get('confidence', 0)
                attention = face.get('attention_score', 0)
                eye_tracking = face.get('eye_tracking', {})
                
                report.append(f"  Face {j+1}: Confidence={confidence:.3f}, Attention={attention:.3f}")
                
                if eye_tracking.get('successful_tracking'):
                    gaze = eye_tracking.get('gaze_direction', 'unknown')
                    eye_state = eye_tracking.get('eye_state', 'unknown')
                    report.append(f"    Eyes: {eye_state}, Gaze: {gaze}")
                else:
                    report.append(f"    Eyes: tracking failed")
            
            if result.get('alerts'):
                report.append(f"  Alerts: {len(result['alerts'])}")
                for alert in result['alerts']:
                    report.append(f"    - {alert['severity'].upper()}: {alert['message']}")
            
            report.append("")
        
        # Summary and Recommendations
        report.append("SUMMARY AND RECOMMENDATIONS:")
        report.append("-" * 40)
        
        # Calculate key metrics for recommendations
        face_detection_rate = (self.session_stats['faces_detected_frames'] / 
                              self.session_stats['total_frames']) * 100
        multiple_face_rate = (self.session_stats['multiple_faces_frames'] / 
                             self.session_stats['total_frames']) * 100
        eye_tracking_success = (self.session_stats['eye_tracking_successful_frames'] / 
                               self.session_stats['total_frames']) * 100
        
        if face_detection_rate > 90:
            report.append("✓ Excellent face detection rate - subject remained visible")
        elif face_detection_rate > 70:
            report.append("⚠ Good face detection rate - minor visibility issues")
        else:
            report.append("✗ Poor face detection rate - significant visibility problems")
        
        if multiple_face_rate > 10:
            report.append("✗ High multiple face detection rate - potential unauthorized persons")
        elif multiple_face_rate > 5:
            report.append("⚠ Moderate multiple face detection - some unauthorized presence")
        else:
            report.append("✓ Low multiple face detection rate - minimal unauthorized presence")
        
        if eye_tracking_success > 80:
            report.append("✓ Excellent eye tracking performance")
        elif eye_tracking_success > 60:
            report.append("⚠ Good eye tracking performance")
        else:
            report.append("✗ Poor eye tracking performance - improve lighting/camera position")
        
        if self.session_stats['average_attention_score'] > 0.7:
            report.append("✓ High average attention score - good engagement")
        elif self.session_stats['average_attention_score'] > 0.5:
            report.append("⚠ Moderate attention score - some distraction detected")
        else:
            report.append("✗ Low attention score - significant distraction or disengagement")
        
        report.append("")
        report.append("=" * 80)
        report.append(f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("=" * 80)
        
        return "\n".join(report)
    
    def export_results_json(self, filename=None):
        """Export analysis results to JSON file"""
        if filename is None:
            filename = f"face_analysis_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        export_data = {
            'session_stats': self.session_stats,
            'analysis_results': self.analysis_results,
            'export_timestamp': datetime.now().isoformat(),
            'total_detections': len(self.analysis_results)
        }
        
        try:
            with open(filename, 'w') as f:
                json.dump(export_data, f, indent=2, default=str)
            print(f"Results exported to: {filename}")
            return filename
        except Exception as e:
            print(f"Error exporting results: {e}")
            return None


def main():
    """Main function to run face detection analysis"""
    parser = argparse.ArgumentParser(description='Face Detection & Eye Tracking Analysis System')
    parser.add_argument('--mode', choices=['camera', 'video'], default='camera',
                       help='Analysis mode: camera (live) or video (file)')
    parser.add_argument('--duration', type=int, default=30,
                       help='Duration for camera analysis in seconds (default: 30)')
    parser.add_argument('--camera', type=int, default=0,
                       help='Camera index for live analysis (default: 0)')
    parser.add_argument('--video', type=str,
                       help='Path to video file for analysis')
    parser.add_argument('--output', type=str,
                       help='Output file path for report (optional)')
    parser.add_argument('--export-json', action='store_true',
                       help='Export results to JSON file')
    
    args = parser.parse_args()
    
    print("Face Detection & Eye Tracking Analysis System")
    print("=" * 50)
    
    # Initialize analyzer
    analyzer = FaceDetectionAnalyzer()
    
    # Run analysis based on mode
    if args.mode == 'camera':
        print(f"Mode: Live camera analysis ({args.duration} seconds)")
        results = analyzer.analyze_camera_live(args.duration, args.camera)
    elif args.mode == 'video':
        if not args.video:
            print("Error: Video file path required for video mode")
            print("Use: python script.py --mode video --video /path/to/video.mp4")
            sys.exit(1)
        print(f"Mode: Video file analysis")
        results = analyzer.analyze_video_file(args.video)
    
    if not results:
        print("Analysis failed or no results generated")
        sys.exit(1)
    
    print("\n" + "=" * 50)
    print("ANALYSIS COMPLETED")
    print("=" * 50)
    
    # Generate and display report
    report = analyzer.generate_comprehensive_report()
    print(report)
    
    # Save report to file if specified
    if args.output:
        try:
            with open(args.output, 'w') as f:
                f.write(report)
            print(f"\nReport saved to: {args.output}")
        except Exception as e:
            print(f"Error saving report: {e}")
    
    # Export JSON if requested
    if args.export_json:
        json_file = analyzer.export_results_json()
        if json_file:
            print(f"JSON data exported to: {json_file}")
    
    # Summary statistics
    print("\n" + "=" * 50)
    print("QUICK SUMMARY")
    print("=" * 50)
    stats = analyzer.session_stats
    print(f"Total Frames Analyzed: {stats['total_frames']:,}")
    print(f"Face Detection Success Rate: {(stats['faces_detected_frames']/stats['total_frames']*100):.1f}%")
    print(f"Multiple Face Detection Rate: {(stats['multiple_faces_frames']/stats['total_frames']*100):.1f}%")
    print(f"Eye Tracking Success Rate: {(stats['eye_tracking_successful_frames']/stats['total_frames']*100):.1f}%")
    print(f"Average Face Confidence: {stats['average_face_confidence']:.3f}")
    print(f"Average Attention Score: {stats['average_attention_score']:.3f}")
    
    # Recommendations
    print("\nRECOMMENDations:")
    face_detection_rate = (stats['faces_detected_frames'] / stats['total_frames']) * 100
    multiple_face_rate = (stats['multiple_faces_frames'] / stats['total_frames']) * 100
    
    if face_detection_rate < 80:
        print("- Improve camera positioning or lighting for better face detection")
    if multiple_face_rate > 5:
        print("- Investigate multiple face detections for security concerns")
    if stats['average_attention_score'] < 0.6:
        print("- Consider attention/engagement issues detected")
    if (stats['eye_tracking_successful_frames']/stats['total_frames']) < 0.7:
        print("- Optimize setup for better eye tracking performance")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nAnalysis interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\nError: {e}")
        print("\nTroubleshooting:")
        print("1. Ensure camera is connected and accessible")
        print("2. Install required packages: pip install opencv-python mediapipe numpy")
        print("3. Check video file path and format")
        print("4. Verify camera permissions")
        sys.exit(1)