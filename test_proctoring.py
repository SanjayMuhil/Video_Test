import unittest
import cv2
import numpy as np
from proctoring_system import FaceDetectionSystem, AudioAnalysisSystem

class TestProctoringSystem(unittest.TestCase):
    
    def setUp(self):
        self.face_detector = FaceDetectionSystem()
        self.audio_analyzer = AudioAnalysisSystem()
    
    def test_face_detection(self):
        # Create a test image
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        face_count, faces = self.face_detector.detect_faces(test_image)
        self.assertIsInstance(face_count, int)
        self.assertIsInstance(faces, list)
    
    def test_eye_gaze_analysis(self):
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        gaze_direction, attention_score = self.face_detector.analyze_eye_gaze(test_image)
        self.assertIn(gaze_direction, ['center', 'left', 'right', 'up', 'down', 'no_face'])
        self.assertIsInstance(attention_score, float)
    
    def test_database_connection(self):
        from proctoring_system import DatabaseManager
        db = DatabaseManager(":memory:")  # In-memory database for testing
        session_id = db.create_session("Test Candidate")
        self.assertIsInstance(session_id, int)
        self.assertGreater(session_id, 0)

if __name__ == '__main__':
    unittest.main()