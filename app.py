from flask import Flask, request, jsonify
import sqlite3  # <-- missing import added
from proctoring_system import DatabaseManager, FaceDetectionSystem

app = Flask(__name__)
db_manager = DatabaseManager()
face_detector = FaceDetectionSystem()

@app.route('/api/sessions', methods=['POST'])
def create_session():
    data = request.json
    session_id = db_manager.create_session(data['candidate_name'])
    return jsonify({'session_id': session_id, 'status': 'created'})

@app.route('/api/sessions/<int:session_id>/alerts', methods=['GET'])
def get_session_alerts(session_id):
    conn = sqlite3.connect(db_manager.db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM alerts WHERE session_id = ?", (session_id,))
    alerts = cursor.fetchall()
    conn.close()
    return jsonify({'alerts': alerts})

@app.route('/api/analyze-frame', methods=['POST'])
def analyze_frame():
    # Receive base64 encoded frame
    frame_data = request.json['frame']
    # TODO: Decode frame_data and analyze with face_detector
    return jsonify({'face_count': 1, 'gaze': 'center'})  # Dummy response

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
