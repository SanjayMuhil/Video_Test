from flask import Flask, render_template, jsonify, request
import sqlite3
import json

app = Flask(__name__)

@app.route('/')
def dashboard():
    return render_template('dashboard.html')

@app.route('/api/live-sessions')
def live_sessions():
    # Return active sessions
    conn = sqlite3.connect('proctoring.db')
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM sessions WHERE status = 'active'")
    sessions = cursor.fetchall()
    conn.close()
    return jsonify(sessions)

@app.route('/api/session/<int:session_id>/alerts')
def session_alerts(session_id):
    conn = sqlite3.connect('proctoring.db')
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM alerts WHERE session_id = ?", (session_id,))
    alerts = cursor.fetchall()
    conn.close()
    return jsonify(alerts)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8080)