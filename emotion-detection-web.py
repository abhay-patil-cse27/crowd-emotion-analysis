from flask import Flask, render_template, Response
import cv2
import numpy as np
from mtcnn import MTCNN
import tensorflow as tf
import time
from datetime import datetime

app = Flask(__name__)

class EmotionDetector:
    def __init__(self, model_path='model/model (1).tflite1'):
        # Initialize TensorFlow Lite model
        self.interpreter = tf.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        
        # Get model details
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        
        # Initialize MTCNN
        self.detector = MTCNN()
        
        # Emotion labels and colors
        self.emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
        self.rectangle_color = (255, 0, 0)  # Blue
        self.text_color = (0, 255, 0)       # Green
        self.stats_color = (255, 255, 255)  # White
        
        # Performance tracking
        self.fps = 0
        self.frame_count = 0
        self.start_time = time.time()
        
        # Alert settings
        self.alert_cooldown = 30  # seconds between alerts
        self.last_alert_time = 0
        self.alert_condition_start_time = None

    def preprocess_face(self, face):
        try:
            face = cv2.resize(face, (48, 48))
            face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
            face = face / 255.0
            face = np.expand_dims(face, axis=0)
            face = np.expand_dims(face, axis=-1)
            return face.astype(np.float32)
        except Exception as e:
            print(f"Error preprocessing face: {str(e)}")
            return None

    def predict_emotion(self, face):
        try:
            processed_face = self.preprocess_face(face)
            if processed_face is None:
                return None
                
            self.interpreter.set_tensor(self.input_details[0]['index'], processed_face)
            self.interpreter.invoke()
            emotion_prediction = self.interpreter.get_tensor(self.output_details[0]['index'])
            return self.emotion_labels[np.argmax(emotion_prediction)]
        except Exception as e:
            print(f"Error predicting emotion: {str(e)}")
            return None

    def update_fps(self):
        self.frame_count += 1
        elapsed_time = time.time() - self.start_time
        if elapsed_time > 1:
            self.fps = self.frame_count / elapsed_time
            self.frame_count = 0
            self.start_time = time.time()

    def process_frame(self, frame):
        try:
            self.update_fps()
            faces = self.detector.detect_faces(frame)
            current_time = time.time()
            
            # Initialize emotion tracking
            emotion_counts = {emotion: 0 for emotion in self.emotion_labels}
            total_people = len(faces)
            
            for face in faces:
                x, y, width, height = face['box']
                confidence = face['confidence']
                
                if confidence < 0.9:
                    continue
                    
                face_img = frame[y:y+height, x:x+width]
                if face_img.size == 0:
                    continue
                    
                emotion = self.predict_emotion(face_img)
                if emotion:
                    emotion_counts[emotion] += 1
                    # Draw face rectangle and emotion label
                    cv2.rectangle(frame, (x, y), (x+width, y+height), self.rectangle_color, 2)
                    cv2.putText(frame, f'{emotion}', (x, y-10), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.text_color, 2)

            # Draw statistics overlay
            stats_y = 70
            cv2.putText(frame, f"Total People: {total_people}", (10, stats_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.stats_color, 2)
            
            if total_people > 0:
                percentages = {emotion: (count/total_people)*100 for emotion, count in emotion_counts.items()}
                highest_emotion = max(emotion_counts, key=emotion_counts.get)
                
                # Display percentages
                stats_y += 40
                for emotion, pct in percentages.items():
                    cv2.putText(frame, f"{emotion}: {pct:.1f}%", (10, stats_y), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.stats_color, 1)
                    stats_y += 30
                
                # Display dominant emotion
                cv2.putText(frame, f"Dominant Emotion: {highest_emotion}", (10, stats_y+40), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            
            # Display FPS
            cv2.putText(frame, f"FPS: {self.fps:.1f}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.stats_color, 2)
            
            return frame
            
        except Exception as e:
            print(f"Error processing frame: {str(e)}")
            return frame

def gen_frames():
    detector = EmotionDetector()
    cap = cv2.VideoCapture(0)
    
    while True:
        success, frame = cap.read()
        if not success:
            break
        
        processed_frame = detector.process_frame(frame)
        ret, buffer = cv2.imencode('.jpg', processed_frame)
        frame = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True)