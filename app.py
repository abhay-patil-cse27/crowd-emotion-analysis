from flask import Flask, render_template, Response, jsonify, request
from flask_cors import CORS
import cv2
import numpy as np
from mtcnn import MTCNN
import tensorflow as tf
import time
from datetime import datetime
from tensorflow.keras.models import load_model
import os
from werkzeug.utils import secure_filename
import base64
from io import BytesIO
from PIL import Image

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Configure upload folder
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Create uploads directory if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

class EmotionDetector:
    def __init__(self, model_path='model/model (1).tflite1'):
        try:
            self.interpreter = tf.lite.Interpreter(model_path=model_path)
            self.interpreter.allocate_tensors()
            
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
            
            self.detector = MTCNN()
            
            self.emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
            self.rectangle_color = (255, 0, 0)
            self.text_color = (0, 255, 0)
            print("EmotionDetector initialized successfully")
        except Exception as e:
            print(f"Error initializing EmotionDetector: {str(e)}")
            raise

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

    def process_frame(self, frame):
        try:
            faces = self.detector.detect_faces(frame)
            num_people = len(faces)
            
            emotion_counts = {label: 0 for label in self.emotion_labels}
            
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
                    # Draw rectangle and emotion label on the frame
                    cv2.rectangle(frame, (x, y), (x+width, y+height), self.rectangle_color, 2)
                    cv2.putText(frame, f'{emotion}', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.text_color, 2)
            
            total_detected = sum(emotion_counts.values())
            emotion_percentages = {emotion: (count / total_detected) * 100 if total_detected > 0 else 0 
                                for emotion, count in emotion_counts.items()}
            
            return frame, {
                'total_people': num_people,
                'emotion_percentages': emotion_percentages
            }
        except Exception as e:
            print(f"Error processing frame: {str(e)}")
            return frame, {
                'total_people': 0,
                'emotion_percentages': {label: 0 for label in self.emotion_labels}
            }

    def analyze_image(self, image):
        try:
            # Convert to grayscale for face detection
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = self.detector.detect_faces(image)
            
            if len(faces) == 0:
                return None, "No faces detected in the image!"

            # Process each face
            for face in faces:
                x, y, width, height = face['box']
                confidence = face['confidence']
                
                if confidence < 0.9:
                    continue
                
                face_img = image[y:y+height, x:x+width]
                if face_img.size == 0:
                    continue
                
                emotion = self.predict_emotion(face_img)
                if emotion:
                    # Draw rectangle around face
                    cv2.rectangle(image, (x, y), (x+width, y+height), self.rectangle_color, 2)
                    
                    # Add emotion label
                    label = f"{emotion} ({confidence:.2%})"
                    cv2.putText(image, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, self.rectangle_color, 2)

            # Convert the analyzed image to base64
            _, buffer = cv2.imencode('.jpg', image)
            img_str = base64.b64encode(buffer).decode('utf-8')
            return img_str, None

        except Exception as e:
            print(f"Error analyzing image: {str(e)}")
            return None, str(e)

detector = EmotionDetector()
camera = None

def get_camera():
    global camera
    if camera is None:
        try:
            camera = cv2.VideoCapture(0)
            if not camera.isOpened():
                raise Exception("Could not open camera")
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            print("Camera initialized successfully")
        except Exception as e:
            print(f"Error initializing camera: {str(e)}")
            raise
    return camera

def generate_frames():
    while True:
        try:
            camera = get_camera()
            success, frame = camera.read()
            if not success:
                print("Failed to read frame from camera")
                break
            else:
                processed_frame, _ = detector.process_frame(frame)
                ret, buffer = cv2.imencode('.jpg', processed_frame)
                if not ret:
                    print("Failed to encode frame")
                    continue
                frame = buffer.tobytes()
                yield (b'--frame\r\n'
                    b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        except Exception as e:
            print(f"Error in generate_frames: {str(e)}")
            break

@app.route('/video_feed')
def video_feed():
    try:
        return Response(generate_frames(),
                        mimetype='multipart/x-mixed-replace; boundary=frame')
    except Exception as e:
        print(f"Error in video_feed route: {str(e)}")
        return jsonify({'error': 'Failed to start video feed'}), 500

@app.route('/emotion_data')
def get_emotion_data():
    try:
        camera = get_camera()
        success, frame = camera.read()
        if not success:
            return jsonify({'error': 'Failed to capture frame'}), 500
        
        _, data = detector.process_frame(frame)
        return jsonify(data)
    except Exception as e:
        print(f"Error in emotion_data route: {str(e)}")
        return jsonify({'error': 'Failed to get emotion data'}), 500

@app.route('/analyze_image', methods=['POST'])
def analyze_image():
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if file and allowed_file(file.filename):
        try:
            # Read the image file
            file_bytes = np.frombuffer(file.read(), np.uint8)
            image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            
            if image is None:
                return jsonify({'error': 'Failed to read image'}), 400
            
            # Analyze the image
            analyzed_image, error = detector.analyze_image(image)
            
            if error:
                return jsonify({'error': error}), 400
            
            return jsonify({
                'analyzed_image_url': f'data:image/jpeg;base64,{analyzed_image}'
            })
            
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    
    return jsonify({'error': 'Invalid file type'}), 400

if __name__ == '__main__':
    try:
        app.run(debug=True, host='0.0.0.0', port=5000)
    except Exception as e:
        print(f"Error starting server: {str(e)}") 