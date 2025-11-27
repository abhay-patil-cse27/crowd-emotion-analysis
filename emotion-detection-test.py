import cv2
import numpy as np
from mtcnn import MTCNN
import tensorflow as tf
import time
from datetime import datetime

class EmotionDetector:
    def __init__(self, model_path='model/model (1).tflite1'):
        self.interpreter = tf.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        
        self.detector = MTCNN()
        
        self.emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
        self.rectangle_color = (255, 0, 0)
        self.text_color = (0, 255, 0)
        
        self.fps = 0
        self.frame_count = 0
        self.start_time = time.time()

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
        self.frame_count += 1
        elapsed_time = time.time() - self.start_time
        if elapsed_time > 1:
            self.fps = self.frame_count / elapsed_time
            self.frame_count = 0
            self.start_time = time.time()
        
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
                
                cv2.rectangle(frame, (x, y), (x+width, y+height), self.rectangle_color, 2)
                cv2.putText(frame, f'{emotion}', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.text_color, 2)
        
        total_detected = sum(emotion_counts.values())
        emotion_percentages = {emotion: (count / total_detected) * 100 if total_detected > 0 else 0 for emotion, count in emotion_counts.items()}
        
        stats_text = f'People: {num_people} '
        for emotion, percentage in emotion_percentages.items():
            stats_text += f'{emotion}: {percentage:.1f}% '
        
        cv2.putText(frame, stats_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.text_color, 2)
        return frame

    def run_camera(self):
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        if not cap.isOpened():
            raise Exception("Could not open camera")
        
        print("Starting emotion detection... Press 'q' to quit")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Couldn't capture frame")
                break
            
            processed_frame = self.process_frame(frame)
            cv2.imshow('Crowd Emotion Detection', processed_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    detector = EmotionDetector()
    detector.run_camera()
