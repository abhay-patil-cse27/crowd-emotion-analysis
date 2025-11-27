import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import argparse
import os

class EmotionDetector:
    def __init__(self):
        try:
            # Load the pre-trained model
            self.model = load_model('emotion_model.h5')
            # Load the face cascade classifier
            self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            # Define emotion labels
            self.emotions = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
            print("Model and classifier loaded successfully!")
        except Exception as e:
            print(f"Error initializing EmotionDetector: {str(e)}")
            raise

    def preprocess_face(self, face):
        try:
            # Resize face to 48x48
            face = cv2.resize(face, (48, 48))
            # Convert to grayscale
            face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
            # Convert to float32 and normalize
            face = face.astype('float32') / 255.0
            # Reshape for model input
            face = np.expand_dims(face, axis=[0, -1])
            return face
        except Exception as e:
            print(f"Error preprocessing face: {str(e)}")
            return None

    def predict_emotion(self, face):
        try:
            # Get model prediction
            prediction = self.model.predict(face, verbose=0)
            # Get emotion label
            emotion = self.emotions[np.argmax(prediction)]
            # Get confidence
            confidence = float(np.max(prediction))
            return emotion, confidence
        except Exception as e:
            print(f"Error predicting emotion: {str(e)}")
            return None, 0.0

    def analyze_image(self, image_path):
        try:
            # Read the image
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not read image at {image_path}")

            # Convert to grayscale for face detection
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
            
            if len(faces) == 0:
                print("No faces detected in the image!")
                return

            # Process each face
            for (x, y, w, h) in faces:
                # Extract face ROI
                face = image[y:y+h, x:x+w]
                
                # Preprocess face
                processed_face = self.preprocess_face(face)
                if processed_face is None:
                    continue
                
                # Predict emotion
                emotion, confidence = self.predict_emotion(processed_face)
                if emotion is None:
                    continue
                
                # Draw rectangle around face
                cv2.rectangle(image, (x, y), (x+w, y+h), (255, 0, 0), 2)
                
                # Add emotion label
                label = f"{emotion} ({confidence:.2%})"
                cv2.putText(image, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
                
                print(f"Detected emotion: {emotion} with confidence: {confidence:.2%}")

            # Save the annotated image
            output_path = os.path.splitext(image_path)[0] + '_analyzed.jpg'
            cv2.imwrite(output_path, image)
            print(f"\nAnalyzed image saved as: {output_path}")

        except Exception as e:
            print(f"Error analyzing image: {str(e)}")

def main():
    # Set up argument parser
    parser = argparse.ArgumentParser(description='Analyze emotions in an image')
    parser.add_argument('image_path', help='Path to the image file')
    args = parser.parse_args()

    # Check if file exists
    if not os.path.exists(args.image_path):
        print(f"Error: File {args.image_path} does not exist!")
        return

    # Initialize detector and analyze image
    try:
        detector = EmotionDetector()
        detector.analyze_image(args.image_path)
    except Exception as e:
        print(f"Error: {str(e)}")

if __name__ == "__main__":
    main() 