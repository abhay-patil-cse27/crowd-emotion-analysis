# Crowd Emotion Analysis

A real-time emotion analysis system that can detect and analyze emotions in both live video feeds and static images. The system uses deep learning models to identify seven different emotions: angry, disgust, fear, happy, sad, surprise, and neutral.

## Features

- Real-time emotion detection from webcam feed
- Static image emotion analysis
- Support for multiple faces in a single frame
- Beautiful and responsive UI with Tailwind CSS
- Real-time emotion statistics and visualization
- Error handling and loading states

## Tech Stack

### Frontend
- React.js
- Tailwind CSS
- React Icons

### Backend
- Python
- Flask
- OpenCV
- TensorFlow/Keras
- NumPy

## Installation

1. Clone the repository:
```bash
git clone https://github.com/VIP-SHRIRANG/Emotion-Analysis.git
cd Emotion-Analysis
```

2. Install frontend dependencies:
```bash
cd frontend
npm install
```

3. Install backend dependencies:
```bash
cd backend
pip install -r requirements.txt
```

4. Download the emotion detection model:
- Place the `emotion_model.h5` file in the `backend` directory
- (You can use any pre-trained emotion detection model compatible with the system)

## Usage

1. Start the backend server:
```bash
cd backend
python app.py
```

2. Start the frontend development server:
```bash
cd frontend
npm start
```

3. Open your browser and navigate to `http://localhost:3000`

## Project Structure

```
Emotion-Analysis/
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── FaceRecognition.jsx
│   │   │   └── ImageAnalysis.jsx
│   │   └── ...
│   └── package.json
├── backend/
│   ├── app.py
│   ├── requirements.txt
│   └── emotion_model.h5
└── README.md
```

## API Endpoints

- `GET /video_feed`: Stream of processed video feed with emotion detection
- `GET /emotion_data`: JSON response with current emotion statistics
- `POST /analyze_image`: Analyze emotions in a static image

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Author

- Abhay A. Patil 