# Automated Parking Spot Detection System

A computer vision-based capstone project that uses drone footage to automatically detect and monitor parking spot availability in university parking lots. The system employs machine learning classification to distinguish between occupied and empty parking spaces in real-time.

## 🎯 Project Overview

This system processes drone-captured video footage of parking areas to:

- Automatically detect individual parking spots using mask-based segmentation
- Classify each spot as occupied or empty using a trained SVM model
- Provide real-time monitoring through an intuitive GUI interface
- Display availability statistics and visual feedback

## 🛠️ Technical Architecture

### Core Components

**1. Parking Spot Detection (`util.py`)**

- `get_parking_spots_bboxes()`: Extracts parking spot bounding boxes from mask using connected components analysis
- `empty_or_not()`: Classifies individual parking spots using pre-trained SVM model

**2. Main Application (`main.ipynb`)**

- Real-time video processing with GUI interface
- Frame difference analysis for motion detection optimization
- Rotated bounding box support for angled parking spots
- Multi-parking lot support with dropdown selection

**3. Data Preparation (`crop_cars.ipynb`)**

- Automated extraction of parking spot images from video frames
- Training data generation for machine learning model
- Supports manual labeling workflow

### Machine Learning Model

- **Algorithm**: Support Vector Machine (SVM) with RBF kernel
- **Input**: 15x15x3 RGB images flattened to 675-dimensional feature vectors
- **Classes**: Binary classification (0=empty, 1=occupied)
- **Training Data**: Extracted parking spot crops labeled as empty/occupied

## 📁 Project Structure

```
├── main.ipynb              # Main application with GUI
├── crop_cars.ipynb         # Data preparation and extraction
├── util.py                 # Core utility functions
├── model.p                 # Pre-trained SVM classifier
├── parking_lots/           # Parking lot data
│   ├── lot1/
│   │   ├── mask.png        # Parking spot segmentation mask
│   │   └── video.mp4       # Drone footage
│   └── lot2/
│       ├── mask.png
│       └── video.mp4
├── samples/                # Sample video files
└── clf-data/               # Training data (cropped parking spots)
    ├── empty/              # Empty parking spot images
    ├── not_empty/          # Occupied parking spot images
    └── all_/               # All extracted crops
```

## 🚀 Getting Started

### Prerequisites

```bash
pip install opencv-python numpy scikit-learn scikit-image pillow
```

**System Requirements:**

- Python 3.7+
- OpenCV 4.10.0
- NumPy 1.26.4
- scikit-learn 1.1.3
- scikit-image 0.24.0
- Pillow 9.3.0
- tkinter (built-in)

### Installation

1. Clone the repository
2. Install dependencies using pip
3. Ensure you have the pre-trained model file (`model.p`)
4. Add your parking lot videos and corresponding masks to the `parking_lots/` directory

### Running the Application

**GUI Application:**

```bash
jupyter notebook main.ipynb
# Run all cells to start the GUI
```

**Data Preparation:**

```bash
jupyter notebook crop_cars.ipynb
# Use this to extract training data from new videos
```

## 💻 Usage

### Main Application Features

1. **Parking Lot Selection**: Choose between available parking lots using the dropdown menu
2. **Video Controls**: Start, pause, and stop video playback
3. **Real-time Detection**:
   - Green boxes indicate empty spots
   - Red boxes indicate occupied spots
4. **Statistics Display**: Shows available spots count (e.g., "Available spots: 15 / 25")

### Creating New Parking Lot Data

1. **Capture Drone Footage**: Record overhead video of the parking area
2. **Create Segmentation Mask**:
   - Design a binary mask where white pixels represent parking spots
   - Use connected components to define individual spots
3. **Extract Training Data**: Use `crop_cars.ipynb` to generate labeled training images
4. **Retrain Model**: Update the SVM classifier with new data if needed

## 🔬 Technical Details

### Computer Vision Pipeline

1. **Frame Processing**: Extract frames from drone video at specified intervals
2. **Motion Detection**: Calculate frame differences to optimize processing on changed areas
3. **Spot Extraction**: Use rotated bounding boxes to crop individual parking spots
4. **Image Preprocessing**: Resize spots to 15x15 pixels and flatten for classification
5. **Classification**: SVM model predicts occupancy status
6. **Visualization**: Overlay colored bounding boxes on original video

### Performance Optimizations

- **Selective Processing**: Only analyze spots with significant frame differences
- **Batch Processing**: Process multiple spots efficiently
- **Memory Management**: Optimize image handling for real-time performance

### Key Algorithms

**Connected Components Analysis:**

```python
analysis = cv2.connectedComponentsWithStats(mask, 4, cv2.CV_32S)
# Extracts individual parking spot regions from binary mask
```

**Rotated Rectangle Cropping:**

```python
def crop_rotated_rectangle(frame, rect):
    # Handles angled parking spots using perspective transformation
    box = cv2.boxPoints(rect)
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    return cv2.warpPerspective(frame, M, (width, height))
```

## 📊 Results and Performance

- **Accuracy**: Achieved high classification accuracy on university parking lot data
- **Real-time Processing**: Processes video at 30 FPS with optimized difference detection
- **Scalability**: Supports multiple parking lots with different configurations
- **Robustness**: Handles various lighting conditions and camera angles

## 🎓 Academic Context

This project was developed as a capstone project for my Bachelor's degree in Computer Science at the South European University in Tetovo, North Macedonia. This project demonstrates:

- **Computer Vision**: Image processing and object detection
- **Machine Learning**: Classification model training and deployment
- **Software Engineering**: GUI development and system integration
- **Practical Application**: Real-world problem solving for parking management

## 🔮 Future Enhancements

- **Deep Learning**: Implement CNN-based classification for improved accuracy
- **Multi-camera Support**: Integrate footage from multiple drone perspectives
- **Cloud Integration**: Deploy system for remote monitoring capabilities
- **Mobile App**: Develop companion mobile application for end users
- **Analytics Dashboard**: Add historical data analysis and reporting features

## 📝 License

This project is part of an academic capstone and is available for educational purposes.

## 👨‍💻 Author

Developed as a capstone project for Bachelor's degree in Computer Science at SEEU (South East European University).

---

_This system demonstrates the practical application of computer vision and machine learning techniques for solving real-world parking management challenges._
