
# 🐶 PawVision AI – Dog Breed Detection using YOLO11

## 📌 Overview

PawVision AI is a deep learning project that detects and identifies different dog breeds from images and videos using YOLO11, a CNN-based object detection model.

The project focuses on detecting dogs, identifying their breeds, and displaying prediction results with bounding boxes, breed labels, and confidence scores through an interactive web application developed using Streamlit.

🔗 **Live Application:** [PawVision AI](https://dogbreedsdetection.streamlit.app/)

💻 **GitHub Repository:** [Dog Breeds Detection using YOLO11](https://github.com/Maneesha7777/Dog_Breeds_Detection_using-CNN-YOLO11-)

---

## 🎯 Project Objectives

- Detect and identify different dog breeds using deep learning.
- Develop an object detection model using YOLO11.
- Perform image-based and video-based dog breed detection.
- Visualize detected objects using bounding boxes and confidence scores.
- Build an interactive application for dog breed recognition.
- Integrate the trained model into a Streamlit web application.

---

## 🚀 Application Features

### 🏠 Home Page

Provides an introduction to PawVision AI and its dog breed detection capabilities.

### 🖼️ Image Recognition

Allows users to upload images and detect dog breeds using the trained YOLO11 model.

Displays detected breed names, bounding boxes, and confidence scores.

### 🎥 Video Recognition

Enables users to upload videos and perform dog breed detection across video frames.

Displays detection results with bounding boxes and breed labels, along with a summary of detected breeds.

### ℹ️ About Project

Contains information about the project, its objectives, deep learning approach, YOLO11 model, and technologies used.

---

## 📸 Application Screenshots

### About Project

![About Project Page 1](Screenshots/About_project_1.png)

![About Project Page 2](Screenshots/About_project_2.png)

### Image Recognition

![Image Recognition Page 1](Screenshots/Image_recognition_1.png)

![Image Recognition Page 2](Screenshots/Image_recognition_2.png)

![Image Recognition Page 3](Screenshots/Image_recognition_3.png)

### Video Recognition

![Video Recognition Page 1](Screenshots/Video_recognition_1.png)

![Video Recognition Page 2](Screenshots/Video_recognition_2.png)

![Video Recognition Page 3](Screenshots/Video_recogniton_3.png)

![Video Recognition Page 4](Screenshots/Video_recogniton_4.png)

![Video Recognition Page 5](Screenshots/Video_recognition_5.png)

---

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Deep Learning:** YOLO11, Ultralytics
- **Computer Vision:** OpenCV
- **Image Processing:** Pillow
- **Data Analysis:** Pandas
- **Web Application:** Streamlit
- **Video Processing:** FFmpeg, imageio-ffmpeg

---

## 📂 Project Structure

```text
Dog_Breeds_Detection_using-CNN-YOLO11-/
│
├── Data/
│   ├── dog_breeds_dataset_part1.zip
│   ├── dog_breeds_dataset_part2.zip
│   └── dog_breeds_dataset_part3.zip
│
├── Screenshots/
│   ├── About_project_1.png
│   ├── About_project_2.png
│   ├── Image_recognition_1.png
│   ├── Image_recognition_2.png
│   ├── Image_recognition_3.png
│   ├── Video_recognition_1.png
│   ├── Video_recognition_2.png
│   ├── Video_recognition_5.png
│   ├── Video_recogniton_3.png
│   └── Video_recogniton_4.png
│
├── Dog_prediction_YOLO11.ipynb
├── README.md
├── app.py
├── best.pt
└── requirements.txt
```

---

## 📊 Model Development

This project uses YOLO11, a CNN-based deep learning architecture, for dog breed object detection.

The model development process involves:

1. Dataset loading and understanding
2. Dataset preparation
3. Data organization and preprocessing
4. YOLO11 model configuration
5. Model training
6. Model evaluation
7. Best model checkpoint selection
8. Model saving
9. Model integration with Streamlit
10. Image and video prediction

The model training and development process is documented in the `Dog_prediction_YOLO11.ipynb` notebook.

---

## 🧹 Data Preparation

The project uses a dog breed image dataset provided in three ZIP files.

### Dataset Files

- `dog_breeds_dataset_part1.zip`
- `dog_breeds_dataset_part2.zip`
- `dog_breeds_dataset_part3.zip`

These files contain the dataset used for the dog breed detection project.

### Dataset Preparation

The dataset is prepared for YOLO11 object detection training.

The preparation process includes organizing the images and their corresponding annotations into the format required by YOLO11.

The notebook `Dog_prediction_YOLO11.ipynb` contains the dataset preparation and model development workflow.

---

## 🧠 YOLO11 Model Architecture

YOLO11 is a deep learning-based object detection architecture that uses convolutional neural networks (CNNs) to extract visual features and detect objects in images.

Unlike traditional image classification models, object detection models identify objects and locate them within an image using bounding boxes.

### Model Overview

- **Model:** YOLO11
- **Architecture:** Convolutional Neural Network (CNN)-based object detection
- **Task:** Dog Breed Object Detection
- **Framework:** Ultralytics
- **Model Weights:** `best.pt`
- **Prediction Output:** Bounding boxes, class labels, and confidence scores

### Model Components

- **Backbone:** Extracts visual features from input images.
- **Neck:** Combines features at different scales.
- **Detection Head:** Predicts object locations, class labels, and confidence scores.

### Model Weights

The trained model weights are saved in the file `best.pt`.

This file contains the best-performing checkpoint selected during the training process and is loaded by the Streamlit application for image and video predictions.

---

## 📈 Model Evaluation

The YOLO11 model is used to detect dog breeds in images and videos.

Object detection models can be evaluated using metrics such as:

- **Precision:** Measures how many of the predicted detections are correct.
- **Recall:** Measures how many of the actual objects are successfully detected.
- **mAP@50:** Evaluates detection performance at an Intersection over Union (IoU) threshold of 0.50.
- **mAP@50-95:** Evaluates detection performance across multiple IoU thresholds.

The actual evaluation results can be added here based on the training and validation results generated during model development.

---

## 📦 Saved Model Files

| File | Description |
|---|---|
| `best.pt` | Trained YOLO11 model weights used for dog breed detection |
| `Dog_prediction_YOLO11.ipynb` | Notebook containing dataset preparation and model development |

---

## ▶️ Run the Project Locally

### 1. Clone the Repository

```bash
git clone https://github.com/Maneesha7777/Dog_Breeds_Detection_using-CNN-YOLO11-.git
```

### 2. Navigate to the Project Folder

```bash
cd Dog_Breeds_Detection_using-CNN-YOLO11-
```

### 3. Create a Virtual Environment

```bash
python -m venv dog_env
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
dog_env\Scripts\activate
```

**Linux / macOS:**

```bash
source dog_env/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit Application

```bash
streamlit run app.py
```

---

## 🌐 Deployment

The application is deployed using **Streamlit Community Cloud**.

🔗 **Live Application:** https://dogbreedsdetection.streamlit.app/

The deployment includes the Streamlit interface, trained YOLO11 model weights, and the dependencies required for image and video-based dog breed detection.

---

## 🔮 Future Improvements

- Expand the dataset with additional dog breeds.
- Improve detection performance through further model optimization.
- Explore different YOLO model configurations.
- Improve detection accuracy in complex backgrounds and low-light conditions.
- Add real-time dog breed detection using a webcam.
- Enhance the application interface and visualization features.

---

## ⚠️ Disclaimer

This project is developed for educational and deep learning demonstration purposes.

The dog breed predictions are generated by a trained object detection model and may not always be accurate.

---

## 👩‍💻 Author

**Maneesha**

Artificial Intelligence and Machine Learning Enthusiast

Always learning, exploring, and building projects in AI, Machine Learning, and Computer Vision.
