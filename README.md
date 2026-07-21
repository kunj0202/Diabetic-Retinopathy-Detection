# Diabetic Retinopathy Detection Using Deep Learning

## Overview

This project implements a **Diabetic Retinopathy (DR) Detection** system using **TensorFlow** and **InceptionV3** with transfer learning. The model classifies retinal fundus images into two categories:

- **No Diabetic Retinopathy**
- **Diabetic Retinopathy Present**

The project includes data preprocessing, image augmentation, model training, evaluation, and prediction on unseen retinal images.

---

## Features

- Transfer learning using **InceptionV3**
- Binary classification of retinal fundus images
- Image preprocessing and normalization
- Data augmentation to improve model generalization
- Fine-tuning of pretrained layers
- Early stopping and adaptive learning rate scheduling
- Prediction on custom retinal images
- Model evaluation using classification metrics

---

## Dataset

The model was trained using the **APTOS 2019 Blindness Detection** dataset.

Each image is resized to **224 × 224** pixels before training.

### Dataset Structure

```
dataset/
│
├── train_images/
│   ├── image1.png
│   ├── image2.png
│   └── ...
│
└── train_binary.csv
```

The CSV file contains:

| Column | Description |
|----------|-------------|
| id_code | Image filename |
| binary_diagnosis | 0 = No DR, 1 = DR Present |

---

## Technologies Used

- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Pandas
- Scikit-learn

---

## Model Architecture

The model uses **InceptionV3** pretrained on ImageNet as the feature extractor.

Architecture:

```
Input Image (224×224×3)
        │
        ▼
Pretrained InceptionV3
        │
Global Average Pooling
        │
Dropout (0.5)
        │
Dense (512, ReLU)
        │
Dropout (0.3)
        │
Dense (1, Sigmoid)
        │
Prediction
```

### Training Configuration

- Image Size: **224 × 224**
- Batch Size: **32**
- Epochs: **20**
- Optimizer: **Adam**
- Learning Rate: **1e-5**
- Loss Function: **Binary Crossentropy**
- Metric: **Accuracy**

---

## Data Augmentation

The following augmentations are applied during training:

- Rotation
- Zoom
- Horizontal Flip
- Width Shift
- Height Shift
- Shear Transformation

These techniques improve model robustness and reduce overfitting.

---

## Project Structure

```
Diabetic-Retinopathy-Detection/
│
├── train.py
├── dr_inceptionv3_model_2.h5
├── README.md
├── requirements.txt
│
├── dataset/
│   ├── train_images/
│   └── train_binary.csv
│
└── sample_images/
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/Diabetic-Retinopathy-Detection.git
```

Move into the project directory:

```bash
cd Diabetic-Retinopathy-Detection
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

---

## Training

Update the dataset paths inside the script and run:

```bash
python train.py
```

The trained model will be saved as:

```
dr_inceptionv3_model_2.h5
```

---

## Prediction

Update the image path inside the script:

```python
test_img_path = "path/to/image.png"
```

Run:

```bash
python train.py
```

Example output:

```
Prediction for the image:
NO DR (0.08)
```

or

```
Prediction for the image:
DR PRESENT (0.91)
```

---

## Evaluation

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score

A classification report is generated after training using Scikit-learn.

---

## Future Improvements

- Multi-class diabetic retinopathy classification
- Integration with Grad-CAM for visual explanations
- Deployment as a web application using Flask or Streamlit
- Support for additional retinal imaging datasets
- Hyperparameter optimization

---

## Acknowledgements

- APTOS 2019 Blindness Detection Dataset
- TensorFlow & Keras
- OpenCV
- Scikit-learn

---

## License

This project is intended for educational and research purposes.
