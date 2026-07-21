# NM – Facial Emotion Recognition

A convolutional neural network for recognizing human emotions from facial images, developed as part of the **Neural Networks (NM)** course at the **School of Electrical Engineering, University of Belgrade (ETF)**.

## Overview

This project implements an image classification model that detects a person’s facial expression and classifies it into one of seven emotion categories.

The neural network was built and trained using **TensorFlow** and **Keras**. The project includes dataset preprocessing, image augmentation, model training, validation, evaluation and prediction using a previously saved model.

## Supported Emotions

The model recognizes the following emotion classes:

* Angry
* Disgust
* Fear
* Happy
* Neutral
* Sad
* Surprise

## Features

* Facial emotion classification from images
* Seven supported emotion classes
* Custom convolutional neural network architecture
* Training and validation dataset splitting
* Image resizing and normalization
* Data augmentation
* Class-distribution visualization
* Training and validation accuracy tracking
* Training and validation loss tracking
* Confusion matrix generation
* Prediction of the most likely emotions
* Display of the five most probable emotion classes
* Saving and loading a trained TensorFlow model

## Technologies

* Python
* TensorFlow
* Keras
* NumPy
* OpenCV
* Matplotlib
* Scikit-learn
* ImageIO
* imgaug

## Dataset

The dataset is organized into separate directories for training and testing.

Each directory contains one folder for every emotion class:

```text
train/
├── angry/
├── disgust/
├── fear/
├── happy/
├── neutral/
├── sad/
└── surprise/

test/
├── angry/
├── disgust/
├── fear/
├── happy/
├── neutral/
├── sad/
└── surprise/
```

The class of each image is determined automatically from the name of the directory in which the image is stored.

The images are resized to:

```text
64 × 64 pixels
```

The training data is divided into:

* 80% training data
* 20% validation data

## Data Augmentation

Data augmentation is used to improve the model’s ability to generalize and reduce overfitting.

The applied transformations include:

* Horizontal flipping
* Random rotation
* Random zooming

Additional augmentation was used for the `disgust` class because it originally contained considerably fewer images than the other classes.

## Model Architecture

The model is implemented as a sequential convolutional neural network.

Its main layers include:

```text
Data Augmentation
        │
        ▼
Rescaling
        │
        ▼
Conv2D – 16 filters
        │
        ▼
Max Pooling
        │
        ▼
Conv2D – 32 filters
        │
        ▼
Max Pooling
        │
        ▼
Conv2D – 64 filters
        │
        ▼
Max Pooling
        │
        ▼
Dropout
        │
        ▼
Flatten
        │
        ▼
Dense – 512 neurons
        │
        ▼
Dense – 256 neurons
        │
        ▼
Dense – 128 neurons
        │
        ▼
Softmax Output Layer
```

The final layer contains one output neuron for each emotion class.

## Training Configuration

The model uses the following training configuration:

* Image size: `64 × 64`
* Batch size: `32`
* Optimizer: Adam
* Learning rate: `0.001`
* Loss function: Sparse Categorical Cross-Entropy
* Metric: Accuracy
* Number of epochs: `30`

## Project Structure

```text
NM---Prepoznavanje-emocija-sa-slike/
└── Nerualne mreze - prepoznavanje emocija/
    ├── train/
    │   ├── angry/
    │   ├── disgust/
    │   ├── fear/
    │   ├── happy/
    │   ├── neutral/
    │   ├── sad/
    │   └── surprise/
    │
    ├── test/
    │   ├── angry/
    │   ├── disgust/
    │   ├── fear/
    │   ├── happy/
    │   ├── neutral/
    │   ├── sad/
    │   └── surprise/
    │
    ├── fajlZaCuvanjeModela/
    │   ├── variables/
    │   ├── fingerprint.pb
    │   ├── keras_metadata.pb
    │   └── saved_model.pb
    │
    ├── main.py
    ├── IZVEŠTAJ.docx
    └── IZVEŠTAJ.pdf
```

## Requirements

A compatible Python environment is required.

Install the required packages using:

```bash
pip install tensorflow keras numpy matplotlib opencv-python scikit-learn imageio imgaug
```

Using a virtual environment is recommended.

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Activate it on Linux or macOS:

```bash
source venv/bin/activate
```

Then install the dependencies.

## Cloning the Repository

```bash
git clone https://github.com/LauraGrego/NM---Prepoznavanje-emocija-sa-slike.git
cd NM---Prepoznavanje-emocija-sa-slike
cd "Nerualne mreze - prepoznavanje emocija"
```

## Running the Project

Before running the project, verify that the dataset path in `main.py` points to the correct directory.

For example:

```python
main_path = "./train/"
```

Run the application with:

```bash
python main.py
```

The script can:

* Load the training images
* Split them into training and validation datasets
* Display the number of images in each class
* Display sample images
* Train the neural network
* Save the trained model
* Plot accuracy and loss during training

## Loading the Saved Model

The repository includes a previously saved TensorFlow model in:

```text
fajlZaCuvanjeModela/
```

It can be loaded using:

```python
import keras

model = keras.models.load_model("./fajlZaCuvanjeModela/")
```

## Making Predictions

An image should first be resized to `64 × 64` pixels and converted into a NumPy array.

Example:

```python
import numpy as np
from keras.utils import load_img, img_to_array

image = load_img("image.jpg", target_size=(64, 64))
image = img_to_array(image)
image = np.expand_dims(image, axis=0)

prediction = model.predict(image)
predicted_class = classes[np.argmax(prediction)]

print("Predicted emotion:", predicted_class)
```

The project also includes logic for displaying the five most probable emotion predictions with their corresponding percentages.

## Model Evaluation

The model can be evaluated using:

* Classification accuracy
* Training and validation loss
* Training and validation accuracy
* Confusion matrix
* Per-image probability predictions

A normalized confusion matrix can be generated using Scikit-learn to examine how successfully the model distinguishes between the seven emotion classes.

## Educational Purpose

This project was created for educational purposes to demonstrate the application of neural networks to image classification.

It provides practical experience with:

* Convolutional neural networks
* Multiclass image classification
* Dataset organization
* Image preprocessing
* Data augmentation
* Model training and validation
* Hyperparameter configuration
* Model evaluation
* Saving and loading trained models
* Facial expression recognition

## Documentation

A detailed project report is included in both PDF and Microsoft Word formats:

```text
IZVEŠTAJ.pdf
IZVEŠTAJ.docx
```
ring
University of Belgrade
