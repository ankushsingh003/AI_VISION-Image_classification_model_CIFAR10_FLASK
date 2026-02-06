# CIFAR-10 Image Classification

This project implements a Convolutional Neural Network (CNN) to classify images from the CIFAR-10 dataset using TensorFlow and Keras.

## Project Overview

The CIFAR-10 dataset consists of 60,000 32x32 color images in 10 classes, with 6,000 images per class. There are 50,000 training images and 10,000 test images.
This notebook defines a Sequential model with Con2D layers, BatchNormalization, MaxPooling, and Dropout regularization. It uses an `ImageDataGenerator` for data augmentation to improve model generalization.

## Prerequisites

To run this project, you need the following libraries installed:

*   TensorFlow
*   Keras
*   NumPy
*   OpenCV (`cv2`)
*   Matplotlib
*   Pandas (if used for data handling)

You can install the necessary packages using pip:

```bash
pip install tensorflow keras numpy opencv-python matplotlib pandas
```

## Setup and Usage

1.  **Clone the repository** (or download the files).
2.  **Ensure dataset access**: The notebook attempts to load the CIFAR-10 dataset.
3.  **Run the Notebook**: Open `code.ipynb` in Jupyter Notebook or Google Colab and execute the cells sequentially.

## Key Features

*   **Deep Learning Model**: A robust CNN architecture.
*   **Data Augmentation**: `ImageDataGenerator` is used to create augmented images (rotation, shift, zoom, flip) on the fly during training.
*   **Callbacks**: Utilizes `ReduceLROnPlateau` and `EarlyStopping` for optimal training performance.
*   **Issue Resolution**: A fix has been applied to ensure compatibility with the `sparse_categorical_crossentropy` loss function by preventing incorrect one-hot encoding of target labels.

## Files

*   `code.ipynb`: The main Jupyter Notebook containing the code for data loading, preprocessing, model definition, training, and evaluation.

## License

This project is open-source.
