# Project 18: CIFAR-10 Image Classification

Train a Convolutional Neural Network (CNN) with a VGG-like block structure on the CIFAR-10 dataset to classify images into 10 categories.

## Model Architecture
The CNN model features:
1. **Block 1**: 
   - `Conv2D` (32 filters, 3x3 kernel, ReLU activation, same padding)
   - `BatchNormalization`
   - `Conv2D` (32 filters, 3x3 kernel, ReLU activation, same padding)
   - `BatchNormalization`
   - `MaxPooling2D` (2x2 pool size)
   - `Dropout` (rate: 0.25)
2. **Block 2**:
   - `Conv2D` (64 filters, 3x3 kernel, ReLU activation, same padding)
   - `BatchNormalization`
   - `Conv2D` (64 filters, 3x3 kernel, ReLU activation, same padding)
   - `BatchNormalization`
   - `MaxPooling2D` (2x2 pool size)
   - `Dropout` (rate: 0.25)
3. **Classifier**:
   - `Flatten`
   - `Dense` (128 units, ReLU activation)
   - `BatchNormalization`
   - `Dropout` (rate: 0.5)
   - `Dense` (10 units, Softmax activation)

## How to Run
Run the training and evaluation script:
```powershell
python main.py
```

## Results
The script generates `cifar10_results.png` which contains:
- Training and validation loss curves.
- Training and validation accuracy curves.
- A prediction showcase of 12 test samples with green overlay for correct predictions and red overlay for incorrect predictions.

![CIFAR-10 Results](cifar10_results.png)

## Repository Details
- **Name**: `tensorflow-100-days-18-cifar10-classification`
- **Description**: CIFAR-10 image classification using a VGG-like Convolutional Neural Network (CNN) with Batch Normalization, MaxPooling, and Dropout in TensorFlow 2.
- **Topics**: `tensorflow`, `deep-learning`, `cnn`, `cifar10`, `image-classification`, `batch-normalization`, `dropout`
