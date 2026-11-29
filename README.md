# WQF7009-Assignment-2
Assignment 2: Brain MRI Classification and Explainability

## 1. Project Overview

This project implements a brain MRI classification model using a fine-tuned VGG16 convolutional neural network (CNN).

The model classifies brain MRI images into four categories:

    1. Glioma tumour

    2. Meningioma tumour

    3. No tumour

    4. Pituitary tumour

In addition to classification, this project applies two Explainable AI (XAI) methods to understand the image regions influencing the model's predictions:

Layer-wise Relevance Propagation (LRP)

Gradient-weighted Class Activation Mapping (Grad-CAM)

The purpose is to examine how the model makes its predictions and demonstrate how explainability methods can support the interpretation of medical image classification results.

Important: This project is for academic and educational purposes only. It is not a clinically validated diagnostic system and should not be used for medical diagnosis.

## 2. Dataset

The dataset used in this project is the Brain Tumor Classification Dataset by Sartaj Bhuvaji.

Original source:

https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet

After downloading, extract the dataset into the following directory structure:

```
data/
└── brain_mri/
    ├── Training/
    │   ├── glioma_tumor/
    │   ├── meningioma_tumor/
    │   ├── no_tumor/
    │   └── pituitary_tumor/
    │
    └── Testing/
        ├── glioma_tumor/
        ├── meningioma_tumor/
        ├── no_tumor/
        └── pituitary_tumor/
```

## 3. Trained Model
The trained model checkpoint is not included directly in this repository because of its large file size.

Download the checkpoint from:

Google Drive – Trained VGG16 Model:
https://drive.google.com/drive/folders/134e3NP8lHaCCIdgPks9dKdwEiKWFx3qs?usp=sharing

The downloaded file should retain the following filename:

brain_tumor_vgg16.pth

Place the file inside the models/ directory:
```
models/
└── brain_tumor_vgg16.pth
```

The evaluation script loads this saved checkpoint directly. Therefore, it is not necessary to retrain the model before performing evaluation and XAI visualisation.

## 4. How to Run the Project

Step 1: Download the dataset

Download and extract the dataset from the Google Drive link provided in Section 3.

Ensure that the Training and Testing directories are placed under:
```
data/brain_mri/
```
Step 2: Download the trained model

Download brain_tumor_vgg16.pth from the Google Drive link provided in Section 4.

Place it inside:
```
models/
```
Step 3: Evaluate the model and generate XAI visualisations

Run:
```
python 02_evaluate_xai.py
```
This script loads the saved VGG16 checkpoint and evaluates the model using the testing dataset. It also generates LRP and Grad-CAM explanations for selected MRI images.

Step 4: Train the model (optional)

If you wish to train the model again, run:
```
python 01_train_vgg16.py
```
This script trains the VGG16 model using the training dataset and saves the resulting checkpoint to:
```
models/brain_tumor_vgg16.pth
```
Note: Training is optional if you have already downloaded the supplied trained checkpoint.

## 5. Model Evaluation Results

The final trained model achieved the following results on the 394-image testing dataset:

|Metric|Result|
| --- | --- |
|Test accuracy|80.20%|
|Macro precision|0.87|
|Macro recall|0.80|
|Macro F1-score|0.78|
|Weighted F1-score|0.77|

The model's classification performance varies across the four categories. In particular, the glioma class has a recall of 0.32, indicating that some glioma images e incorrectly classified as other categories.

Therefore, overall accuracy alone does not fully represent the model's performance.

## 6. Sample Result
Case A - Image ID 21
<img width="5070" height="1719" alt="xai_comparison_image_21" src="https://github.com/user-attachments/assets/877aca28-ac34-400e-9f7e-0dffbf04cb88" />

Case B - Image ID 14
<img width="5070" height="1719" alt="xai_comparison_image_14" src="https://github.com/user-attachments/assets/47f36375-7cc2-4a6a-b732-5b7501d71720" />

Case C - Image ID 255
<img width="5070" height="1710" alt="xai_comparison_image_255" src="https://github.com/user-attachments/assets/2c1b7118-40c3-4ef1-9022-83f21b4dfeb9" />


