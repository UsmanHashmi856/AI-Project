## Multimodal Malware Family Classification

AI-2002 – Artificial Intelligence | Fall 2026

A multimodal machine learning project that classifies malware samples into nine different malware families using binary visualization, assembly instruction sequences, and engineered numerical features.

Team Members
Name	Roll Number
Usman	24K-2014
Asif	24I-2002
Afzal	24I-2117

Group: G24

Project Overview

This project implements a multimodal malware classification system using the Microsoft Malware Classification Challenge (BIG 2015) dataset.

The system analyzes three different modalities extracted from malware samples:

Image modality: Converts hexadecimal byte sequences into 64×64 grayscale images.
Text modality: Extracts x86 assembly opcodes and represents them using TF-IDF.
Numeric modality: Extracts statistical and structural features from binary and assembly files.

The objective is to classify malware into nine known families and investigate the detection of previously unseen malware families.

Malware Families

The classifier recognizes the following nine families:

Ramnit
Lollipop
Kelihos_ver3
Vundo
Simda
Tracur
Kelihos_ver1
Obfuscator.ACY
Gatak
Methodology
1. Data Preprocessing
Selected samples according to Group 24's assigned random seed.
Excluded reserved samples for final evaluation.
Checked duplicate files, missing byte values, and short assembly files.
Applied stratified train, validation, and test splitting.
Used training-only preprocessing to prevent data leakage.
2. Feature Engineering

Image Features

Converted hexadecimal bytes into grayscale images.
Mapped unavailable bytes (??) to zero.
Used a row width of 256 pixels.
Resized images to 64×64.

Text Features

Extracted x86 assembly opcodes.
Applied TF-IDF vectorization.
Used opcode n-grams ranging from 1 to 3.

Numeric Features

Byte entropy and file size.
Zero-byte and 0xFF ratios.
Unknown-byte ratio.
Byte histogram features.
Assembly size and opcode statistics.
Section count and branch ratio.
3. Clustering

Applied K-Means clustering with nine clusters to investigate the natural grouping of malware families.

4. Machine Learning Models

Three models were developed:

Model	Architecture	Input
M1	Logistic Regression	Text + Numeric
M2	Multilayer Perceptron (MLP)	Image
M3	Multimodal Fusion Neural Network	Image + Text + Numeric

M3 combines image and text/numeric representations through separate neural network branches.

5. Evaluation

The models were evaluated using:

Macro-F1 score
Precision and recall
Confusion matrices
Modality ablation experiments
Robustness testing
Unknown-family detection
Validation Results
Model	Validation Macro-F1
M1 – Classical	0.9781
M2 – Image MLP	0.6903
M3 – Multimodal Fusion	0.9936

Results are taken from the project report and should be checked against the final notebook outputs.

Technologies Used
Python 3
NumPy
Pandas
Scikit-learn
TensorFlow / Keras
Matplotlib
Seaborn
Pillow
Streamlit
Joblib
SciPy
Streamlit Demo

The project includes an interactive Streamlit application.

The application allows users to:

Upload a .bytes file.
Upload its corresponding .asm file.
Generate the grayscale binary image.
Predict the malware family.
Display probability scores for all nine families.

Run the application using:

bash
pip install -r requirements.txt
streamlit run G24_demo.py


Place the G24_saved_models directory alongside G24_demo.py before running the application.

Repository Structure
text
AI-2002-Malware-Classification/
│
├── G24_notebook.ipynb
├── G24_demo.py
├── G24_report.pdf
├── G24_statement.pdf
├── predictions.csv
├── ablation_results.csv
├── requirements.txt
├── README.md
│
└── G24_saved_models/
    ├── model_m3.keras
    ├── tfidf_vectorizer.pkl
    ├── numeric_scaler.pkl
    └── feature_config.json

Dataset

Dataset: Microsoft Malware Classification Challenge (BIG 2015).

https://www.kaggle.com/c/malware-classification/data

The original dataset is subject to Kaggle competition rules and is not included in this repository.

No raw malware dataset files are distributed with this project.

Reproducibility
Group subset random seed: 24.
Train/validation/test split random seed: 42.
Model randomness: fixed seed 42.
Reserved evaluation sampling seed: 2026.
Important Notice

This repository contains an academic machine learning project developed for AI-2002.

It is intended for educational and research purposes, focusing on static malware classification. It does not execute malware samples.

The original dataset and raw .bytes and .asm files are not included.
