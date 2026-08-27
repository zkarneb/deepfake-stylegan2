# AGENTS.md — Deepfake Video Detection using StyleGAN2 Discriminator

## 1. Project Overview & Objective
This project implements a deepfake video detection system using a modified **StyleGAN2 Discriminator** (ResNet-based architecture with Minibatch Standard Deviation layer) adapted as a binary classifier (0 for Real, 1 for Fake).

## 2. Tech Stack & Environment
- **Language:** Python >= 3.8
- **Deep Learning Framework:** PyTorch & Torchvision (CUDA accelerated)
- **Face Extraction & Video I/O:** MTCNN (`facenet-pytorch`) & OpenCV (`cv2`)
- **Metrics & Analysis:** Scikit-learn, Matplotlib, Seaborn
- **Inference & Demo:** Gradio

## 3. Dataset & Preprocessing Invariants
- **Dataset Source:** FaceForensics++ (C23 Compression).
  - Real: 1,000 original sequence videos.
  - Fake: 1,000 manipulated videos (250 Deepfakes, 250 Face2Face, 250 FaceSwap, 250 NeuralTextures).
- **Face Extraction Standards:**
  - Face Detector: MTCNN (`facenet-pytorch`).
  - Bounding Box Padding: Margin expansion factor $\alpha = 0.3$.
  - Target Resolution: $256 \times 256$ pixels (RGB format).
  - Frame Sampling: Stride of 10 frames per video.
- **Dataset Splitting:**
  - Ratio: 70% Train, 15% Validation, 15% Test.
  - Strategy: **Subject-Independent Split** based on Video IDs (all frames from a single video must belong strictly to one partition to prevent data leakage).

## 4. Model Architecture Invariants
- **Backbone:** StyleGAN2 Discriminator architecture (ResNet downsampling blocks with blur kernels and equalized learning rate convolutions).
- **Spatial Artifact Detection:** Minibatch Standard Deviation Layer to capture spatial texture diversity and GAN boundary artifacts.
- **Classification Head:** Global Average Pooling + Fully Connected Linear layer outputting a single raw logit.
- **Loss Function:** `torch.nn.BCEWithLogitsLoss`.

## 5. Evaluation Protocol
- **Frame-Level Metrics:** Accuracy, Macro F1-Score, AUC-ROC, Confusion Matrix.
- **Video-Level Aggregation:** Mean score across extracted face frames per video with a classification threshold of 0.5.
- **Subgroup Analysis:** Separate evaluation on each manipulation method (Deepfakes, Face2Face, FaceSwap, NeuralTextures).