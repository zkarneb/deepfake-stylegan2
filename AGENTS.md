# AGENTS.md — Deepfake Video Detection using StyleGAN2 Framework

## 1. Project Overview & Objective
This project implements a robust deepfake video detection pipeline leveraging the **StyleGAN2 architecture**. It employs a **Pretrained StyleGAN2 Generator** for synthetic artifact data augmentation and a **StyleGAN2 Discriminator** adapted as a high-precision binary classifier (0 = Real, 1 = Fake).

## 2. Tech Stack & Environment
- **Language:** Python >= 3.8
- **Deep Learning Framework:** PyTorch & Torchvision (CUDA accelerated)
- **Face Extraction & Video I/O:** MTCNN (`facenet-pytorch`) & OpenCV (`cv2`)
- **Metrics & Analysis:** Scikit-learn, Matplotlib, Seaborn
- **Inference & Demo:** Gradio

## 3. Dataset & Preprocessing Protocol
- **Dataset Source:** FaceForensics++ (C23 Compression) + Synthetic GAN Faces.
  - Real: Original sequence videos.
  - Fake: Manipulated videos (Deepfakes, Face2Face, FaceSwap, NeuralTextures).
  - Synthetic Fake: High-fidelity faces generated via Pretrained StyleGAN2 Generator (FFHQ 256x256).
- **Face Extraction & Normalization:**
  - Face Detector: MTCNN (`facenet-pytorch`) with bounding box expansion $\alpha = 0.3$.
  - Target Resolution: $256 \times 256$ pixels (RGB format, normalized to $[-1, 1]$).
  - Frame Sampling: Stride of 10 frames per video.
- **Dataset Splitting:**
  - Ratio: 70% Train, 15% Validation, 15% Test.
  - Strategy: Subject-Independent Split based on Video IDs (all synthetic GAN samples allocated strictly to Training).

## 4. Model Architecture Invariants
- **Generator ($G$):** Pretrained StyleGAN2 synthesis network mapping 512-d latent vectors $z \sim \mathcal{N}(0, I)$ to $256 \times 256 \times 3$ synthetic face crops.
- **Discriminator ($D$):** StyleGAN2 ResNet-based backbone with progressive downsampling residual blocks (`ResBlockDown`), LeakyReLU ($\alpha = 0.2$), spatial pooling, and a linear classification head outputting a raw logit scalar.
- **Loss Function:** `torch.nn.BCEWithLogitsLoss`.
- **Optimizer:** Adam ($\text{lr} = 10^{-4}, \beta_1 = 0.9, \beta_2 = 0.999$, weight decay $= 10^{-5}$).

## 5. Evaluation Protocol
- **Model Checkpointing:** Best model weights selected based on peak Validation AUC-ROC.
- **Frame-Level Metrics:** Accuracy, Precision, Recall, Macro F1-Score, AUC-ROC, Confusion Matrix.
- **Video-Level Aggregation:** Mean predicted probability across sampled face frames with a 0.5 threshold.
- **Subgroup Analysis:** Performance breakdown on Deepfakes, Face2Face, FaceSwap, NeuralTextures, and Synthetic GAN samples.