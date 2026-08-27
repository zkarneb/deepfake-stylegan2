"""Gradio app for Deepfake Video & Image Detection."""

import argparse
import os
import tempfile
from pathlib import Path
from typing import List, Tuple, Optional

import cv2
import gradio as gr
import numpy as np
import torch
import torch.nn as nn
from facenet_pytorch import MTCNN
from PIL import Image

from models import StyleGAN2Discriminator


def get_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


class DeepfakeDetector:
    """Deepfake detection pipeline with MTCNN face extraction and StyleGAN2 Discriminator."""

    def __init__(
        self,
        checkpoint_path: str,
        device: torch.device,
        img_size: int = 256,
        alpha: float = 0.3,
        stride: int = 10,
    ):
        self.device = device
        self.img_size = img_size
        self.alpha = alpha
        self.stride = stride

        print(f"Loading model from {checkpoint_path}...")
        self.model = StyleGAN2Discriminator().to(device)
        state = torch.load(checkpoint_path, map_location=device)
        self.model.load_state_dict(state["model_state_dict"])
        self.model.eval()

        print("Initializing MTCNN...")
        self.mtcnn = MTCNN(keep_all=False, post_process=False, device=device)

        # ImageNet normalization for [-1, 1] range
        self.mean = torch.tensor([0.5, 0.5, 0.5], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.5, 0.5, 0.5], device=device).view(1, 3, 1, 1)

    def expand_bbox(self, bbox: List[float], width: int, height: int) -> Tuple[int, int, int, int]:
        x1, y1, x2, y2 = bbox
        w = x2 - x1
        h = y2 - y1
        margin_w = w * self.alpha
        margin_h = h * self.alpha

        x1 = max(0, int(x1 - margin_w))
        y1 = max(0, int(y1 - margin_h))
        x2 = min(width, int(x2 + margin_w))
        y2 = min(height, int(y2 + margin_h))

        return x1, y1, x2, y2

    def preprocess_face(self, face_rgb: np.ndarray) -> torch.Tensor:
        """Convert face crop to normalized tensor."""
        face_resized = cv2.resize(face_rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        face_tensor = torch.from_numpy(face_resized).float().permute(2, 0, 1) / 255.0
        face_tensor = (face_tensor - self.mean.squeeze()) / self.std.squeeze()
        return face_tensor.unsqueeze(0)

    def detect_faces_in_frame(self, frame_rgb: np.ndarray) -> List[Tuple[torch.Tensor, Tuple[int, int, int, int]]]:
        """Detect faces in a single frame and return preprocessed tensors with bboxes."""
        height, width = frame_rgb.shape[:2]
        boxes, _ = self.mtcnn.detect(frame_rgb)

        faces = []
        if boxes is not None and len(boxes) > 0:
            for bbox in boxes:
                x1, y1, x2, y2 = self.expand_bbox(bbox.tolist(), width, height)
                face = frame_rgb[y1:y2, x1:x2]
                if face.size > 0:
                    face_tensor = self.preprocess_face(face)
                    faces.append((face_tensor, (x1, y1, x2, y2)))
        return faces

    def predict_frame(self, frame_rgb: np.ndarray) -> List[Tuple[float, Tuple[int, int, int, int]]]:
        """Run detection on a single frame."""
        faces = self.detect_faces_in_frame(frame_rgb)
        results = []

        if not faces:
            return results

        batch = torch.cat([f[0] for f in faces], dim=0).to(self.device)
        with torch.no_grad():
            logits = self.model(batch).squeeze(1)
            probs = torch.sigmoid(logits).cpu().numpy()

        for prob, (_, bbox) in zip(probs, faces):
            results.append((float(prob), bbox))

        return results

    def process_image(self, image_path: str) -> Tuple[str, float, List[np.ndarray]]:
        """Process a single image file."""
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")
        frame_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        results = self.predict_frame(frame_rgb)

        if not results:
            return "NO FACE DETECTED", 0.0, []

        probs = [r[0] for r in results]
        mean_prob = np.mean(probs)
        verdict = "FAKE" if mean_prob > 0.5 else "REAL"
        confidence = mean_prob if mean_prob > 0.5 else 1 - mean_prob

        # Draw bboxes on original image for preview
        preview = frame_rgb.copy()
        for prob, (x1, y1, x2, y2) in results:
            color = (255, 0, 0) if prob > 0.5 else (0, 255, 0)
            cv2.rectangle(preview, (x1, y1), (x2, y2), color, 2)
            label = f"{'Fake' if prob > 0.5 else 'Real'}: {prob:.2f}"
            cv2.putText(preview, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        face_crops = []
        for _, (x1, y1, x2, y2) in results:
            face = frame_rgb[y1:y2, x1:x2]
            if face.size > 0:
                face_crops.append(cv2.resize(face, (256, 256)))

        return verdict, confidence * 100, face_crops

    def process_video(self, video_path: str) -> Tuple[str, float, List[np.ndarray], List[np.ndarray]]:
        """Process a video file."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        all_probs = []
        face_crops = []
        preview_frames = []
        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % self.stride != 0:
                frame_count += 1
                continue

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.predict_frame(frame_rgb)

            if results:
                probs = [r[0] for r in results]
                all_probs.extend(probs)

                # Use first detected face for preview
                prob, (x1, y1, x2, y2) = results[0]
                face = frame_rgb[y1:y2, x1:x2]
                if face.size > 0:
                    face_crops.append(cv2.resize(face, (256, 256)))

                # Draw on preview frame
                preview = frame_rgb.copy()
                color = (255, 0, 0) if prob > 0.5 else (0, 255, 0)
                cv2.rectangle(preview, (x1, y1), (x2, y2), color, 2)
                label = f"{'Fake' if prob > 0.5 else 'Real'}: {prob:.2f}"
                cv2.putText(preview, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                preview_frames.append(cv2.resize(preview, (640, 360)))

            frame_count += 1

        cap.release()

        if not all_probs:
            return "NO FACE DETECTED", 0.0, [], []

        mean_prob = np.mean(all_probs)
        verdict = "FAKE" if mean_prob > 0.5 else "REAL"
        confidence = mean_prob if mean_prob > 0.5 else 1 - mean_prob

        return verdict, confidence * 100, face_crops, preview_frames


def create_app(
    checkpoint_path: str = "checkpoints/best_model.pth",
    device: str = "auto",
    img_size: int = 256,
    alpha: float = 0.3,
    stride: int = 10,
):
    """Create Gradio interface."""
    device_obj = get_device(device)
    detector = DeepfakeDetector(checkpoint_path, device_obj, img_size, alpha, stride)

    def process_file(file):
        if file is None:
            return "No file uploaded", 0, [], [], "Please upload an image or video."

        ext = Path(file.name).suffix.lower()
        try:
            if ext in [".jpg", ".jpeg", ".png", ".bmp"]:
                verdict, confidence, face_crops = detector.process_image(file.name)
                preview_imgs = face_crops
                video_previews = []
            elif ext in [".mp4", ".avi", ".mov", ".mkv"]:
                verdict, confidence, face_crops, video_previews = detector.process_video(file.name)
                preview_imgs = face_crops
            else:
                return "Unsupported format", 0, [], [], f"Unsupported file format: {ext}"

            # Format face crops for gallery
            gallery = []
            for i, crop in enumerate(preview_imgs[:10]):  # Limit to 10
                gallery.append((crop, f"Face {i+1}"))

            video_gallery = []
            for i, frame in enumerate(video_previews[:5]):  # Limit to 5
                video_gallery.append((frame, f"Frame {i+1}"))

            status = f"Verdict: {verdict} | Confidence: {confidence:.1f}%"
            if verdict == "NO FACE DETECTED":
                status += " (No faces found in file)"

            return status, confidence, gallery, video_gallery, ""

        except Exception as e:
            return f"Error: {str(e)}", 0, [], [], str(e)

    with gr.Blocks(title="Deepfake Detector", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# Deepfake Video & Image Detection")
        gr.Markdown("Upload an image or video to detect deepfakes using StyleGAN2 Discriminator.")

        with gr.Row():
            with gr.Column(scale=1):
                file_input = gr.File(
                    label="Upload Image or Video",
                    file_types=[".jpg", ".jpeg", ".png", ".bmp", ".mp4", ".avi", ".mov", ".mkv"],
                )
                submit_btn = gr.Button("Analyze", variant="primary", size="lg")

            with gr.Column(scale=1):
                status_output = gr.Textbox(label="Result", interactive=False)
                confidence_slider = gr.Slider(0, 100, label="Confidence (%)", interactive=False)

        with gr.Row():
            with gr.Column():
                gr.Markdown("### Extracted Faces")
                face_gallery = gr.Gallery(label="Detected Faces", columns=4, height="auto")

            with gr.Column():
                gr.Markdown("### Video Preview Frames")
                video_gallery = gr.Gallery(label="Sampled Frames", columns=3, height="auto")

        error_output = gr.Textbox(label="Error Details", visible=False)

        def handle_submit(file):
            status, conf, faces, video_frames, error = process_file(file)
            return (
                status,
                conf,
                faces if faces else None,
                video_frames if video_frames else None,
                gr.update(visible=bool(error), value=error),
            )

        submit_btn.click(
            handle_submit,
            inputs=[file_input],
            outputs=[status_output, confidence_slider, face_gallery, video_gallery, error_output],
        )

    return demo


def main():
    parser = argparse.ArgumentParser(description="Deepfake Detector Gradio App")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pth", help="Model checkpoint path")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Device")
    parser.add_argument("--img_size", type=int, default=256, help="Input image size")
    parser.add_argument("--alpha", type=float, default=0.3, help="BBox expansion factor")
    parser.add_argument("--stride", type=int, default=10, help="Video frame sampling stride")
    parser.add_argument("--port", type=int, default=7860, help="Gradio server port")
    parser.add_argument("--share", action="store_true", help="Create public Gradio link")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"Warning: Checkpoint not found at {checkpoint_path}")
        print("The app will start but detection will fail until a valid checkpoint is provided.")

    demo = create_app(
        checkpoint_path=str(checkpoint_path),
        device=args.device,
        img_size=args.img_size,
        alpha=args.alpha,
        stride=args.stride,
    )

    demo.launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()