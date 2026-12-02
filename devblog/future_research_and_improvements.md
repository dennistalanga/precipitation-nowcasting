# 📖 DevBlog: Research & Engineering Roadmap

**Author:** Dennis Bob Talanga  
**Category:** Future Work & Development Roadmap  
**Context:** Project *Precipitation Radar Nowcasting using Deep Learning*

---

## 🎯 Overview

With the core data pipeline, MLflow experiment tracking, and containerized FastAPI serving infrastructure established, future development focuses on three concrete milestones: **mitigating spatial blurring via physics-inspired loss functions**, **benchmarking spatiotemporal architectures**, and **hardening the production stack for cloud deployment**.

---

## ⚡ 1. Loss Functions & Multi-Task Learning

Optimizing standard pixel-wise Mean Squared Error (MSE) encourages conservative, blurry forecasts when future storm positions are uncertain. Before scaling up model complexity, the next experiments systematically evaluate objective functions on the Baseline CNN:

*   **Huber Loss:** Reducing sensitivity to extreme convective outliers while preserving sharp gradients across light-to-moderate rain fields.
*   **Differentiable Structure Loss (SAL Approximation):** Implementing a smooth, sigmoid-based approximation of the meteorological **Structure ($S$)** component from the SAL metric to directly penalize spatial over-smoothing and preserve convective cell geometry.
*   **Learnable Multi-Loss Weighting:** Combining pixel-wise regression accuracy with structural fidelity using homoscedastic uncertainty weighting so the network dynamically balances loss magnitudes during training.
*   **Multi-Task Architecture Heads:** Extending the decoder with a primary continuous regression head alongside 2–3 auxiliary binary segmentation heads targeting moderate, heavy, and extreme precipitation exceedance thresholds.

---

## 🧠 2. Spatiotemporal Architectures

To move beyond simple channel-stacking, two primary architectures (and one exploratory graph formulation) will be benchmarked against the Baseline CNN on identical stratified splits:

*   **ConvLSTM U-Net (Bottleneck Recurrence):** Combining spatial U-Net skip connections—to preserve high-frequency storm boundaries—with recurrent ConvLSTM layers at the bottleneck to explicitly model temporal advection and storm motion.
*   **3D-Conv Vision Transformer (ViT):** Embedding spatiotemporal radar patches via 3D convolutions, modeling long-range atmospheric dependencies with self-attention, and reconstructing high-resolution forecasts using skip connections and **PixelShuffle** upsampling to avoid checkerboard artifacts.
*   **Spatiotemporal Graph Neural Network *(Exploratory)*:** Representing active radar cells or regional grid nodes as a dynamic graph to model non-local storm propagation and cell splitting/merging.

---

## ☁️ 3. Production Hardening, Testing & Cloud Deployment

To bridge local container orchestration with production cloud workflows:

*   **Automated Testing & CI/CD:** Implementing a `pytest` suite covering tensor shapes, dataset temporal continuity checks, and API schemas, automated via **GitHub Actions** (linting with `ruff` and running `make docker-build` on pull requests).
*   **ONNX Runtime Acceleration:** Exporting the top-performing model to **ONNX** (`onnxruntime`) to benchmark CPU inference latency gains over standard PyTorch graphs inside the FastAPI container.
*   **Cloud Migration (AWS):** Transitioning the local MLflow + Docker stack to cloud primitives—storing processed `.npy` radar archives on **AWS S3**, executing GPU training runs on **EC2** logged remotely to MLflow, and hosting the stateless FastAPI inference microservice.
