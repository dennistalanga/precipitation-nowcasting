# 📖 DevBlog: End-to-End MLOps with MLflow Tracking & Model Registry

Transitioning a deep learning research codebase into a reproducible engineering system requires eliminating fragile local folder dependencies (`output/models/latest`) and establishing a single source of truth for metrics, artifacts, and deployable weights. 

This article details the architectural decisions behind integrating **MLflow** and **Docker Compose** across the training, hyperparameter optimization, evaluation, and FastAPI serving layers.

---

## 1. Decoupled Multi-Container Architecture

Rather than coupling the inference microservice to a local host directory via shared volume mounts, the infrastructure is split into two independent services orchestrated via `docker-compose.yml`:

```text
┌──────────────────────────────────────┐       HTTP / REST API       ┌──────────────────────────────────────┐
│         MLflow Tracking Server       │ ◄─────────────────────────► │        FastAPI Inference API         │
│  • SQLite Metadata Store (mlflow.db) │                             │  • Stateless Worker Container        │
│  • Artifact HTTP Proxy Vault         │                             │  • Loads models:/...@production      │
│  • Model Registry & Aliases          │                             │  • Fetches experiment.json metadata  │
└──────────────────────────────────────┘                             └──────────────────────────────────────┘
```

* **Stateless Ephemeral Workspaces:** Training and evaluation scripts write logs, JSON summaries, and diagnostic plots to a transient local directory (`output/`) and stream them to the server via MLflow's Artifact HTTP Proxy (`mlflow.log_artifact` / `mlflow.log_artifacts`). This keeps the Python codebase completely agnostic to whether the underlying storage vault is a local volume or a cloud object store (e.g., AWS S3).
* **DNS Rebinding & Proxy Security:** Because MLflow 3.x enforces strict `Host` header validation to prevent DNS rebinding attacks, the tracking server explicitly allowlists internal Docker network service names (`--allowed-hosts "localhost:*,127.0.0.1:*,mlflow:*,mlflow_server:*"`) so microservices communicate seamlessly across the container bridge.

---

## 2. Structured Experiment Hierarchy & Lineage

To keep experiment comparisons clean across standalone runs, hyperparameter sweeps, and out-of-sample evaluations, runs follow a strict parent-child hierarchy:

1. **Standalone Training Runs:** Logged at the root level with full system provenance (`env_hardware`, `env_framework`), dataset profiles (`mlflow.data.from_numpy` capturing valid vs. discarded sequences), epoch-by-epoch loss curves, and diagnostic plots.
2. **Hyperparameter Optimization (HPO):** `random_search.py` opens a parent sweep run and nests each candidate trial (`nested=True`). HPO trials log lightweight `.pt` checkpoints as standard artifacts rather than polluting the Model Registry.
3. **Nested Evaluation Runs:** `evaluate.py` attaches directly to the parent training `run_id` as a nested child run, logging multi-horizon meteorological skill scores (`POD`, `FAR`, `CSI`, `HSS`, `SEDS`, `FSS`, `SAL`), spatial MAE footprints, and prediction manifests.

---

## 3. Unified Model Registry, Aliases & CPU-Portable `pt2` Graphs

### Service-Level Naming + Metadata Tags
Instead of fragmenting the Model Registry across separate names per architecture (`baseline_cnn`, `unet`, `convlstm`), all production candidates register under a single service-level name: **`precipitation-nowcaster`**.
* **Version Differentiators:** Each registered version is automatically tagged with `architecture`, `loss_function`, `pipeline_stage`, and `run_id`, alongside a config-driven human-readable description.
* **Alias-Driven Deployment (`@production`):** The FastAPI container targets `models:/precipitation-nowcaster@production`. Promoting a new architecture or rolling back an underperforming model requires only reassigning the `@production` alias in MLflow—zero changes to `docker-compose.yml` or application code.

### Hardware-Portable `torch.export` (`pt2`) Serialization
Models are serialized using PyTorch 2's static graph export (`serialization_format="pt2"`) with an explicit `TensorSpec` input signature (`[1, sequence_length, 2, H, W]`). 

Because `torch.export.load()` preserves the device placement recorded at export time, models are explicitly moved to `"cpu"` immediately before calling `mlflow.pytorch.log_model(...)`. This ensures:
* **Evaluation (`evaluate.py`)** downloads the CPU graph and moves it onto CUDA (`model.to(device)`) for high-throughput GPU testing.
* **Serving (`deployment/app.py`)** loads the exact same artifact inside a lightweight, CPU-only Docker container without requiring NVIDIA runtime dependencies in production.
