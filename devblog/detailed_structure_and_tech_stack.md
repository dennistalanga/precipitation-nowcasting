## Detailed Project Structure

```text
precipitation-nowcasting/
├── assets/             # Documentation visuals and diagrams
├── configs/            # YAML configuration files for make commands
├── data/               # Local dataset files (git-ignored)
│   ├── difficulty/     # Dataset difficulty assessment results
│   ├── processed/      # Preprocessed uncompressed radar data
│   └── raw/            # Compressed radar data from MeteoNet
├── deployment/         # 🚀 Production Serving Infrastructure Layer
│   ├── app.py          # FastAPI web service endpoint mapping and setup logic
│   ├── pipeline.py     # Live matrix preprocessing and validation bridge
│   ├── schemas.py      # Strict runtime Pydantic response data schemas
│   └── test_api.py     # Endpoint automated integration test execution suite
├── environment.yml     # Conda environment config file
├── docker-compose.yml  # Orchestrates FastAPI + MLflow containers
├── Dockerfile          # Single-stage container instruction blueprint
├── .dockerignore       # Context block firewall filter parameters
├── Makefile            # Complete pipeline automation orchestration interface
├── devblog/            # 📖 Technical engineering articles and design journals
├── mlruns/             # MLflow SQLite backend store & artifact proxy vault (git-ignored)
├── notebooks/          # Exploration, prototyping, and evaluation
├── output/             # Ephemeral local runtime cache synced to MLflow (git-ignored)
│   ├── logs/           # Transient execution logs
│   ├── models/         # Temporary training checkpoints & plots
│   ├── evaluation/     # Temporary test predictions & verification metrics
│   ├── notebook_cache/ # Local cache for MLflow artifacts fetched in notebooks
│   └── tuning/         # Temporary random search sweep results
├── README.md
└── src/
    ├── data/           # Preprocessing, datasets, stratification
    ├── evaluation/     # Model evaluation pipeline, loss- and metrics definitions
    ├── models/         # Model implementations and factories
    ├── inference/      # Model inference and live predictions (not yet implemented)
    ├── training/       # Model training pipeline
    ├── tuning/         # Hyperparameter optimization
    ├── utils/          # Shared utilities and logging
    └── visualization/  # Plotting for training, prediction, and evaluation
```

## Full Tech Stack

| Category                   | Technologies                  | Use Case
| -------------------------- | ----------------------------- | ----------------------------------------------------------------------------------------------------------
| **Language**               | Python 3.11                   | Core application runtime and pipeline implementation
| **Deep Learning**          | PyTorch                       | Neural network implementation, tensor operations, automatic differentiation, and GPU training
| **Web Framework**          | FastAPI                       | Production-grade model serving microservice and routing layer                                              |
| **Data Validation**        | Pydantic                      | Strict runtime configuration parsing, type enforcement, and response JSON serialization                    |
| **Server Engine**          | Uvicorn                       | High-performance, asynchronous ASGI web server processing                                                  |
| **System Validation**      | Requests                      | Automated end-to-end endpoint infrastructure testing                                                       |
| **Data Analysis**          | Scikit-learn                  | Unsupervised K-Means clustering for archive difficulty stratification and balanced dataset construction
| **Numerical Computing**    | NumPy                         | Numerical processing, array manipulation, preprocessing, memory-mapped data loading, and evaluation metrics
| **Data Processing**        | Pandas                        | Archive characterization, difficulty scoring, clustering results, and experiment summaries
| **Computer Vision**        | OpenCV, ImageIO, Scikit-Image | Radar image preprocessing, resizing, validation, and animated prediction visualizations 
| **Data Loading**           | PyTorch Dataset & DataLoader  | Lazy-loading spatiotemporal radar sequences with parallel data streaming
| **Visualization**          | Matplotlib, Seaborn, Cartopy  | Training diagnostics, prediction analysis, statistical visualizations, and geospatial plotting
| **Experiment Tracking**    | MLflow 3.11 (SQLite + Registry) | Centralized experiment lineage, metric logging, artifact HTTP proxy, and alias-based Model Registry (`@production`)
| **Containerization**       | Docker, Docker Compose        | Multi-container orchestration decoupling the MLflow tracking server from the stateless FastAPI inference service
| **Interactive Analysis**   | Jupyter Notebook              | Exploratory data analysis, preprocessing design, prediction inspection, and experimental prototyping
| **Environment Management** | Conda                         | Dependency management and reproducible development environments
| **Automation**             | Bash, Make                    | Pipeline automation for preprocessing, training, evaluation, hyperparameter search, and visualization
| **Version Control**        | Git                           | Distributed source control and project version management