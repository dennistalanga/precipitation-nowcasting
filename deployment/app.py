import os
import json
import logging
from io import BytesIO
from pathlib import Path

import torch
import numpy as np
import mlflow
import mlflow.pytorch
from fastapi import FastAPI, HTTPException, UploadFile, File

from deployment.schemas import ModelMetadata, NowcastResponse
from deployment.pipeline import transform_sequence_to_tensor

# Get Uvicorn's native error logger to match the default API style
logger = logging.getLogger("uvicorn.error")

app = FastAPI(title="Precipitation Nowcasting Service", version="1.0.0")

# Global placeholders for dynamic environment configuration states
MODEL = None
TRAINING_METADATA = {}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@app.on_event("startup")
def initialize_inference_environment():
    """Pulls the registered model graph and metadata directly from MLflow via alias."""
    global MODEL, TRAINING_METADATA, DEVICE
    
    logger.info("Initializing Live Machine Learning Inference Deployment Engine")
    
    try:
        # 1. Connect to the MLflow Tracking Server
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
        mlflow.set_tracking_uri(tracking_uri)
        client = mlflow.client.MlflowClient()

        # 2. Target the unified model registry alias
        model_uri = os.getenv("MODEL_URI", "models:/precipitation-nowcaster@production")
        logger.info(f"Fetching compiled model graph from MLflow URI: {model_uri}")

        # 3. Resolve the parent Run ID from the alias or version to fetch experiment.json
        run_id = None
        if model_uri.startswith("models:/"):
            target = model_uri.replace("models:/", "")
            if "@" in target:
                name, alias = target.split("@", 1)
                version_info = client.get_model_version_by_alias(name=name, alias=alias)
                run_id = version_info.run_id
            elif "/" in target:
                name, version = target.split("/", 1)
                version_info = client.get_model_version(name=name, version=version)
                run_id = version_info.run_id
        elif model_uri.startswith("runs:/"):
            run_id = model_uri.split("/")[1]

        # 4. Load the compiled PT2 graph directly
        MODEL = mlflow.pytorch.load_model(model_uri=model_uri, map_location=DEVICE)
        MODEL = MODEL.to(DEVICE)

        # 5. Download experiment.json from the parent run for preprocessing & metadata
        if run_id:
            local_meta_path = mlflow.artifacts.download_artifacts(
                run_id=run_id,
                artifact_path="experiment.json"
            )
            with open(local_meta_path, "r") as f:
                TRAINING_METADATA = json.load(f)
            logger.info(f"Loaded preprocessing and model metadata from parent run: {run_id}")
        else:
            logger.warning("Could not resolve parent run_id; falling back to default metadata.")
            TRAINING_METADATA = {}

        num_params = sum(p.numel() for p in MODEL.parameters())
        logger.info(f"Successfully deployed network ({num_params:,} parameters) onto hardware target: {DEVICE}")
        
    except Exception as e:
        logger.error(f"CRITICAL SYSTEM FAILURE: Deployment environment could not start: {str(e)}")
        raise RuntimeError(e)

@app.get("/meta", response_model=ModelMetadata)
def get_service_metadata():
    """Exposes current model architecture parameters and input dimensions to external clients."""
    if not TRAINING_METADATA:
        raise HTTPException(status_code=503, detail="Service configuration state is uninitialized.")
        
    model_cfg = TRAINING_METADATA.get("model", {})
    hyper_cfg = TRAINING_METADATA.get("hyperparameters", {})
    prep_cfg = TRAINING_METADATA.get("preprocessing", {})

    return ModelMetadata(
        model_name=model_cfg.get("architecture", "unknown"),
        sequence_length=hyper_cfg.get("sequence_length", 6),
        predict_steps=hyper_cfg.get("predict_steps", 6),
        input_resolution=[
            prep_cfg.get("resize_height", 256),
            prep_cfg.get("resize_width", 256)
        ],
        clip_value=prep_cfg.get("clip_value", 1500.0),
        additional_hyperparameters=hyper_cfg
    )

@app.post("/predict", response_model=NowcastResponse)
async def generate_nowcast(file: UploadFile = File(...)):
    """Receives a raw NumPy sequence file [Sequence, H, W] and performs real-time inference."""
    logger.info(f"Received raw execution request payload: '{file.filename}'")
    
    if not file.filename.endswith(".npy"):
        raise HTTPException(status_code=400, detail="Invalid binary format payload. Must be a .npy file.")
        
    try:
        contents = await file.read()
        raw_sequence = np.load(BytesIO(contents))
        
        # 1. Safely extract configuration scalars from the nested metadata dictionary
        hyper_cfg = TRAINING_METADATA.get("hyperparameters", {})
        prep_cfg = TRAINING_METADATA.get("preprocessing", {})

        seq_len = hyper_cfg.get("sequence_length", 6)
        h = prep_cfg.get("resize_height", 256)
        w = prep_cfg.get("resize_width", 256)
        clip_value = prep_cfg.get("clip_value", 1500.0)

        # 2. Pass the explicit, required positional arguments to the tensor bridge
        input_tensor = transform_sequence_to_tensor(
            raw_sequence=raw_sequence, 
            seq_len=seq_len, 
            h=h, 
            w=w, 
            clip_value=clip_value
        )
        input_tensor = input_tensor.to(DEVICE)
        logger.info(f"Completed input array tensor preprocessing conversions. Moving data tensors to {DEVICE}...")
        
        # Execute forward pass within a zero-gradient inference loop
        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=DEVICE.type == "cuda"):
                prediction = MODEL(input_tensor)
                
        logger.info("Model forward-pass execution completed successfully. Formatting structured predictions...")
        
        # Drop batch layout dimensions from [1, Steps, H, W] down to [Steps, H, W]
        prediction_numpy = prediction.squeeze(0).cpu().numpy()
        
        return NowcastResponse(
            success=True,
            prediction_shape=list(prediction_numpy.shape),
            predictions=prediction_numpy.tolist()
        )
        
    except ValueError as val_err:
        logger.error(f"Validation failure during input stream conversion transformations: {str(val_err)}")
        raise HTTPException(status_code=422, detail=str(val_err))
    except Exception as e:
        logger.error(f"Inference execution engine exception occurred: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Inference execution engine failure: {str(e)}")
