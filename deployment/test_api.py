import io
import os
import time
import requests
import numpy as np

# Allows overriding via API_BASE_URL when running inside Docker or CI/CD
BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")


def run_integration_tests():
    print("=" * 60)
    print(f"STARTING LIVE INFRASTRUCTURE INTEGRATION SUITE ({BASE_URL})")
    print("=" * 60)

    # -------------------------------------------------------------------------
    # TEST 1: Retrieve Model Metadata Endpoint (GET /meta)
    # -------------------------------------------------------------------------
    print("\n[TEST 1] Verifying /meta metadata serialization retrieval...")
    try:
        meta_response = requests.get(f"{BASE_URL}/meta", timeout=10)
        print(f"Status Code received: {meta_response.status_code}")
        
        if meta_response.status_code == 200:
            meta_data = meta_response.json()
            print(f" ✅ Active architecture: {meta_data['model_name']}")
            print(f" Target Sequence Length: {meta_data['sequence_length']}")
            print(f" Target Predict Steps:   {meta_data['predict_steps']}")
            print(f" Target Resolution:      {meta_data['input_resolution']}")
            print(f" Active Clip Value:      {meta_data['clip_value']}")
            
            seq_len = meta_data["sequence_length"]
            pred_steps = meta_data["predict_steps"]
            h, w = meta_data["input_resolution"]
        else:
            print(f"❌ Failed Metadata Query: {meta_response.text}")
            return
    except requests.exceptions.ConnectionError:
        print(f"❌ CRITICAL: Could not connect to FastAPI server at {BASE_URL}. Is the container or 'make api-dev' running?")
        return

    # -------------------------------------------------------------------------
    # TEST 2: Successful Model Inference (POST /predict with valid payload)
    # -------------------------------------------------------------------------
    print(f"\n[TEST 2] Generating virtual radar input sequence [{seq_len}, {h}, {w}]...")
    
    synthetic_radar = np.random.uniform(0.0, 30.0, size=(seq_len, h, w)).astype(np.float32)
    synthetic_radar[0, 10:20, 10:20] = -1.0  # Inject missing radar token (-1)
    
    buffer = io.BytesIO()
    np.save(buffer, synthetic_radar)
    buffer.seek(0)

    print("Streaming payload tensor array to POST /predict...")
    start_time = time.time()
    predict_response = requests.post(
        f"{BASE_URL}/predict",
        files={"file": ("synthetic_radar.npy", buffer, "application/octet-stream")},
        timeout=30
    )
    latency = (time.time() - start_time) * 1000
    
    print(f"Status Code received: {predict_response.status_code} (Latency: {latency:.2f}ms)")
    if predict_response.status_code == 200:
        result = predict_response.json()
        expected_shape = [pred_steps, h, w]
        assert result["prediction_shape"] == expected_shape, (
            f"Shape mismatch: expected {expected_shape}, got {result['prediction_shape']}"
        )
        print(f" ✅ Nowcast Matrix Response: Success={result['success']}")
        print(f" Returned prediction shape verified: {result['prediction_shape']}")
    else:
        print(f"❌ Failed Prediction Payload Test: {predict_response.text}")

    # -------------------------------------------------------------------------
    # TEST 3: Client Validation Error Protection (POST /predict with bad shape)
    # -------------------------------------------------------------------------
    print("\n[TEST 3] Testing dimensions protection (Incorrect Sequence Length)...")
    
    bad_shape_radar = np.random.uniform(0.0, 30.0, size=(seq_len + 2, h, w)).astype(np.float32)
    bad_buffer = io.BytesIO()
    np.save(bad_buffer, bad_shape_radar)
    bad_buffer.seek(0)

    bad_predict_response = requests.post(
        f"{BASE_URL}/predict",
        files={"file": ("corrupted_radar.npy", bad_buffer, "application/octet-stream")},
        timeout=10
    )
    print(f"Status Code received: {bad_predict_response.status_code}")
    if bad_predict_response.status_code == 422:
        print(" ✅ Successfully triggered 422 Unprocessable Entity protection!")
        print(f" Server feedback detail: {bad_predict_response.json()['detail']}")
    else:
        print(f"❌ Expected 422, got: {bad_predict_response.status_code}")

    # -------------------------------------------------------------------------
    # TEST 4: Client Request Extension Verification (POST /predict with bad file type)
    # -------------------------------------------------------------------------
    print("\n[TEST 4] Testing file type security boundaries (Uploading .txt payload)...")
    
    fake_file_buffer = io.BytesIO(b"Fake plain text data string payload")
    bad_type_response = requests.post(
        f"{BASE_URL}/predict",
        files={"file": ("text_report.txt", fake_file_buffer, "text/plain")},
        timeout=10
    )
    print(f"Status Code received: {bad_type_response.status_code}")
    if bad_type_response.status_code == 400:
        print(" ✅ Successfully triggered 400 Bad Request extension protection!")
        print(f" Server feedback detail: {bad_type_response.json()['detail']}")
    else:
        print(f"❌ Expected 400, got: {bad_type_response.status_code}")

    print("\n" + "=" * 60)
    print("INTEGRATION TESTING COMPLETION CYCLE TERMINATED SUCCESSFULLY")
    print("=" * 60)

if __name__ == "__main__":
    run_integration_tests()
