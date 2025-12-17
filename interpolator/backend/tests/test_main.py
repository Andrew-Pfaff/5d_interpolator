"""
Tests for the FastAPI backend endpoints.
"""
import pytest
import io
import pickle
import numpy as np
from fastapi.testclient import TestClient


# Import the FastAPI app
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from main import app


@pytest.fixture
def client():
    """Create a test client."""
    return TestClient(app)


@pytest.fixture
def valid_pkl_file_content():
    """Create valid pickle file content."""
    X = np.random.randn(100, 5)
    y = np.random.randn(100)
    data_dict = {'X': X, 'y': y}
    return pickle.dumps(data_dict)


class TestHealthEndpoint:
    """Tests for /health endpoint."""
    
    def test_health_check(self, client):
        """Test health endpoint returns 200."""
        response = client.get("/health")
        
        assert response.status_code == 200
        assert "message" in response.json()


class TestUploadEndpoint:
    """Tests for /upload endpoint."""
    
    def test_upload_valid_file(self, client, valid_pkl_file_content):
        """Test uploading a valid pickle file."""
        files = {
            'file': ('test_data.pkl', io.BytesIO(valid_pkl_file_content), 'application/octet-stream')
        }
        
        response = client.post("/upload", files=files)
        
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "metadata" in data
        assert data["metadata"]["n_samples"] == 100
        assert data["metadata"]["n_features"] == 5
    
    def test_upload_invalid_pickle(self, client):
        """Test uploading invalid pickle data."""
        invalid_data = b"not a valid pickle"
        files = {
            'file': ('bad.pkl', io.BytesIO(invalid_data), 'application/octet-stream')
        }
        
        response = client.post("/upload", files=files)
        
        assert response.status_code == 400
        assert "Invalid pickle file" in response.json()["detail"]
    
    def test_upload_missing_keys(self, client):
        """Test uploading pickle with wrong structure."""
        wrong_data = pickle.dumps({'wrong_key': np.random.randn(10, 5)})
        files = {
            'file': ('wrong.pkl', io.BytesIO(wrong_data), 'application/octet-stream')
        }
        
        response = client.post("/upload", files=files)
        
        assert response.status_code == 500
        assert "X" in response.json()["detail"] or "y" in response.json()["detail"]
    
    def test_upload_wrong_features(self, client):
        """Test uploading data with wrong number of features."""
        wrong_features = pickle.dumps({
            'X': np.random.randn(100, 3),  # Wrong: 3 features
            'y': np.random.randn(100)
        })
        files = {
            'file': ('wrong_features.pkl', io.BytesIO(wrong_features), 'application/octet-stream')
        }
        
        response = client.post("/upload", files=files)
        
        assert response.status_code == 500
        assert "5 features" in response.json()["detail"]


class TestTrainEndpoint:
    """Tests for /train endpoint."""
    
    def test_train_without_upload(self, client):
        """Test training without uploading data first."""
        response = client.post("/train", json={})
        
        assert response.status_code == 400
        assert "No data uploaded" in response.json()["detail"]
    
    def test_train_with_default_config(self, client, valid_pkl_file_content):
        """Test training with default configuration."""
        # First upload data
        files = {
            'file': ('test.pkl', io.BytesIO(valid_pkl_file_content), 'application/octet-stream')
        }
        client.post("/upload", files=files)
        
        # Then train
        response = client.post("/train", json={})
        
        assert response.status_code == 200
        assert "Model trained" in response.json()["message"]
    
    def test_train_with_custom_config(self, client, valid_pkl_file_content):
        """Test training with custom hyperparameters."""
        # Upload data
        files = {
            'file': ('test.pkl', io.BytesIO(valid_pkl_file_content), 'application/octet-stream')
        }
        client.post("/upload", files=files)
        
        # Train with custom config
        config = {
            "validation_size": 0.3,
            "test_size": 0.0,
            "layers": [32, 16],
            "lr_init": 0.01,
            "max_epochs": 10,
            "batch_size": 16,
            "dropout_rate": 0.1,
            "l2factor": 0.0001,
            "max_time": 10
        }
        
        response = client.post("/train", json=config)
        
        assert response.status_code == 200
        
        # Verify custom config was actually used
        result = response.json()
        assert result["summary"]["config"]["layers"] == [32, 16], "Custom layers not applied"
        assert result["summary"]["test_split_size"] == 0.0, "Custom test size not applied"


class TestPredictEndpoint:
    """Tests for /predict endpoint."""
    
    def test_predict_without_model(self, client):
        """Test prediction without training a model first."""
        response = client.post("/predict")
        
        assert response.status_code == 400
        assert "No trained model" in response.json()["detail"]
    
    def test_predict_manual_input(self, client, valid_pkl_file_content):
        """Test prediction with manual 5D input."""
        # Upload and train
        files = {'file': ('test.pkl', io.BytesIO(valid_pkl_file_content), 'application/octet-stream')}
        client.post("/upload", files=files)
        
        config = {"max_epochs": 5, "max_time": 10}
        client.post("/train", json=config)
        
        # Predict with manual input
        manual_input = [1.0, 2.0, 3.0, 4.0, 5.0]
        response = client.post(
            "/predict",
            data={"manual_input": str(manual_input).replace("'", '"')}
        )
        
        assert response.status_code == 200
        data = response.json()
        assert "predictions" in data
        assert data["source"] == "manual_input"
        assert len(data["predictions"]) == 1
    
    def test_predict_on_test_split(self, client, valid_pkl_file_content):
        """Test prediction on test split."""
        # Upload and train with test split
        files = {'file': ('test.pkl', io.BytesIO(valid_pkl_file_content), 'application/octet-stream')}
        client.post("/upload", files=files)
        
        config = {"test_size": 0.2, "max_epochs": 5, "max_time": 10}
        client.post("/train", json=config)
        
        # Predict on test split (no file or manual input)
        response = client.post("/predict")
        
        assert response.status_code == 200
        data = response.json()
        assert "predictions" in data
        assert "test_loss" in data
        assert data["source"] == "test_split"
    
    def test_predict_with_new_file(self, client, valid_pkl_file_content):
        """Test prediction with uploaded file."""
        # Upload and train
        files = {'file': ('test.pkl', io.BytesIO(valid_pkl_file_content), 'application/octet-stream')}
        client.post("/upload", files=files)
        
        config = {"max_epochs": 5, "max_time": 10}
        client.post("/train", json=config)
        
        # Create new prediction data
        new_X = np.random.randn(10, 5)
        new_y = np.random.randn(10)
        new_data = pickle.dumps({'X': new_X, 'y': new_y})
        
        # Predict with new file
        files = {'file': ('new_data.pkl', io.BytesIO(new_data), 'application/octet-stream')}
        response = client.post("/predict", files=files)
        
        assert response.status_code == 200
        data = response.json()
        assert "predictions" in data
        assert data["source"] == "uploaded_data"
        assert len(data["predictions"]) == 10


class TestWorkflow:
    """Integration tests for complete workflow."""
    
    def test_full_workflow(self, client, valid_pkl_file_content):
        """Test complete upload -> train -> predict workflow."""
        # 1. Health check
        health = client.get("/health")
        assert health.status_code == 200
        
        # 2. Upload data
        files = {'file': ('test.pkl', io.BytesIO(valid_pkl_file_content), 'application/octet-stream')}
        upload = client.post("/upload", files=files)
        assert upload.status_code == 200
        
        # 3. Train model
        config = {"max_epochs": 5, "max_time": 10, "test_size": 0.2}
        train = client.post("/train", json=config)
        assert train.status_code == 200
        
        # 4. Make predictions
        predict = client.post("/predict")
        assert predict.status_code == 200
        assert len(predict.json()["predictions"]) > 0
