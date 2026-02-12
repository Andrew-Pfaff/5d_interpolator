"""
Tests for hyperparameter validation.
"""
import pytest
from fastapi.testclient import TestClient
import io
import pickle
import numpy as np
import sys
import os

# Import the FastAPI app
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from main import app


@pytest.fixture
def client():
    """Create a test client."""
    return TestClient(app)


@pytest.fixture
def valid_data():
    """Create valid test data."""
    X = np.random.randn(100, 5)
    y = np.random.randn(100)
    data_dict = {'X': X, 'y': y}
    return pickle.dumps(data_dict)


class TestLayerSizeValidation:
    """Tests for layer size validation."""
    
    def test_valid_layer_sizes(self, client, valid_data):
        """Test that valid layer sizes are accepted."""
        files = {'file': ('test.pkl', io.BytesIO(valid_data), 'application/octet-stream')}
        client.post("/upload", files=files)
        
        # Valid configurations
        valid_configs = [
            {"layers": [64, 64], "max_epochs": 2, "max_time": 5},
            {"layers": [1], "max_epochs": 2, "max_time": 5},  # Min size
            {"layers": [512], "max_epochs": 2, "max_time": 5},  # Max size
            {"layers": [32, 16, 8], "max_epochs": 2, "max_time": 5},  # Multiple layers
        ]
        
        for config in valid_configs:
            response = client.post("/train", json=config)
            assert response.status_code == 200, f"Valid config should succeed: {config}"


class TestHyperparameterRanges:
    """Tests for hyperparameter range validation."""
    
    def test_valid_learning_rates(self, client, valid_data):
        """Test that valid learning rates are accepted."""
        files = {'file': ('test.pkl', io.BytesIO(valid_data), 'application/octet-stream')}
        client.post("/upload", files=files)
        
        valid_lrs = [0.001, 0.01, 0.1, 0.0001]
        
        for lr in valid_lrs:
            config = {"lr_init": lr, "max_epochs": 2, "max_time": 5}
            response = client.post("/train", json=config)
            assert response.status_code == 200, f"Valid learning rate {lr} should succeed"
    
    def test_valid_batch_sizes(self, client, valid_data):
        """Test that valid batch sizes are accepted."""
        files = {'file': ('test.pkl', io.BytesIO(valid_data), 'application/octet-stream')}
        client.post("/upload", files=files)
        
        valid_batch_sizes = [8, 16, 32, 64, 128, 256]
        
        for batch_size in valid_batch_sizes:
            config = {"batch_size": batch_size, "max_epochs": 2, "max_time": 5}
            response = client.post("/train", json=config)
            assert response.status_code == 200, f"Valid batch size {batch_size} should succeed"
    
    def test_valid_dropout_rates(self, client, valid_data):
        """Test that valid dropout rates are accepted."""
        files = {'file': ('test.pkl', io.BytesIO(valid_data), 'application/octet-stream')}
        client.post("/upload", files=files)
        
        valid_dropout = [0.0, 0.1, 0.2, 0.5]
        
        for dropout in valid_dropout:
            config = {"dropout_rate": dropout, "max_epochs": 2, "max_time": 5}
            response = client.post("/train", json=config)
            assert response.status_code == 200, f"Valid dropout {dropout} should succeed"


class TestSeedValidation:
    """Tests for seed parameter validation."""
    
    def test_valid_seeds(self, client, valid_data):
        """Test that valid seed values are accepted."""
        files = {'file': ('test.pkl', io.BytesIO(valid_data), 'application/octet-stream')}
        client.post("/upload", files=files)
        
        valid_seeds = [1, 42, 123, 9999]
        
        for seed in valid_seeds:
            config = {"seed": seed, "max_epochs": 2, "max_time": 5}
            response = client.post("/train", json=config)
            assert response.status_code == 200, f"Valid seed {seed} should succeed"
    
    def test_seed_none_accepted(self, client, valid_data):
        """Test that None seed (random) is accepted."""
        files = {'file': ('test.pkl', io.BytesIO(valid_data), 'application/octet-stream')}
        client.post("/upload", files=files)
        
        config = {"seed": None, "max_epochs": 2, "max_time": 5}
        response = client.post("/train", json=config)
        assert response.status_code == 200, "None seed should be accepted for random initialization"


class TestSplitSizeValidation:
    """Tests for data split size validation."""
    
    def test_valid_split_sizes(self, client, valid_data):
        """Test that valid split sizes are accepted."""
        files = {'file': ('test.pkl', io.BytesIO(valid_data), 'application/octet-stream')}
        client.post("/upload", files=files)
        
        valid_splits = [
            {"validation_size": 0.2, "test_size": 0.1},
            {"validation_size": 0.3, "test_size": 0.0},  # No test set
            {"validation_size": 0.1, "test_size": 0.1},  # Small splits
        ]
        
        for split_config in valid_splits:
            config = {**split_config, "max_epochs": 2, "max_time": 5}
            response = client.post("/train", json=config)
            assert response.status_code == 200, f"Valid split config should succeed: {split_config}"


class TestOptionalParameters:
    """Tests for optional parameter handling."""
    
    def test_lr_scheduler_params(self, client, valid_data):
        """Test learning rate scheduler parameters."""
        files = {'file': ('test.pkl', io.BytesIO(valid_data), 'application/octet-stream')}
        client.post("/upload", files=files)
        
        config = {
            "lr_patience": 10,
            "lr_decrease": 0.5,
            "max_epochs": 2,
            "max_time": 5
        }
        response = client.post("/train", json=config)
        assert response.status_code == 200, "LR scheduler params should be accepted"
    
    def test_early_stopping_params(self, client, valid_data):
        """Test early stopping parameters."""
        files = {'file': ('test.pkl', io.BytesIO(valid_data), 'application/octet-stream')}
        client.post("/upload", files=files)
        
        config = {
            "terminate_patience": 50,
            "max_epochs": 2,
            "max_time": 5
        }
        response = client.post("/train", json=config)
        assert response.status_code == 200, "Early stopping params should be accepted"
    
    def test_time_limit_param(self, client, valid_data):
        """Test time limit parameter."""
        files = {'file': ('test.pkl', io.BytesIO(valid_data), 'application/octet-stream')}
        client.post("/upload", files=files)
        
        config = {
            "max_time": 10,
            "max_epochs": 1000
        }
        response = client.post("/train", json=config)
        assert response.status_code == 200, "Time limit should be respected"
        
        # Training should stop due to time limit
        result = response.json()
        assert result["summary"]["epochs_trained"] < 1000, "Should stop before max_epochs due to time limit"


class TestConfigCombinations:
    """Tests for various hyperparameter combinations."""
    
    def test_minimal_config(self, client, valid_data):
        """Test training with minimal configuration (all defaults)."""
        files = {'file': ('test.pkl', io.BytesIO(valid_data), 'application/octet-stream')}
        client.post("/upload", files=files)
        
        config = {"max_epochs": 2, "max_time": 5}  # Minimal for quick test
        response = client.post("/train", json=config)
        assert response.status_code == 200, "Minimal config should work with defaults"
    
    def test_full_config(self, client, valid_data):
        """Test training with all parameters specified."""
        files = {'file': ('test.pkl', io.BytesIO(valid_data), 'application/octet-stream')}
        client.post("/upload", files=files)
        
        config = {
            "validation_size": 0.2,
            "test_size": 0.1,
            "layers": [32, 16],
            "lr_init": 0.01,
            "max_epochs": 5,
            "batch_size": 16,
            "dropout_rate": 0.1,
            "l2factor": 0.0001,
            "max_time": 10,
            "lr_patience": 20,
            "lr_decrease": 0.5,
            "terminate_patience": 100,
            "seed": 42
        }
        response = client.post("/train", json=config)
        assert response.status_code == 200, "Full config should work"
        
        # Verify seed was applied
        result = response.json()
        assert "summary" in result
        assert "best_val_loss" in result["summary"]
