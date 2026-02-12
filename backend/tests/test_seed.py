"""
Tests for seed control and reproducibility.
"""
import pytest
import torch
import numpy as np
from fivedreg.neural_net import set_seed, NeuralNetwork
from fivedreg import data


class TestSetSeedFunction:
    """Tests for the set_seed function."""
    
    def test_set_seed_torch_reproducibility(self):
        """Test that set_seed makes torch operations reproducible."""
        set_seed(42)
        result1 = torch.randn(10)
        
        set_seed(42)
        result2 = torch.randn(10)
        
        assert torch.allclose(result1, result2), "Same seed should produce identical torch results"
    
    def test_set_seed_numpy_reproducibility(self):
        """Test that set_seed makes numpy operations reproducible."""
        set_seed(42)
        result1 = np.random.randn(10)
        
        set_seed(42)
        result2 = np.random.randn(10)
        
        assert np.allclose(result1, result2), "Same seed should produce identical numpy results"
    
    def test_set_seed_none_allows_randomness(self):
        """Test that set_seed(None) allows random behavior."""
        set_seed(None)
        result1 = torch.randn(10)
        
        set_seed(None)
        result2 = torch.randn(10)
        
        # Results should be different (very unlikely to be the same)
        assert not torch.allclose(result1, result2), "No seed should produce different results"
    
    def test_different_seeds_different_results(self):
        """Test that different seeds produce different results."""
        set_seed(42)
        result1 = torch.randn(10)
        
        set_seed(123)
        result2 = torch.randn(10)
        
        assert not torch.allclose(result1, result2), "Different seeds should produce different results"


class TestTrainingReproducibility:
    """Tests for training reproducibility with seeds."""
    
    def test_same_seed_same_results(self, synthetic_data_small):
        """Test that training with same seed produces identical results."""
        X, y = synthetic_data_small
        
        # Train model 1 with seed=42
        set_seed(42)
        split_data1 = data.data_split(X, y, validation_size=0.2, test_size=0.2)
        model1 = NeuralNetwork(split_data1, [16, 8], 5, 1, lr_init=0.01)
        model1.train_model(max_epochs=5, batch_size=16, max_time=10)
        loss1 = model1.best_val_loss
        
        # Train model 2 with same seed
        set_seed(42)
        split_data2 = data.data_split(X, y, validation_size=0.2, test_size=0.2)
        model2 = NeuralNetwork(split_data2, [16, 8], 5, 1, lr_init=0.01)
        model2.train_model(max_epochs=5, batch_size=16, max_time=10)
        loss2 = model2.best_val_loss
        
        # Results should be identical
        assert abs(loss1 - loss2) < 1e-6, f"Same seed should produce identical results. Got {loss1} vs {loss2}"
    
    def test_different_seeds_different_results(self, synthetic_data_small):
        """Test that training with different seeds produces different results."""
        X, y = synthetic_data_small
        
        # Train model 1 with seed=42
        set_seed(42)
        split_data1 = data.data_split(X, y, validation_size=0.2, test_size=0.2)
        model1 = NeuralNetwork(split_data1, [16, 8], 5, 1, lr_init=0.01)
        model1.train_model(max_epochs=5, batch_size=16, max_time=10)
        loss1 = model1.best_val_loss
        
        # Train model 2 with different seed
        set_seed(123)
        split_data2 = data.data_split(X, y, validation_size=0.2, test_size=0.2)
        model2 = NeuralNetwork(split_data2, [16, 8], 5, 1, lr_init=0.01)
        model2.train_model(max_epochs=5, batch_size=16, max_time=10)
        loss2 = model2.best_val_loss
        
        # Results should be different (very unlikely to be identical)
        assert abs(loss1 - loss2) > 1e-6, "Different seeds should produce different results"
    
    def test_prediction_reproducibility(self, synthetic_data_small):
        """Test that predictions are reproducible with same seed."""
        X, y = synthetic_data_small
        
        # Train with seed
        set_seed(42)
        split_data = data.data_split(X, y, validation_size=0.2, test_size=0.2)
        model = NeuralNetwork(split_data, [16, 8], 5, 1, lr_init=0.01)
        model.train_model(max_epochs=3, batch_size=16, max_time=10)
        
        # Make predictions twice
        test_vector = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
        pred1 = model.predict_Vector(test_vector)
        pred2 = model.predict_Vector(test_vector)
        
        # Predictions should be identical (deterministic after training)
        assert np.allclose(pred1, pred2), "Predictions should be deterministic"
