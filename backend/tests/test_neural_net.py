"""
Tests for the neural network module.
"""
import pytest
import numpy as np
import torch
from fivedreg.neural_net import DefineNeuralNetwork, NeuralNetwork
from fivedreg.data import data_split


class TestDefineNeuralNetwork:
    """Tests for the DefineNeuralNetwork class."""
    
    def test_initialization_simple(self):
        """Test basic network initialization."""
        model = DefineNeuralNetwork(
            layers=[64, 32],
            input_size=5,
            output_size=1,
            dropout_rate=0.2
        )
        
        assert len(model.hidden_layers) == 2
        assert model.hidden_layers[0].in_features == 5
        assert model.hidden_layers[0].out_features == 64
        assert model.hidden_layers[1].in_features == 64
        assert model.hidden_layers[1].out_features == 32
    
    def test_initialization_single_layer(self):
        """Test network with single hidden layer."""
        model = DefineNeuralNetwork(
            layers=[128],
            input_size=5,
            output_size=1
        )
        
        assert len(model.hidden_layers) == 1
        assert model.hidden_layers[0].out_features == 128
    
    def test_initialization_deep_network(self):
        """Test deep network with many layers."""
        model = DefineNeuralNetwork(
            layers=[64, 32, 16, 8],
            input_size=5,
            output_size=1
        )
        
        assert len(model.hidden_layers) == 4
    
    def test_forward_pass_output_shape(self):
        """Test that forward pass produces correct output shape."""
        model = DefineNeuralNetwork(
            layers=[64, 32],
            input_size=5,
            output_size=1
        )
        
        batch_size = 10
        x = torch.randn(batch_size, 5)
        output = model(x)
        
        assert output.shape == (batch_size, 1)
    
    def test_dropout_in_training_mode(self):
        """Test that dropout is active in training mode."""
        model = DefineNeuralNetwork(
            layers=[64],
            input_size=5,
            output_size=1,
            dropout_rate=0.5
        )
        
        model.train()
        x = torch.randn(100, 5)
        
        # Run multiple times - with dropout, outputs should differ
        output1 = model(x)
        output2 = model(x)
        
        # With high dropout, outputs should not be identical
        assert not torch.allclose(output1, output2)
    
    def test_dropout_in_eval_mode(self):
        """Test that dropout is disabled in eval mode."""
        model = DefineNeuralNetwork(
            layers=[64],
            input_size=5,
            output_size=1,
            dropout_rate=0.5
        )
        
        model.eval()
        x = torch.randn(100, 5)
        
        # In eval mode, outputs should be deterministic
        output1 = model(x)
        output2 = model(x)
        
        assert torch.allclose(output1, output2)


class TestNeuralNetwork:
    """Tests for the NeuralNetwork wrapper class."""
    
    def test_initialization(self, synthetic_data_small):
        """Test NeuralNetwork initialization and data scaling."""
        X, y = synthetic_data_small
        split_data = data_split(X, y)
        
        model = NeuralNetwork(
            split_data,
            layers=[16, 8],
            input_dim=5,
            output_dim=1
        )
        
        # Check that scalers were fitted
        assert model.scaler_X is not None
        assert model.scaler_y is not None
        
        # Check that data was scaled
        assert model.X_train.mean() < 0.1  # Approximately zero mean
        assert abs(model.X_train.std() - 1.0) < 0.3  # Approximately unit variance
    
    def test_train_model_basic(self, synthetic_data_small):
        """Test that training runs without errors."""
        X, y = synthetic_data_small
        split_data = data_split(X, y, validation_size=0.2, test_size=0.2)
        
        model = NeuralNetwork(
            split_data,
            layers=[16, 8],
            input_dim=5,
            output_dim=1
        )
        
        # Quick training
        trained_model = model.train_model(max_epochs=5, batch_size=16, max_time=10)
        
        assert trained_model is not None
    
    def test_train_model_improves_loss(self, synthetic_data_small):
        """Test that training actually improves the model."""
        X, y = synthetic_data_small
        split_data = data_split(X, y, validation_size=0.2, test_size=0.2)
        
        model = NeuralNetwork(
            split_data,
            layers=[32, 16],
            input_dim=5,
            output_dim=1,
            lr_init=0.01
        )
        
        # Get initial predictions
        X_train_tensor = torch.from_numpy(model.X_train).float()
        y_train_tensor = torch.from_numpy(model.y_train).float()
        
        model.model.eval()
        with torch.no_grad():
            initial_preds = model.model(X_train_tensor)
            initial_loss = torch.nn.functional.mse_loss(initial_preds, y_train_tensor)
        
        # Train
        model.train_model(max_epochs=50, batch_size=16, max_time=30)
        
        # Get final predictions
        model.model.eval()
        with torch.no_grad():
            final_preds = model.model(X_train_tensor)
            final_loss = torch.nn.functional.mse_loss(final_preds, y_train_tensor)
        
        # Loss should decrease
        assert final_loss < initial_loss
    
    def test_model_predict(self, synthetic_data_small):
        """Test prediction on test set."""
        X, y = synthetic_data_small
        split_data = data_split(X, y, validation_size=0.2, test_size=0.2)
        
        model = NeuralNetwork(
            split_data,
            layers=[16, 8],
            input_dim=5,
            output_dim=1
        )
        
        model.train_model(max_epochs=5, batch_size=16, max_time=10)
        
        predictions, test_loss = model.model_predict()
        
        # Check output shapes
        assert predictions.shape[0] == model.X_test.shape[0]
        assert test_loss is not None
    
    def test_predict_new(self, synthetic_data_small):
        """Test prediction on new data."""
        X, y = synthetic_data_small
        split_data = data_split(X, y, validation_size=0.2, test_size=0.2)
        
        model = NeuralNetwork(
            split_data,
            layers=[16, 8],
            input_dim=5,
            output_dim=1
        )
        
        model.train_model(max_epochs=5, batch_size=16, max_time=10)
        
        # Create new data
        new_X = np.random.randn(10, 5)
        predictions = model.predict_new(new_X)
        
        assert predictions.shape[0] == 10
        assert predictions.shape[1] == 1
    
    def test_predict_vector(self, synthetic_data_small):
        """Test prediction on single vector."""
        X, y = synthetic_data_small
        split_data = data_split(X, y, validation_size=0.2, test_size=0.2)
        
        model = NeuralNetwork(
            split_data,
            layers=[16, 8],
            input_dim=5,
            output_dim=1
        )
        
        model.train_model(max_epochs=5, batch_size=16, max_time=10)
        
        # Single vector
        vector = np.random.randn(1, 5)
        prediction = model.predict_Vector(vector)
        
        assert prediction.shape == (1, 1)
    
    def test_early_stopping(self, synthetic_data_small):
        """Test that early stopping works."""
        X, y = synthetic_data_small
        split_data = data_split(X, y, validation_size=0.2, test_size=0.2)
        
        model = NeuralNetwork(
            split_data,
            layers=[16, 8],
            input_dim=5,
            output_dim=1
        )
        
        # Train with very short patience
        model.train_model(max_epochs=1000, terminate_patience=5, max_time=60)
        
        # Should stop well before 1000 epochs due to early stopping
        assert model.epochs_trained < 1000, f"Early stopping failed, ran for {model.epochs_trained} epochs"
    
    def test_time_limit(self, synthetic_data_small):
        """Test that time limit is respected."""
        X, y = synthetic_data_small
        split_data = data_split(X, y, validation_size=0.2, test_size=0.2)
        
        model = NeuralNetwork(
            split_data,
            layers=[16, 8],
            input_dim=5,
            output_dim=1
        )
        
        import time
        start = time.time()
        
        # Set very short time limit
        model.train_model(max_epochs=10000, max_time=2)
        
        elapsed = time.time() - start
        
        # Should stop within time limit (with some overhead)
        assert elapsed < 5
    
    def test_learning_rate_scheduling(self, synthetic_data_medium):
        """Test that learning rate scheduler is working."""
        X, y = synthetic_data_medium
        split_data = data_split(X, y, validation_size=0.2, test_size=0.2)
        
        model = NeuralNetwork(
            split_data,
            layers=[32, 16],
            input_dim=5,
            output_dim=1,
            lr_init=0.1,
            lr_patience=5,
            lr_decrease=0.5
        )
        
        # Scheduler should be configured
        assert model.scheduler is not None
        
        # Train for a bit
        model.train_model(max_epochs=20, batch_size=32, max_time=30)
        
        # Can't easily test if LR actually decreased without logging,
        # but we can verify the scheduler exists and training completes
