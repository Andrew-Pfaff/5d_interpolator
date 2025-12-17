"""
Tests for plot generation functionality.
"""
import pytest
import base64
import io
from PIL import Image
from fivedreg.neural_net import NeuralNetwork
from fivedreg import data


class TestPlotGeneration:
    """Tests for plot_loss() method."""
    
    def test_plot_loss_returns_dict(self, synthetic_data_small):
        """Test that plot_loss returns a dictionary."""
        X, y = synthetic_data_small
        split_data = data.data_split(X, y, validation_size=0.2, test_size=0.2)
        
        model = NeuralNetwork(split_data, [16, 8], 5, 1)
        model.train_model(max_epochs=5, batch_size=16, max_time=10)
        
        plots = model.plot_loss()
        
        assert isinstance(plots, dict), "plot_loss should return a dictionary"
    
    def test_plot_loss_has_required_keys(self, synthetic_data_small):
        """Test that plot_loss returns all required plot types."""
        X, y = synthetic_data_small
        split_data = data.data_split(X, y, validation_size=0.2, test_size=0.2)
        
        model = NeuralNetwork(split_data, [16, 8], 5, 1)
        model.train_model(max_epochs=5, batch_size=16, max_time=10)
        
        plots = model.plot_loss()
        
        required_keys = ['loss_lr', 'loss', 'lr']
        for key in required_keys:
            assert key in plots, f"plot_loss should contain '{key}' plot"
    
    def test_plot_loss_base64_valid(self, synthetic_data_small):
        """Test that plots are valid base64 encoded strings."""
        X, y = synthetic_data_small
        split_data = data.data_split(X, y, validation_size=0.2, test_size=0.2)
        
        model = NeuralNetwork(split_data, [16, 8], 5, 1)
        model.train_model(max_epochs=5, batch_size=16, max_time=10)
        
        plots = model.plot_loss()
        
        for plot_name, plot_data in plots.items():
            # Should be a non-empty string
            assert isinstance(plot_data, str), f"{plot_name} should be a string"
            assert len(plot_data) > 0, f"{plot_name} should not be empty"
            
            # Should be valid base64
            try:
                decoded = base64.b64decode(plot_data)
                assert len(decoded) > 0, f"{plot_name} decoded data should not be empty"
            except Exception as e:
                pytest.fail(f"{plot_name} is not valid base64: {e}")
    
    def test_plot_loss_valid_images(self, synthetic_data_small):
        """Test that base64 strings decode to valid PNG images."""
        X, y = synthetic_data_small
        split_data = data.data_split(X, y, validation_size=0.2, test_size=0.2)
        
        model = NeuralNetwork(split_data, [16, 8], 5, 1)
        model.train_model(max_epochs=5, batch_size=16, max_time=10)
        
        plots = model.plot_loss()
        
        for plot_name, plot_data in plots.items():
            # Decode base64
            img_bytes = base64.b64decode(plot_data)
            
            # Try to open as image
            try:
                img = Image.open(io.BytesIO(img_bytes))
                assert img.format == 'PNG', f"{plot_name} should be PNG format"
                assert img.size[0] > 0 and img.size[1] > 0, f"{plot_name} should have non-zero dimensions"
            except Exception as e:
                pytest.fail(f"{plot_name} is not a valid image: {e}")
    
    def test_plot_loss_different_plots(self, synthetic_data_small):
        """Test that the three plots are actually different from each other."""
        X, y = synthetic_data_small
        split_data = data.data_split(X, y, validation_size=0.2, test_size=0.2)
        
        model = NeuralNetwork(split_data, [16, 8], 5, 1)
        model.train_model(max_epochs=5, batch_size=16, max_time=10)
        
        plots = model.plot_loss()
        
        # All three plots should be different
        assert plots['loss_lr'] != plots['loss'], "loss_lr and loss plots should be different"
        assert plots['loss_lr'] != plots['lr'], "loss_lr and lr plots should be different"
        assert plots['loss'] != plots['lr'], "loss and lr plots should be different"
    
    def test_plot_loss_after_minimal_training(self, synthetic_data_small):
        """Test that plots can be generated even after minimal training."""
        X, y = synthetic_data_small
        split_data = data.data_split(X, y, validation_size=0.2, test_size=0.2)
        
        model = NeuralNetwork(split_data, [16], 5, 1)
        model.train_model(max_epochs=2, batch_size=16, max_time=5)
        
        plots = model.plot_loss()
        
        # Should still generate all plots
        assert len(plots) == 3, "Should generate all 3 plots even after minimal training"
        assert all(len(plot) > 0 for plot in plots.values()), "All plots should have content"
