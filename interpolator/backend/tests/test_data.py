"""
Tests for the data processing module.
"""
import pytest
import numpy as np
import pickle
from fivedreg import data


class TestDataProcessing:
    """Tests for data_processing function."""
    
    def test_valid_data_processing(self, valid_pkl_bytes):
        """Test processing of valid pickle data."""
        X, y = data.data_processing(valid_pkl_bytes)
        
        assert X.shape[1] == 5, "Should have 5 features"
        assert X.shape[0] == y.shape[0], "X and y should have same number of samples"
    
    def test_missing_x_key(self):
        """Test error when 'X' key is missing."""
        invalid_data = pickle.dumps({'y': np.random.randn(10)})
        
        with pytest.raises(ValueError, match="must contain 'X' and 'y' keys"):
            data.data_processing(invalid_data)
    
    def test_missing_y_key(self):
        """Test error when 'y' key is missing."""
        invalid_data = pickle.dumps({'X': np.random.randn(10, 5)})
        
        with pytest.raises(ValueError, match="must contain 'X' and 'y' keys"):
            data.data_processing(invalid_data)
    
    def test_wrong_feature_dimension(self, wrong_features_pkl_bytes):
        """Test error when input has wrong number of features."""
        with pytest.raises(ValueError, match="must have 5 features"):
            data.data_processing(wrong_features_pkl_bytes)
    
    def test_wrong_target_dimension(self):
        """Test error when target has wrong dimensions."""
        invalid_data = pickle.dumps({
            'X': np.random.randn(100, 5),
            'y': np.random.randn(100, 3)  # Wrong: multiple outputs
        })
        
        with pytest.raises(ValueError, match="must have 1 target"):
            data.data_processing(invalid_data)
    
    def test_mismatched_samples(self, mismatched_samples_pkl_bytes):
        """Test error when X and y have different sample counts."""
        with pytest.raises(ValueError, match="must have the same number of samples"):
            data.data_processing(mismatched_samples_pkl_bytes)
    
    def test_1d_target_accepted(self):
        """Test that 1D target arrays are accepted."""
        valid_data = pickle.dumps({
            'X': np.random.randn(100, 5),
            'y': np.random.randn(100)  # 1D is valid
        })
        
        X, y = data.data_processing(valid_data)
        assert y.shape[0] == 100
    
    def test_2d_single_target_accepted(self):
        """Test that (N, 1) shaped targets are accepted."""
        valid_data = pickle.dumps({
            'X': np.random.randn(100, 5),
            'y': np.random.randn(100, 1)  # (N, 1) is valid
        })
        
        X, y = data.data_processing(valid_data)
        assert y.shape[0] == 100


class TestDataSplit:
    """Tests for data_split function."""
    
    def test_default_split(self, synthetic_data_small):
        """Test default 60/20/20 split."""
        X, y = synthetic_data_small
        
        X_train, X_val, X_test, y_train, y_val, y_test = data.data_split(X, y)
        
        total_samples = X.shape[0]
        
        # Check approximate split ratios (allow for rounding)
        assert abs(X_train.shape[0] / total_samples - 0.6) < 0.05
        assert abs(X_val.shape[0] / total_samples - 0.2) < 0.05
        assert abs(X_test.shape[0] / total_samples - 0.2) < 0.05
        
        # Check all samples accounted for
        assert X_train.shape[0] + X_val.shape[0] + X_test.shape[0] == total_samples
    
    def test_custom_split_ratios(self, synthetic_data_small):
        """Test custom split ratios."""
        X, y = synthetic_data_small
        
        X_train, X_val, X_test, y_train, y_val, y_test = data.data_split(
            X, y, validation_size=0.3, test_size=0.1
        )
        
        total_samples = X.shape[0]
        
        # Train should be 60% (1 - 0.3 - 0.1)
        assert abs(X_train.shape[0] / total_samples - 0.6) < 0.05
        assert abs(X_val.shape[0] / total_samples - 0.3) < 0.05
        assert abs(X_test.shape[0] / total_samples - 0.1) < 0.05
    
    def test_no_test_split(self, synthetic_data_small):
        """Test with test_size=0."""
        X, y = synthetic_data_small
        
        X_train, X_val, X_test, y_train, y_val, y_test = data.data_split(
            X, y, validation_size=0.2, test_size=0.0
        )
        
        # Test set should be empty
        assert X_test.shape[0] == 0
        assert y_test.shape[0] == 0
        
        # Train + val should equal total
        assert X_train.shape[0] + X_val.shape[0] == X.shape[0]
    
    def test_invalid_split_sum_too_large(self, synthetic_data_small):
        """Test error when validation + test >= 1."""
        X, y = synthetic_data_small
        
        with pytest.raises(ValueError, match="Sum of validation_size and test_size must be less than 1"):
            data.data_split(X, y, validation_size=0.6, test_size=0.5)
    
    def test_invalid_negative_split(self, synthetic_data_small):
        """Test error when split ratios are negative."""
        X, y = synthetic_data_small
        
        with pytest.raises(ValueError, match="must be non-negative"):
            data.data_split(X, y, validation_size=-0.1, test_size=0.2)
    
    def test_shape_preservation(self, synthetic_data_small):
        """Test that feature dimensions are preserved in splits."""
        X, y = synthetic_data_small
        
        X_train, X_val, X_test, y_train, y_val, y_test = data.data_split(X, y)
        
        assert X_train.shape[1] == 5
        assert X_val.shape[1] == 5
        assert X_test.shape[1] == 5
    
    def test_y_target_pairing(self, synthetic_data_small):
        """Test that X and y splits have matching sample counts."""
        X, y = synthetic_data_small
        
        X_train, X_val, X_test, y_train, y_val, y_test = data.data_split(X, y)
        
        assert X_train.shape[0] == y_train.shape[0]
        assert X_val.shape[0] == y_val.shape[0]
        assert X_test.shape[0] == y_test.shape[0]


class TestStandardizeData:
    """Tests for the standardize_data function."""
    
    def test_standardize_data_returns_correct_structure(self):
        """Test that standardize_data returns 8 items (6 arrays + 2 scalers)."""
        X = np.random.randn(100, 5)
        y = np.random.randn(100)
        split_data = data.data_split(X, y, validation_size=0.2, test_size=0.2)
        
        result = data.standardize_data(split_data)
        
        assert len(result) == 8, "Should return 8 items: X_train, X_val, X_test, y_train, y_val, y_test, scaler_X, scaler_y"
    
    def test_standardize_data_x_normalized(self):
        """Test that X data is standardized (mean~0, std~1)."""
        X = np.random.randn(100, 5)
        y = np.random.randn(100)
        split_data = data.data_split(X, y, validation_size=0.2, test_size=0.2)
        
        X_train, X_val, X_test, y_train, y_val, y_test, scaler_X, scaler_y = data.standardize_data(split_data)
        
        # Check train set normalization
        assert abs(X_train.mean()) < 0.1, "X_train mean should be close to 0"
        assert abs(X_train.std() - 1.0) < 0.3, "X_train std should be close to 1"
    
    def test_standardize_data_returns_scalers(self):
        """Test that scalers are returned and are correct type."""
        from sklearn.preprocessing import StandardScaler
        
        X = np.random.randn(100, 5)
        y = np.random.randn(100)
        split_data = data.data_split(X, y, validation_size=0.2, test_size=0.2)
        
        X_train, X_val, X_test, y_train, y_val, y_test, scaler_X, scaler_y = data.standardize_data(split_data)
        
        assert isinstance(scaler_X, StandardScaler), "scaler_X should be a StandardScaler"
        assert isinstance(scaler_y, StandardScaler), "scaler_y should be a StandardScaler"
    
    def test_standardize_data_with_empty_test_set(self):
        """Test standardization when test set is empty."""
        X = np.random.randn(100, 5)
        y = np.random.randn(100)
        split_data = data.data_split(X, y, validation_size=0.2, test_size=0.0)
        
        X_train, X_val, X_test, y_train, y_val, y_test, scaler_X, scaler_y = data.standardize_data(split_data)
        
        # Test sets should be empty
        assert X_test.shape[0] == 0, "X_test should be empty"
        assert y_test.shape[0] == 0, "y_test should be empty"
        
        # Train and val should still be standardized
        assert abs(X_train.mean()) < 0.1, "X_train should still be standardized"

