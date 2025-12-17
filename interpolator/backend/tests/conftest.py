"""
Pytest configuration and shared fixtures for the test suite.
"""
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for testing

import pytest
import pickle
from fastapi.testclient import TestClient
import os
from fivedreg import data


@pytest.fixture
def synthetic_data_small():
    """Generate a small synthetic dataset for quick testing."""
    pkl_bytes = data.create_synthetic_pkl_data(num=100, input_dim=5, output_dim=1)
    return data.data_processing(pkl_bytes)


@pytest.fixture
def synthetic_data_medium():
    """Generate a medium synthetic dataset."""
    pkl_bytes = data.create_synthetic_pkl_data(num=1000, input_dim=5, output_dim=1)
    return data.data_processing(pkl_bytes)


@pytest.fixture
def synthetic_data_large():
    """Generate a large synthetic dataset."""
    pkl_bytes = data.create_synthetic_pkl_data(num=10000, input_dim=5, output_dim=1)
    return data.data_processing(pkl_bytes)


@pytest.fixture
def valid_pkl_file(tmp_path):
    """Create a valid .pkl file with synthetic data."""
    pkl_bytes = data.create_synthetic_pkl_data(num=100, input_dim=5, output_dim=1)
    
    pkl_path = tmp_path / "test_data.pkl"
    with open(pkl_path, 'wb') as f:
        f.write(pkl_bytes)
    
    return pkl_path


@pytest.fixture
def valid_pkl_bytes():
    """Create valid pickle bytes for testing."""
    return data.create_synthetic_pkl_data(num=100, input_dim=5, output_dim=1)


@pytest.fixture
def invalid_pkl_bytes():
    """Create invalid pickle data (missing keys)."""
    import numpy as np
    data_dict = {'wrong_key': np.random.randn(10, 5)}
    return pickle.dumps(data_dict)


@pytest.fixture
def wrong_features_pkl_bytes():
    """Create pickle with wrong number of features."""
    import numpy as np
    data_dict = {
        'X': np.random.randn(100, 3),  # Wrong: 3 features instead of 5
        'y': np.random.randn(100)
    }
    return pickle.dumps(data_dict)


@pytest.fixture
def mismatched_samples_pkl_bytes():
    """Create pickle with mismatched sample counts."""
    import numpy as np
    data_dict = {
        'X': np.random.randn(100, 5),
        'y': np.random.randn(50)  # Wrong: different number of samples
    }
    return pickle.dumps(data_dict)

@pytest.fixture(autouse=True)
def reset_app_state():
    """Reset FastAPI app state before each test."""
    import sys
    # Import main module to access app
    if 'main' in sys.modules:
        from main import app
        app.state.user_data = None
        app.state.model_wrapper = None
    yield


@pytest.fixture(autouse=True)
def cleanup_logs():
    """Clean up log files after each test."""
    yield
    # Clean up any log files created during testing
    if os.path.exists('interpolator.log'):
        try:
            os.remove('interpolator.log')
        except:
            pass

