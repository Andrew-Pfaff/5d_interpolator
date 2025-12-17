import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np
import logging

logger = logging.getLogger(__name__)

def data_processing(file_data):
    """
    Processes .pkl data to extract features and targets.
    Expects feature data of shape (N,5) and key 'X' as well as target data of shape (N,) or (N,1) with key 'y'.

    Parameters: 
        file_data (bytes): Binary data from .pkl file.

    Returns:
        tuple: A tuple containing:
            -input_data: feature data.
            -output_data: target data.
    """
    logger.info("Starting data processing")
    
    loaded_data = pickle.loads(file_data)
    try:
        input_data = loaded_data['X']
        output_data = loaded_data['y']
        logger.debug(f"Data loaded. X shape: {input_data.shape}, y shape: {output_data.shape}")
    except KeyError as e:
        logger.error(f"Missing required key in data: {e}")
        raise ValueError("The data must contain 'X' and 'y' keys.")

    if input_data.shape[1] != 5:
        logger.error(f"Invalid feature count: {input_data.shape[1]}, expected 5")
        raise ValueError("The input data must have 5 features.")

    if output_data.ndim != 1:
        if output_data.shape[1] != 1:
            logger.error(f"Invalid target dimensions: {output_data.shape}")
            raise ValueError("The output data must have 1 target.")

    if output_data.shape[0] != input_data.shape[0]:
        logger.error(f"Sample count mismatch: X has {input_data.shape[0]}, y has {output_data.shape[0]}")
        raise ValueError("The input and output data must have the same number of samples.")

    logger.info(f"Data processing complete. Samples: {input_data.shape[0]}, Features: {input_data.shape[1]}")
    return input_data, output_data


def data_split(input_data, output_data, validation_size=0.2, test_size=0.2):
    """
    Splits data into training, validation, and test sets. User can pass arguments to define the split rates but it defaults to a 60/20/20 split.

    Parameters:
        input_data (numpy.ndarray): The feature data (X).
        output_data (numpy.ndarray): The target data (y).
        validation_size (float): Proportion of the dataset to include in the validation split.
        test_size (float): Proportion of the dataset to include in the test split.

    Returns:
        tuple: A tuple containing:
            - X_train, X_val, X_test: Split feature data.
            - y_train, y_val, y_test: Split target data.
    """   
    logger.info(f"Splitting data: validation={validation_size:.0%}, test={test_size:.0%}")
    
    if (validation_size + test_size) >= 1:
        logger.error(f"Invalid split sizes: validation={validation_size}, test={test_size}")
        raise ValueError("Sum of validation_size and test_size must be less than 1")
    if validation_size < 0 or test_size < 0:
        logger.error(f"Negative split sizes: validation={validation_size}, test={test_size}")
        raise ValueError("validation_size and test_size must be non-negative")

    if test_size > 0:
        X_remaining, X_test, y_remaining, y_test = train_test_split(
            input_data, output_data, test_size=test_size
        )
    else:
        X_test = input_data[:0]
        y_test = output_data[:0]
        X_remaining, y_remaining = input_data, output_data
    
    val_adj_size = validation_size / (1 - test_size)

    X_train, X_val, y_train, y_val = train_test_split(
        X_remaining, y_remaining, test_size=val_adj_size
    )
    
    logger.info(f"Data split complete. Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")
    return X_train, X_val, X_test, y_train, y_val, y_test


def standardize_data(split_data):
    """
    Standardize feature and target data using StandardScaler.
    Fits scalers on training data and transforms train/val/test sets.

    Parameters:
        split_data (tuple): Tuple containing (X_train, X_val, X_test, y_train, y_val, y_test)

    Returns:
        tuple: A tuple containing:
            - X_train, X_val, X_test: Standardized feature data (numpy.ndarray)
            - y_train, y_val, y_test: Standardized target data (numpy.ndarray)
            - scaler_X: Fitted StandardScaler for features
            - scaler_y: Fitted StandardScaler for targets
    """
    logger.info("Starting data standardization")
    
    X_train, X_val, X_test, y_train, y_val, y_test = split_data
    
    # Standardize X (features)
    scaler_X = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_val_scaled = scaler_X.transform(X_val)
    
    # Handle empty test set  
    if X_test.shape[0] > 0:
        X_test_scaled = scaler_X.transform(X_test)
    else:
        X_test_scaled = X_test
    
    # Standardize y (targets)
    scaler_y = StandardScaler()
    
    # Ensure y is 2D for StandardScaler
    if y_train.ndim == 1:
        y_train = y_train.reshape(-1, 1)
    if y_val.ndim == 1:
        y_val = y_val.reshape(-1, 1)
    if y_test.ndim == 1:
        y_test = y_test.reshape(-1, 1)
    
    y_train_scaled = scaler_y.fit_transform(y_train)
    y_val_scaled = scaler_y.transform(y_val)
    
    # Handle empty test set
    if y_test.shape[0] > 0:
        y_test_scaled = scaler_y.transform(y_test)
    else:
        y_test_scaled = y_test
    
    logger.info("Data standardization complete")
    logger.debug(f"X_train mean: {X_train_scaled.mean():.4f}, std: {X_train_scaled.std():.4f}")
    logger.debug(f"y_train mean: {y_train_scaled.mean():.4f}, std: {y_train_scaled.std():.4f}")
    
    return X_train_scaled, X_val_scaled, X_test_scaled, y_train_scaled, y_val_scaled, y_test_scaled, scaler_X, scaler_y


def create_synthetic_pkl_data(num, input_dim, output_dim,seed=1):
    """
    Create synthetic dataset for testing purposes.
    
    Parameters:
        num (int): Number of samples to generate.
        input_dim (int): Number of input features.
        output_dim (int): Number of output targets.
    
    Returns:
        bytes: Pickled data dictionary with 'X' and 'y' keys.
    """
    np.random.seed(seed)  # For reproducibility
    
    X = np.random.randn(num, input_dim)
    # Create y as a simple linear combination plus noise
    y = np.sum(X, axis=1) + np.random.randn(num) * 0.1
    
    if output_dim == 1 and y.ndim == 1:
        # Keep as 1D array
        pass
    else:
        y = y.reshape(-1, output_dim)
    
    data_dict = {'X': X, 'y': y}
    
    return pickle.dumps(data_dict)