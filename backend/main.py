#Fast API imports
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

#python imports
import pickle
import json
import numpy as np
import logging
import time

#my package imports
from fivedreg import data
from fivedreg.neural_net import NeuralNetwork, set_seed

# Configure logging
# Get the root logger and configure it explicitly
root_logger = logging.getLogger()
root_logger.setLevel(logging.INFO)   # Only log info for production
#root_logger.setLevel(logging.DEBUG)  # Enable DEBUG level for performance tracking

# Create formatters
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

# Console handler
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(formatter)

# File handler
file_handler = logging.FileHandler('interpolator.log')
file_handler.setLevel(logging.INFO)
file_handler.setFormatter(formatter)

# Add handlers to root logger
root_logger.addHandler(console_handler)
root_logger.addHandler(file_handler)

logger = logging.getLogger(__name__)

app = FastAPI()

#Initializing variables to persist
app.state.user_data = None
app.state.model_wrapper = None


app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # your Next.js dev URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def hello():
    """
    Returns a message indicating that the service is running.
    """
    return {"message": "Service is running"}


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    """
    Uploads a file and processes the data with data.data_processing.
    Checks that the data has the expected format (5 features + 1 target) with the correct labels (X and y).
    
    Parameters:
        file (UploadFile): The user uploaded file.

    Returns:
        dict: the metadata of the uploaded data.
    """
    start_time = time.time()
    logger.info(f"Upload request received. Filename: {file.filename}")
    content = await file.read()
    try:
        app.state.user_data = data.data_processing(content)
        X, y = app.state.user_data
        
        # Calculate metadata
        metadata = {
            "n_samples": int(X.shape[0]),
            "n_features": int(X.shape[1]),
            "feature_stats": {
                f"feature_{i}": {
                    "mean": float(X[:, i].mean()),
                    "std": float(X[:, i].std()),
                    "min": float(X[:, i].min()),
                    "max": float(X[:, i].max())
                } for i in range(X.shape[1])
            },
            "target_stats": {
                "mean": float(y.mean()),
                "std": float(y.std()),
                "min": float(y.min()),
                "max": float(y.max())
            }
        }
        
        logger.info(f"Data processed successfully. Samples: {metadata['n_samples']}")
        
        elapsed_time = time.time() - start_time
        logger.debug(f"Upload and processing completed in {elapsed_time:.2f}s")
        
        return {
                "message": "File uploaded and data processed succesfully.",
                "metadata": metadata
                }

    except pickle.UnpicklingError:
        logger.exception(f"Invalid pickle file uploaded. Filename: {file.filename}")
        raise HTTPException(status_code=400, detail="Invalid pickle file.")
    except Exception as e:
        logger.exception(f"Upload failed for file '{file.filename}': {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
    

class TrainConfig(BaseModel):
    """
    Configuration for training the model. These values are passed to the NeuralNetwork constructor and they can be configured by the user.

    Parameters:
        validation_size (float): Sets the percentage of the data that is used for validation. Default is 0.2 
        test_size (float): Sets the percentage of the data that is used for testing. Default is 0.05
        layers (list[int]): Sets the number of nodes in each hidden layer. Default is [64, 64]
        lr_init (float): Sets the initial learning rate. Default is 0.005
        max_epochs (int): Sets the maximum number of epochs to train for. Default is 1000
        batch_size (int): Sets the batch size for training. Default is 128
        dropout_rate (float): Sets the dropout rate for the model. Default is 0.0
        l2factor (float): Sets the L2 regularization factor. Default is 0.0001
        max_time (int | None): Sets the maximum time in seconds to train for. Default is 60
        lr_patience (int | None): Sets the patience for learning rate reduction. Default is 50
        lr_decrease (float | None): Sets the factor by which the learning rate is reduced. Default is 0.5
        terminate_patience (int | None): Sets the patience for termination. Default is 150
        seed (int | None): Sets the random seed for reproducibility. Default is 1
    """
    validation_size: float = 0.2
    test_size: float = 0.05
    layers: list[int] = [64, 64]
    lr_init: float = 0.005
    max_epochs: int = 1000
    batch_size: int = 128
    dropout_rate: float = 0.0
    l2factor: float = 0.0001

    max_time: int | None = 60
    lr_patience: int | None = 50
    lr_decrease: float | None = 0.5
    terminate_patience: int | None = 150
    seed: int | None = 1


@app.post("/train")
async def train(config: TrainConfig):
    """
    Trains a model on the uploaded data with the specified architecture and hyperparameter configuration.
    
    Parameters:
        config (TrainConfig): The configuration for training the model.
    
    Returns:
        dict: A dictionary containing the training summary and base64 encoded plots.
    """
    start_time = time.time()
    logger.info(f"Train request received. Config: {config.dict()}")
    if app.state.user_data is None:
        logger.error("Training attempted without data upload")
        raise HTTPException(status_code=400, detail="No data uploaded")
    
    try:
        # Set random seed for reproducibility
        set_seed(config.seed)

        split_data = data.data_split(*app.state.user_data,validation_size=config.validation_size,test_size=config.test_size)
        app.state.model_wrapper = NeuralNetwork(split_data, config.layers, input_dim=5, output_dim=1, lr_init=config.lr_init,lr_patience=config.lr_patience,lr_decrease=config.lr_decrease,dropout_rate=config.dropout_rate,l2factor=config.l2factor)
        app.state.model_wrapper.train_model(max_epochs=config.max_epochs, max_time=config.max_time,batch_size=config.batch_size,terminate_patience=config.terminate_patience)
        
        # Track the test split size used during training
        app.state.model_wrapper.last_trained_test_size = config.test_size
        
        # Generate plots
        plots = app.state.model_wrapper.plot_loss()

        elapsed_time = time.time() - start_time
        logger.info(f"Training completed. Best Val Loss: {app.state.model_wrapper.best_val_loss:.4f}")
        logger.debug(f"Total training request time: {elapsed_time:.2f}s (includes data split + model init + training)")

        # Return training summary along with success message
        return {
            "message": "Model trained successfully",
            "summary": {
                "best_val_loss": float(app.state.model_wrapper.best_val_loss),
                "epochs_trained": int(app.state.model_wrapper.epochs_trained),
                "training_time": int(app.state.model_wrapper.training_time),
                "config": app.state.model_wrapper.config,
                "test_split_size": float(config.test_size)
            },
            "plots": plots
        }

    except Exception as e:
        logger.exception(f"Training failed with config: {config.dict()}. Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict")
async def predict(file: UploadFile = File(None), manual_input: str = Form(None)):
    """
    Makes predictions using the trained model in one of three ways:
        1. Upload a .pkl file containing the data to predict on.
        2. Submit a form field containing a JSON list of 5 floats.
        3. Use the test split from the training data.
    
    Parameters:
        file (UploadFile): The file to upload. Can be a .pkl file or a form field containing a JSON list of 5 floats.
        manual_input (str): A form field containing a JSON list of 5 floats.
    
    Returns:
        dict: A dictionary containing the predictions, source info, and metrics (if applicable).
    """
    start_time = time.time()
    logger.info("Predict request received.")
    if app.state.model_wrapper is None:
        logger.error("Prediction attempted without trained model")
        raise HTTPException(status_code=400, detail="No trained model")
    
    try:
        # Case 1: Manual Input
        if manual_input is not None:
            logger.info(f"Processing manual input: {manual_input}")
            input_list = json.loads(manual_input)
            new_data = np.array([input_list])
            logger.debug(f"Manual input shape: {new_data.shape}")
            predictions = app.state.model_wrapper.predict_Vector(new_data)
            
            elapsed_time = time.time() - start_time
            logger.debug(f"Manual prediction completed in {elapsed_time:.3f}s")
            
            return {
                "predictions": predictions.flatten().tolist(),
                "source": "manual_input"
            }

        # Case 2: Use Test Split (if no file and no manual input)
        if file is None:
            # Validate that model was trained with test data
            last_test_size = getattr(app.state.model_wrapper, 'last_trained_test_size', 0)
            if last_test_size == 0:
                logger.error("Test split prediction requested but model trained with test_size=0")
                raise HTTPException(status_code=400, detail="No test split available. Model was trained with test_size = 0.")
            
            try:
                logger.info("Predicting on test split.")
                predictions, test_loss = app.state.model_wrapper.model_predict()
                # Get the original X test values (unscaled)
                X_test_unscaled = app.state.model_wrapper.scaler_X.inverse_transform(app.state.model_wrapper.X_test)
                # Get the original y test values (unscaled)
                y_test_unscaled = app.state.model_wrapper.scaler_y.inverse_transform(app.state.model_wrapper.y_test)
                
                elapsed_time = time.time() - start_time
                logger.debug(f"Test split prediction completed in {elapsed_time:.3f}s")
                
                return {
                    "predictions": predictions.flatten().tolist(),
                    "x_values": X_test_unscaled.tolist(),
                    "y_actual": y_test_unscaled.flatten().tolist(),
                    "test_loss": float(test_loss.item()),
                    "source": "test_split"
                }
            except ValueError as e:
                if "empty" in str(e).lower():
                    raise HTTPException(status_code=400, detail="Test set is empty. Train with test_size > 0 or provide prediction data.")
                raise
        
        # Case 3: File Upload
        logger.info(f"Processing prediction file: {file.filename}")
        content = await file.read()
        
        # Use data.data_processing to handle pickle loading and dictionary parsing
        processed_data = data.data_processing(content)
        
        # data_processing always returns (X, y) - y is required
        new_data = processed_data[0]
        y_data = processed_data[1]

        # Ensure it is a numpy array
        if not isinstance(new_data, np.ndarray):
            new_data = np.array(new_data)

        # Ensure correct shape (n_samples, n_features)
        if new_data.ndim == 1:
            new_data = new_data.reshape(1, -1)
        
        # Call predict_new for file data
        predictions = app.state.model_wrapper.predict_new(new_data)
        
        # Calculate MSE (y is always present from data_processing)
        if not isinstance(y_data, np.ndarray):
            y_data = np.array(y_data)
        if y_data.ndim == 1:
            y_data = y_data.reshape(-1, 1)
        mse = np.mean((predictions.flatten() - y_data.flatten()) ** 2)
        
        elapsed_time = time.time() - start_time
        logger.debug(f"File prediction completed in {elapsed_time:.3f}s (includes file processing)")
        
        return {
            "predictions": predictions.flatten().tolist(),
            "x_values": new_data.tolist(),
            "y_actual": y_data.flatten().tolist(),
            "test_loss": float(mse),
            "source": "uploaded_data"
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        logger.exception(f"Prediction failed. Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))