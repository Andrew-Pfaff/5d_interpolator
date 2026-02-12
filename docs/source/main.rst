FAST API Backend
================

The Interpolator backend provides a FastAPI-based interface for the frontend application.

Base URL
--------
The default address is ``http://localhost:8000``.

Endpoints
---------

GET /health
~~~~~~~~~~~
Health check endpoint to verify the service is running.

**Response:**
    - ``200 OK``: JSON object ``{"message": "Service is running"}``.

POST /upload
~~~~~~~~~~~~
Upload a 5-dimensional dataset in ``.pkl`` format.

**Request:**
    - ``file``: The pickle file containing the dataset (dictionary with keys ``X`` and ``y``).

**Response:**
    - ``200 OK``: JSON object containing success message and dataset metadata (sample count, feature statistics).
    - ``400 Bad Request``: If the file is invalid or malformed.

POST /train
~~~~~~~~~~~
Train a neural network model on the uploaded dataset.

**Request Body (JSON):**
    - ``validation_size`` (float, default=0.2): Fraction of data for validation.
    - ``test_size`` (float, default=0.05): Fraction of data for testing.
    - ``layers`` (list[int], default=[64, 64]): Hidden layer architecture.
    - ``lr_init`` (float, default=0.005): Initial learning rate.
    - ``max_epochs`` (int, default=1000): Maximum training epochs.
    - ``batch_size`` (int, default=128): Batch size.
    - ``dropout_rate`` (float, default=0.0): Dropout probability.
    - ``l2factor`` (float, default=0.0001): L2 regularization factor.
    - ``max_time`` (int): Maximum training time in seconds.
    - ``seed`` (int): Random seed.

**Response:**
    - ``200 OK``: JSON object with training summary (best loss, epochs, time) and base64 encoded plots.
    - ``400 Bad Request``: If no data has been uploaded.

POST /predict
~~~~~~~~~~~~~
Make predictions using the trained model.

**Request:**
    Can accept one of the following:
    
    1. **Manual Input:** Form field ``manual_input`` containing a JSON list of 5 floats (e.g., ``[0.1, 0.2, 0.3, 0.4, 0.5]``).
    2. **Test Split:** No arguments (requires model trained with ``test_size > 0``).
    3. **File Upload:** ``file`` parameter with a ``.pkl`` file.

**Response:**
    - ``200 OK``: JSON object containing predictions, source info, and metrics (if applicable).
    - ``400 Bad Request``: If model is not trained or input is invalid.

Swagger UI
----------
Interactive documentation is available at ``http://localhost:8000/docs``.

Main Module Reference
---------------------

.. automodule:: main
   :members:
   :show-inheritance:
   :undoc-members:
   :exclude-members: model_config
