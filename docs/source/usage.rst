Usage
=====

This section describes how to use the Interpolator system for training and prediction.

Command Line Interface
----------------------

You can interact with the backend directly using the provided scripts.

Training a Model
^^^^^^^^^^^^^^^^

To train a model using the Python API:

.. code-block:: python

   from fivedreg.data import data
   from fivedreg import neural_net

   # Load data
   data = data.data_processing('path/to/dataset.pkl')
   split_data = data.data_split(*data,validation_size=0.2,test_size=0.05)

   # Initialize and train
   model = neural_net.NeuralNetwork(split_data, layers=[64, 32, 16], input_dim=5, output_dim=1)
   model.train_model(max_epochs=100)

Predictions
^^^^^^^^^^^

To make predictions:

.. code-block:: python

   import numpy as np
   
   # Test split prediction
   predictions = model.model_predict()
   print(f"Test split predictions: {predictions}")
   
   # Single vector prediction
   input_vector = np.array([[0.1, 0.2, 0.3, 0.4, 0.5]])
   prediction = model.predict_Vector(input_vector)
   print(f"Single vector prediction: {prediction}")

   # Predict on new data 
   new_data = data.load_dataset('path/to/new_dataset.pkl')
   predictions = model.predict_new(new_data)
   print(f"New data predictions: {predictions}")

Web Interface
-------------

The Next.js frontend provides a user-friendly interface.

1. Go to `/upload` to upload your `.pkl` dataset.

2. Go to `/train` to configure data split and hyperparameters and start the training process.

3. Go to `/predict` to manually enter 5-dimensional input vectors, predict the output for the test split, or upload a `.pkl` file and see the model's output in real-time.
