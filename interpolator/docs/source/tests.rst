Test Suite
==========

The interpolator project includes a comprehensive test suite covering all backend components.

Test Coverage
-------------

The test suite includes **72 unit tests** organized into the following categories:

- **Data Processing** (19 tests) - Validates data loading, splitting, and standardization
- **Neural Network** (15 tests) - Tests model architecture, training, and prediction
- **FastAPI Endpoints** (12 tests) - Verifies REST API functionality
- **Hyperparameters** (12 tests) - Validates configuration and parameter handling
- **Plotting** (6 tests) - Tests visualization generation
- **Reproducibility** (7 tests) - Ensures deterministic behavior with seeds
- **Integration** (1 test) - End-to-end workflow validation

Running Tests
-------------

Local Environment (with venv)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   # Run all tests
   ./scripts/run-test-suite-venv.sh
   
   # Or directly with pytest
   cd backend
   python -m pytest -v

Docker Environment
~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   # Run tests in Docker container
   docker-compose exec backend /app/scripts/run-test-suite-docker.sh
   
   # Or directly
   docker-compose exec backend python -m pytest -v

Test Modules Reference
----------------------

tests.conftest module
~~~~~~~~~~~~~~~~~~~~~

.. automodule:: tests.conftest
   :members:
   :undoc-members:
   :show-inheritance:

tests.test_data module
~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: tests.test_data
   :members:
   :undoc-members:
   :show-inheritance:

tests.test_hyperparameters module
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: tests.test_hyperparameters
   :members:
   :undoc-members:
   :show-inheritance:

tests.test_main module
~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: tests.test_main
   :members:
   :undoc-members:
   :show-inheritance:

tests.test_neural_net module
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: tests.test_neural_net
   :members:
   :undoc-members:
   :show-inheritance:

tests.test_plots module
~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: tests.test_plots
   :members:
   :undoc-members:
   :show-inheritance:

tests.test_seed module
~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: tests.test_seed
   :members:
   :undoc-members:
   :show-inheritance:
