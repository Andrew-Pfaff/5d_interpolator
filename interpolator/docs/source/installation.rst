Installation
============

This guide covers the setup and installation of the Interpolator project.

Prerequisites
-------------

- Python 3.12
- Node.js 24.11
- Docker

Setting up the Environment
--------------------------

1. **Clone the repository:**

   .. code-block:: bash

      git clone https://github.com/Andrew-Pfaff/interpolator
      cd interpolator

2. **Create and activate a virtual environment:**

   .. code-block:: bash

      python3.12 -m venv c1_venv
      source c1_venv/bin/activate

3. **Install the backend:**

   Navigate to the backend directory and install the package in editable mode.

   .. code-block:: bash

      cd backend
      pip install -e .

4. **Install frontend dependencies:**

   Navigate to the frontend directory and install Node modules.

   .. code-block:: bash

      cd ../frontend
      npm install

Using Docker
------------

To run the full application stack using Docker Compose:

.. code-block:: bash

   docker-compose up --build

The application will be available at:
- Frontend: http://localhost:3000
- Backend API: http://localhost:8000
