### Andrew Pfaff
# C1 Research Computing Coursework
---
## Prerequisites
- Python 3.12
- Node.js 24.11
- Docker
---
## Setup Instructions
* Retrieve the project *
```bash
git clone https://gitlab.developers.cam.ac.uk/phy/data-intensive-science-mphil/assessments/c1_coursework/anp50
cd anp50
```

### Docker Instructions
*Building and starting Docker container:*
```bash
./interpolator/scripts/docker-start.sh
```

*Building docs:*
```bash
chmod 777 /anp50/interpolator/docs
docker-compose run --rm backend /app/scripts/build_docs-docker.sh
```

*Running tests:*
```bash
docker-compose run --rm backend /app/scripts/run-test-suite-docker.sh
```

*Viewing docker logs:*  
```bash
./interpolator/scripts/docker-logs.sh
```

*Stopping docker:* 
```bash
./interpolator/scripts/docker-stop.sh
```

See DOCKER.md for more information. 

### Local Use Instructions
*Setup virtual environment
```bash
python3.12 -m venv c1_venv
source c1_venv/bin/activate
```

*Install package*
```bash
cd interpolator/backend
pip install -e .
```

*Build docs*
```bash
./interpolator/scripts/build_docs-venv.sh
```

*Run tests*
```bash
./interpolator/scripts/run-test-suite-venv.sh
```

*Run application*
```bash
cd interpolator/backend
uvicorn main:app --reload
```

In seperate terminal
```bash
cd interpolator/fontend
npm run dev
```


After running, open the backend at `http://localhost:8000/` and the frontend at `http://localhost:3000/`.

For more information, see the HTML docs.

---
## Notes on the use of AI in this project:
I have used AI to help me complete certain aspects of this project including:
- Most of the next.js frontend.
- Generating the test suite
- Setting up the main.py Fast API backend
- Reviewing and debugging backend code
- Helping generate shell scripts
- Improving logging and error handling
- Improving sphinx docs
- Setting up and debugging docker build
- Migrating from github to gitlab


I have reviewed and tested all of the AI generated material.