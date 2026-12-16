# ChurnGuard application guide

## Architecture

- React and Vite provide the browser interface.
- Flask exposes REST endpoints and loads the saved pipeline once at application startup.
- `src/preprocessing.py` is reused by the artifact pipeline.
- `src/model_store.py` loads the pipeline and metadata.
- `src/inference_validation.py` validates prediction inputs.
- Holdout records are not served or accepted by the API.

## Windows commands

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m backend.app

cd frontend
npm install
npm run dev
~~~

Open `http://localhost:5173`.
