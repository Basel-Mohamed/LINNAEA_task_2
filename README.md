# Local Agentic VLM Digitizer

This project implements the requested OCR -> VLM -> VLM -> reviewer workflow for handwritten-note-style PDF digitization. All VLM calls are local through Ollama, with deterministic fallbacks so the graph validation and API can be tested without a running model.

## Setup

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m pip install -e .
```

Recommended local Ollama models:

```powershell
ollama pull gemma4:e4b
ollama pull glm-ocr:bf16
```

The defaults are intentionally simple and can be changed with:

```powershell
$env:PRIMARY_VLM_MODEL="gemma4:e4b"
$env:SECONDARY_VLM_MODEL="glm-ocr:bf16"
$env:REVIEWER_MODEL="deepseek-ocr:latest"
```

## Run

```powershell
.\venv\Scripts\python.exe main.py input.pdf --out outputs\result.json
```

Start the API:

```powershell
.\venv\Scripts\python.exe main.py
# or
.\venv\Scripts\python.exe main.py serve --port 8000
# or
.\venv\Scripts\python.exe -m uvicorn main:app --reload --port 8000
```

Save visual e2e flow images for an input image:

```powershell
.\venv\Scripts\python.exe main.py visual input.png --out outputs\e2e_visual
```

## Test

Run the pipeline demo test (shows output of every stage):

```powershell
.\env\Scripts\python.exe -m pytest tests/test_visual_pipeline_demo.py -s -v
```

## Testing via API

### 1. Start the server
```powershell
.\env\Scripts\python.exe main.py serve --port 8000
```

### 2. Health check
```powershell
curl http://localhost:8000/health
```

### 3. Digitize a document (PDF or image)
```powershell
curl -X POST http://localhost:8000/digitize -F "file=@data/2.jpg"
```

Or with Python:
```python
import requests
resp = requests.post("http://localhost:8000/digitize",
                     files={"file": open("data/2.jpg", "rb")})
print(resp.json())
```

### 4. Submit a human correction
```powershell
curl -X POST http://localhost:8000/correct -H "Content-Type: application/json" -d "{\"page\": 1, \"bbox\": [100, 200, 300, 400], \"corrected_value\": \"42\"}"
```

### 5. Check trust map
```powershell
curl http://localhost:8000/trust_map/1
```

### 6. Interactive docs
Open `http://localhost:8000/docs` in your browser for Swagger UI.

## Endpoints

- `POST /digitize` accepts a PDF and returns fields, bboxes, confidence, hypotheses, graph violations, recovery actions, and trust map.
- `GET /health` readiness probe.
- `POST /correct` accepts a human correction and updates the trust map.
- `GET /trust_map/{page_id}` exports page-level coordinate trust.

## Graphical RAG Flow

```mermaid
flowchart TD
    A[PDF Upload] --> B[OCR Engine]
    B --> C[Spatial Segmentation]
    C --> D[Primary Ollama VLM]
    D --> E[Graph RAG Retriever]
    E --> F[Secondary Ollama VLM]
    F --> G[Reviewer Agent]
    G --> H{Accept?}
    H -- yes --> I[Digitized JSON]
    H -- no --> J[Graph Validator]
    J --> K[3x3 Targeted Neighborhood]
    K --> L[Alternative Recovery Strategy]
    L --> M[Coordinate Trust Map Update]
    M --> D
    C --> N[Document Structure Graph]
    N --> E
    N --> J
```

## Assignment Coverage

- Spatial segmentation with page, field, bbox, reading-order, and neighbor relationships.
- Formula and diagram fields with LaTeX/diagram descriptions where VLM output is available.
- Confidence scoring via Platt-style sigmoid calibration.
- Ambiguous reading order hypotheses with probabilities.
- Graph-traversable rules using NetworkX.
- Targeted 3x3 re-extraction instead of full-page retry.
- Coordinate trust map and three recovery strategies.
- FastAPI deployment surface.
- Demo test showing all 8 pipeline stages with synthetic data.

