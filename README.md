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

Run the visual e2e test:

```powershell
$env:E2E_IMAGE_PATH="input.png"
.\venv\Scripts\python.exe -m pytest tests\test_e2e_visual_flow.py
```

Run tests:

```powershell
.\venv\Scripts\python.exe -m pytest
```

Endpoints:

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
- Tests for overlapping stamps, crossed-out meds, misaligned columns, row-width violations, monotonic columns, >10x adjacent jumps, ambiguity, recovery, and trust-map updates.
