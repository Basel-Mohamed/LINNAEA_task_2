"""Single entry point for the local agentic VLM digitizer.

Usage:
    python main.py                         # start the API on localhost:8000
    python main.py serve --port 8080       # start the API explicitly
    python main.py input.pdf --out out.json
    python main.py visual input.png --out outputs/e2e_visual
    uvicorn main:app --reload
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, UploadFile
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from recovery import SelfHealingRegistry  # noqa: E402
from trust_map import CoordinateTrustMap  # noqa: E402
from workflow import DigitizationWorkflow  # noqa: E402

APP_NAME = "Local Agentic VLM Digitizer"
APP_VERSION = "0.1.0"
DEFAULT_HOST = os.getenv("DIGITIZER_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.getenv("DIGITIZER_PORT", "8000"))
DEFAULT_OUTPUT = os.getenv("DIGITIZER_OUTPUT", "outputs/result.json")
RUNTIME_HOST = DEFAULT_HOST
RUNTIME_PORT = DEFAULT_PORT

trust_map = CoordinateTrustMap()


class CorrectionPayload(BaseModel):
    page: int
    bbox: list[float] = Field(..., min_length=4, max_length=4)
    corrected_value: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    print_startup_banner(RUNTIME_HOST, RUNTIME_PORT)
    yield
    print(f"\n{APP_NAME} - Shutting Down\n")


app = FastAPI(
    title=APP_NAME,
    description=(
        "OCR (PaddleOCR) -> primary VLM -> secondary VLM -> reviewer -> "
        "graph feedback loop"
    ),
    version=APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)


@app.get("/", summary="API Information")
async def root() -> dict[str, Any]:
    return {
        "app_name": APP_NAME,
        "app_version": APP_VERSION,
        "ocr_engine": "PaddleOCR (local, no network)",
        "workflow": (
            "OCR -> primary VLM -> secondary VLM -> reviewer -> graph feedback loop"
        ),
        "documentation": {"swagger": "/docs", "redoc": "/redoc"},
        "endpoints": {
            "health": "GET /health",
            "digitize": "POST /digitize",
            "correct": "POST /correct",
            "trust_map": "GET /trust_map/{page_id}",
        },
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ready",
        "ollama": "optional-local",
        "trust_map_pages": len(trust_map.export()),
    }


@app.post("/digitize")
async def digitize(file: UploadFile = File(...)) -> dict[str, Any]:
    suffix = Path(file.filename or "upload.pdf").suffix or ".pdf"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = Path(tmp.name)

    try:
        result = DigitizationWorkflow(trust_map=trust_map).run(tmp_path)
        return result.as_json()
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/correct")
def correct(payload: CorrectionPayload) -> dict[str, Any]:
    registry = SelfHealingRegistry(trust_map)
    registry.apply_human_correction(
        payload.page,
        tuple(payload.bbox),
        payload.corrected_value,
    )
    return {"status": "updated", "trust_map": trust_map.export()}


@app.get("/trust_map/{page_id}")
def get_trust_map(page_id: str) -> dict[str, Any]:
    return trust_map.page(page_id)


def run_cli(pdf_path: str | Path, output_path: str | Path = DEFAULT_OUTPUT) -> Path:
    result = DigitizationWorkflow().run(pdf_path)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.as_json(), indent=2), encoding="utf-8")
    return out


def serve(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    reload: bool = False,
    auto_port: bool = True,
) -> None:
    global RUNTIME_HOST, RUNTIME_PORT

    import uvicorn

    selected_port = _available_port(host, port) if auto_port else port
    if selected_port != port:
        print(f"Port {port} is already in use on {host}; using {selected_port} instead.")

    RUNTIME_HOST = host
    RUNTIME_PORT = selected_port
    os.environ["DIGITIZER_HOST"] = host
    os.environ["DIGITIZER_PORT"] = str(selected_port)
    uvicorn.run(
        "main:app" if reload else app,
        host=host,
        port=selected_port,
        reload=reload,
    )


def _available_port(host: str, preferred_port: int, attempts: int = 20) -> int:
    for port in range(preferred_port, preferred_port + attempts):
        if _can_bind(host, port):
            return port
    raise RuntimeError(
        f"No available port found on {host} from {preferred_port} "
        f"to {preferred_port + attempts - 1}."
    )


def _can_bind(host: str, port: int) -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((host, port))
    except OSError:
        return False
    return True


def print_startup_banner(host: str, port: int) -> None:
    base_url = f"http://{host}:{port}"
    print("\n" + "=" * 70)
    print(f"{APP_NAME} v{APP_VERSION} - Starting Up")
    print("=" * 70)
    print(f"Docs       : {base_url}/docs")
    print(f"Health     : {base_url}/health")
    print(f"Digitize   : POST {base_url}/digitize")
    print(f"Correct    : POST {base_url}/correct")
    print(f"Trust map  : GET  {base_url}/trust_map/{{page_id}}")
    print("=" * 70 + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the local agentic VLM digitizer on a PDF.",
    )
    parser.add_argument("pdf", nargs="?", help="Path to the input PDF")
    parser.add_argument("--out", default=DEFAULT_OUTPUT, help="Output JSON path")
    return parser


def build_serve_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Start the FastAPI server.")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--reload", action="store_true")
    parser.add_argument(
        "--strict-port",
        action="store_true",
        help="Fail instead of choosing the next available port.",
    )
    return parser


def build_visual_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Save annotated visual flow images.")
    parser.add_argument("image", help="Path to the input image")
    parser.add_argument("--out", default="outputs/e2e_visual", help="Output directory")
    return parser


def main(argv: list[str] | None = None) -> None:
    raw_args = list(sys.argv[1:] if argv is None else argv)

    if raw_args and raw_args[0] == "serve":
        args = build_serve_parser().parse_args(raw_args[1:])
        serve(args.host, args.port, args.reload, auto_port=not args.strict_port)
        return

    if raw_args and raw_args[0] == "visual":
        from visual_flow import run_visual_flow

        args = build_visual_parser().parse_args(raw_args[1:])
        written = run_visual_flow(args.image, args.out)
        print(f"Wrote {len(written)} visual flow artifacts to {args.out}")
        return

    args = build_parser().parse_args(raw_args)
    if args.pdf:
        out = run_cli(args.pdf, args.out)
        print(f"Wrote {out}")
        return

    serve()


if __name__ == "__main__":
    main()
