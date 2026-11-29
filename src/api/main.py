"""Serve the question interface and RAG API."""
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from src.api.routes import router

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if getattr(app.state, "pipeline", None) is None:
        from src.api.pipeline import build_pipeline
        try:
            app.state.pipeline = build_pipeline()
            app.state.startup_error = None
        except Exception as exc:          # keep the server up so /health can report it
            logger.exception("Could not load the RAG pipeline")
            app.state.pipeline = None
            app.state.startup_error = f"{type(exc).__name__}: {exc}"
    yield


app = FastAPI(
    title="RAG with Citations",
    description="Ask a question about the corpus. The answer cites the retrieved "
                "passages, or the system refuses when the sources do not contain the answer.",
    lifespan=lifespan,
)
app.include_router(router)

STATIC_DIR = Path(__file__).parent / "static"


@app.get("/", include_in_schema=False)
def index():
    """Small web page for asking questions (calls POST /ask)."""
    return FileResponse(STATIC_DIR / "index.html")
