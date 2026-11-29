import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from app.analysis import router as analysis_router
from app.config import get_model_settings
from app.crawler import (
    CrawlerBlockedError,
    CrawlerError,
    InvalidCrawlInputError,
    NoReviewsError,
)
from app.db import Base, database_is_up, engine
from app.metrics import setup_metrics
from app.ml_model import (
    ModelStore,
    ModelUnavailableError,
    get_model_store,
    load_at_startup,
    model_store,
)
from app.prediction import router as prediction_router
from app.routes import router

logger = logging.getLogger(__name__)

INDEX_HTML = Path(__file__).parent / "static" / "index.html"


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    try:
        Base.metadata.create_all(engine)
    except SQLAlchemyError:
        # Keep serving so /health can report the database as down
        logger.exception("Could not create database tables; is PostgreSQL running?")
    # Failures are logged; /api/predict answers 503 until POST /api/model/reload succeeds
    load_at_startup(model_store, get_model_settings())
    yield


app = FastAPI(title="Product Review Classifier", lifespan=lifespan)
app.include_router(router)
app.include_router(prediction_router)
app.include_router(analysis_router)
setup_metrics(app)


def _error(status_code: int, message: str, hint: str | None) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": message, "hint": hint})


@app.exception_handler(CrawlerBlockedError)
def handle_blocked(_: Request, exc: CrawlerBlockedError) -> JSONResponse:
    return _error(status.HTTP_503_SERVICE_UNAVAILABLE, exc.message, exc.hint)


@app.exception_handler(InvalidCrawlInputError)
def handle_invalid_input(_: Request, exc: InvalidCrawlInputError) -> JSONResponse:
    return _error(status.HTTP_400_BAD_REQUEST, exc.message, exc.hint)


@app.exception_handler(NoReviewsError)
def handle_no_reviews(_: Request, exc: NoReviewsError) -> JSONResponse:
    return _error(status.HTTP_422_UNPROCESSABLE_CONTENT, exc.message, exc.hint)


@app.exception_handler(ModelUnavailableError)
def handle_model_unavailable(_: Request, exc: ModelUnavailableError) -> JSONResponse:
    return _error(status.HTTP_503_SERVICE_UNAVAILABLE, exc.message, exc.hint)


@app.exception_handler(CrawlerError)
def handle_crawler_error(_: Request, exc: CrawlerError) -> JSONResponse:
    return _error(status.HTTP_502_BAD_GATEWAY, exc.message, exc.hint)


@app.exception_handler(RequestValidationError)
def handle_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    message = "; ".join(
        f"{'.'.join(str(part) for part in error['loc'][1:])}: {error['msg']}"
        for error in exc.errors()
    )
    return _error(
        status.HTTP_400_BAD_REQUEST, message, "Check the request body and query parameters."
    )


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(INDEX_HTML)


@app.get("/health")
def health(
    response: Response,
    db_up: Annotated[bool, Depends(database_is_up)],
    store: Annotated[ModelStore, Depends(get_model_store)],
) -> dict[str, str | None]:
    if not db_up:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    loaded = store.current
    return {
        "status": "ok" if db_up else "degraded",
        "database": "up" if db_up else "down",
        "model": "loaded" if loaded is not None else "unavailable",
        "model_version": loaded.version if loaded is not None else None,
    }
