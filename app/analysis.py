"""Analyze the reviews of one Amazon page: crawl, classify and compare with the stars."""

from typing import Annotated

from fastapi import APIRouter, File, Form, UploadFile
from pydantic import BaseModel

from app.crawler import CrawledPage, CrawlerBlockedError, NoReviewsError, crawl_page, import_page
from app.crawler.parser import ParsedReview
from app.metrics import LABELS
from app.ml_model import LoadedModel
from app.prediction import (
    MAX_TEXT_LENGTH,
    MAX_TEXTS,
    ModelSettingsDep,
    ModelStoreDep,
    classify,
)
from app.routes import CrawlerSettingsDep, CrawlUrlRequest, SessionDep, read_upload

UPLOAD_HINT = (
    "Amazon blocked the automated request. Open the product page in your browser, "
    "save it (Ctrl+S) and upload the saved HTML page instead."
)

router = APIRouter(prefix="/api")


class LabelSummary(BaseModel):
    count: int
    # Between 0 and 1
    share: float


class AnalyzedReview(BaseModel):
    title: str | None
    text: str
    stars: int
    label: str
    mismatch: bool


class AnalyzeResponse(BaseModel):
    product_id: str | None
    marketplace: str | None
    total_reviews: int
    labels: dict[str, LabelSummary]
    average_stars: float
    model_version: str
    warnings: list[str]
    reviews: list[AnalyzedReview]


def is_mismatch(stars: int, label: str) -> bool:
    return (stars >= 4 and label == "negative") or (stars <= 2 and label == "positive")


def classify_in_batches(texts: list[str], loaded: LoadedModel) -> list[str]:
    """Classify any number of texts within the limits of /api/predict."""
    texts = [text[:MAX_TEXT_LENGTH] for text in texts]
    labels: list[str] = []
    for start in range(0, len(texts), MAX_TEXTS):
        labels += classify(texts[start : start + MAX_TEXTS], loaded)
    return labels


def analyze(page: CrawledPage, loaded: LoadedModel) -> AnalyzeResponse:
    # Includes reviews that are already in the database, but not the ones the crawler
    # can never use (foreign, empty or without stars); page.result.warnings lists those
    reviews: list[ParsedReview] = [review for review in page.reviews if review.is_usable]
    if not reviews:
        raise NoReviewsError(
            "No reviews found on the page"
            if not page.reviews
            else "None of the reviews on the page can be analyzed (only complete English "
            "reviews with stars can)",
            hint="The page layout may have changed, or the page has no English reviews. "
            "Check that it is a product page that shows reviews.",
        )

    predicted = classify_in_batches([review.text for review in reviews], loaded)
    total = len(reviews)
    return AnalyzeResponse(
        product_id=page.product_id,
        marketplace=page.marketplace,
        total_reviews=total,
        labels={
            label: LabelSummary(
                count=predicted.count(label), share=round(predicted.count(label) / total, 4)
            )
            for label in LABELS
        },
        average_stars=round(sum(review.rating for review in reviews) / total, 2),
        model_version=loaded.version,
        warnings=page.result.warnings,
        reviews=[
            AnalyzedReview(
                title=review.title,
                text=review.text,
                stars=review.rating,
                label=label,
                mismatch=is_mismatch(review.rating, label),
            )
            for review, label in zip(reviews, predicted, strict=True)
        ],
    )


@router.post("/analyze")
def analyze_url(
    request: CrawlUrlRequest,
    db: SessionDep,
    crawler_settings: CrawlerSettingsDep,
    store: ModelStoreDep,
    model_settings: ModelSettingsDep,
) -> AnalyzeResponse:
    # First, so we do not send a request to Amazon when we cannot classify the result
    loaded = store.require(model_settings)
    try:
        page = crawl_page(request.url, db, crawler_settings)
    except CrawlerBlockedError as exc:
        raise CrawlerBlockedError(exc.message, hint=UPLOAD_HINT) from exc
    return analyze(page, loaded)


@router.post("/analyze/html")
def analyze_html(
    file: Annotated[UploadFile, File()],
    db: SessionDep,
    crawler_settings: CrawlerSettingsDep,
    store: ModelStoreDep,
    model_settings: ModelSettingsDep,
    source_url: Annotated[str | None, Form()] = None,
) -> AnalyzeResponse:
    loaded = store.require(model_settings)
    page = import_page(read_upload(file), source_url or None, db, crawler_settings)
    return analyze(page, loaded)
