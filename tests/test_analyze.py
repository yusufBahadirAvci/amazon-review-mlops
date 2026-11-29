import re

import pytest
import requests
from prometheus_client import REGISTRY
from sqlalchemy import select

from app.analysis import is_mismatch
from app.models import Review

PRODUCT_URL = "https://www.amazon.com/dp/B000TEST01"


@pytest.fixture
def client(api_client, model_store, model_settings):
    """The API with the fake model loaded."""
    model_store.load(model_settings)
    return api_client


@pytest.fixture
def amazon(monkeypatch):
    """Replaces the download: amazon(status, body) sets what Amazon "answers"."""
    calls = []

    def answer(status_code, body=b""):
        def fake_get(*args, **kwargs):
            calls.append(args)
            response = requests.Response()
            response.status_code = status_code
            response._content = body
            return response

        monkeypatch.setattr(requests, "get", fake_get)
        return calls

    return answer


def upload(client, html, source_url=PRODUCT_URL):
    data = {"source_url": source_url} if source_url else {}
    return client.post(
        "/api/analyze/html", files={"file": ("page.html", html, "text/html")}, data=data
    )


def review_html(text, stars, body_attributes=""):
    return f"""
        <div data-hook="review">
            <i data-hook="review-star-rating" class="a-icon a-star-{stars}"></i>
            <span data-hook="review-title">Title</span>
            <span data-hook="review-body" {body_attributes}>{text}</span>
        </div>
    """


def page_html(*reviews):
    return f"<html><body>{''.join(reviews)}</body></html>".encode()


def test_analyze_fixture(client, reviews_html):
    response = upload(client, reviews_html)

    assert response.status_code == 200
    body = response.json()
    # The third review on the fixture page has no text
    assert len(body.pop("warnings")) == 1
    assert body == {
        "product_id": "B000TEST01",
        "marketplace": "amazon.com",
        "total_reviews": 2,
        "labels": {
            "negative": {"count": 0, "share": 0},
            "neutral": {"count": 2, "share": 1},
            "positive": {"count": 0, "share": 0},
        },
        "average_stars": 3.5,
        "model_version": "1",
        "reviews": [
            {
                "title": "Solid build, average battery",
                "text": "Works well for daily use. Battery lasts about a day.",
                "stars": 4,
                "label": "neutral",
                "mismatch": False,
            },
            {
                "title": "Good for the price",
                "text": "Shipping was fast but the box was a bit dented.",
                "stars": 3,
                "label": "neutral",
                "mismatch": False,
            },
        ],
    }


def test_fixture_with_changed_texts_has_mismatch(client, reviews_html):
    # The fake model only knows a few words, so give the 4-star review a negative text
    html = reviews_html.replace(b"Works well for daily use.", b"It broke at once.")

    body = upload(client, html).json()

    assert [review["mismatch"] for review in body["reviews"]] == [True, False]
    assert body["labels"]["negative"] == {"count": 1, "share": 0.5}
    assert body["labels"]["neutral"] == {"count": 1, "share": 0.5}


def test_counts_shares_and_mismatch_flags(client):
    html = page_html(
        review_html("I love it", 5),
        review_html("It broke", 5),
        review_html("great, sure", 1),
    )

    body = upload(client, html).json()

    assert body["labels"] == {
        "negative": {"count": 1, "share": 0.3333},
        "neutral": {"count": 0, "share": 0},
        "positive": {"count": 2, "share": 0.6667},
    }
    assert body["average_stars"] == 3.67
    assert [review["mismatch"] for review in body["reviews"]] == [False, True, True]


@pytest.mark.parametrize("stars", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("label", ["negative", "neutral", "positive"])
def test_mismatch_rule(stars, label):
    expected = (stars, label) in {
        (4, "negative"),
        (5, "negative"),
        (1, "positive"),
        (2, "positive"),
    }

    assert is_mismatch(stars, label) is expected


def test_analyze_url(client, amazon, reviews_html):
    amazon(200, reviews_html)

    response = client.post("/api/analyze", json={"url": PRODUCT_URL})

    assert response.status_code == 200
    assert response.json()["total_reviews"] == 2
    assert response.json()["product_id"] == "B000TEST01"


def test_upload_without_source_url(client, reviews_html):
    body = upload(client, reviews_html, source_url=None).json()

    assert (body["product_id"], body["marketplace"], body["total_reviews"]) == (None, None, 2)


def test_reviews_are_saved_once_but_always_analyzed(client, db, reviews_html):
    first = upload(client, reviews_html).json()
    second = upload(client, reviews_html).json()

    assert first == second
    assert len(db.scalars(select(Review)).all()) == 2


def test_more_than_100_reviews_are_classified_in_batches(client, db, model_loader):
    html = page_html(*(review_html(f"I love number {i}", 5) for i in range(250)))

    body = upload(client, html).json()

    assert [len(frame) for frame in model_loader.model.inputs] == [100, 100, 50]
    assert body["total_reviews"] == len(body["reviews"]) == 250
    # Batches must not change the order
    assert [review["text"] for review in body["reviews"]] == [
        f"I love number {i}" for i in range(250)
    ]
    # Saving keeps its own limit (max_reviews_per_run)
    assert len(db.scalars(select(Review)).all()) == 100
    assert "100 of 250" in body["warnings"][0]


def test_long_text_is_truncated_for_the_model(client, model_loader):
    body = upload(client, page_html(review_html("x" * 6000, 3))).json()

    assert len(model_loader.model.inputs[0]["text"][0]) == 5000
    assert len(body["reviews"][0]["text"]) == 6000


def test_predictions_are_counted(client):
    def count():
        return REGISTRY.get_sample_value("sentiment_predictions_total", {"label": "positive"})

    before = count()

    upload(client, page_html(review_html("I love it", 5), review_html("great", 5)))

    assert count() == before + 2


def test_foreign_reviews_are_not_analyzed(client):
    html = page_html(review_html("I love it", 5), review_html("Muy bueno", 5, 'lang="es-MX"'))

    body = upload(client, html).json()

    assert body["total_reviews"] == 1
    assert "not in English" in body["warnings"][0]


@pytest.mark.parametrize("status_code", [403, 503])
def test_blocked_by_amazon_returns_503(client, amazon, status_code):
    amazon(status_code)

    response = client.post("/api/analyze", json={"url": PRODUCT_URL})

    assert response.status_code == 503
    assert set(response.json()) == {"error", "hint"}
    assert "upload the saved HTML page" in response.json()["hint"]


def test_captcha_page_returns_503(client, amazon, captcha_html):
    amazon(200, captcha_html)

    response = client.post("/api/analyze", json={"url": PRODUCT_URL})

    assert response.status_code == 503
    assert "upload the saved HTML page" in response.json()["hint"]


def test_uploaded_captcha_page_returns_400(client, captcha_html):
    response = upload(client, captcha_html)

    assert response.status_code == 400
    assert "captcha" in response.json()["error"]


def test_model_unavailable_returns_503(api_client, db, amazon, reviews_html):
    # api_client has an empty model store
    calls = amazon(200, reviews_html)

    by_url = api_client.post("/api/analyze", json={"url": PRODUCT_URL})
    by_file = upload(api_client, reviews_html)

    for response in (by_url, by_file):
        assert response.status_code == 503
        assert "/api/model/reload" in response.json()["hint"]
    # Neither a request to Amazon nor half a result in the database
    assert calls == []
    assert db.scalars(select(Review)).all() == []


@pytest.mark.parametrize(
    "html",
    [page_html("<p>No reviews here</p>"), page_html(review_html("Muy bueno", 5, 'lang="es"'))],
    ids=["no review elements", "no usable reviews"],
)
def test_no_reviews_returns_422(client, amazon, html):
    amazon(200, html)

    by_url = client.post("/api/analyze", json={"url": PRODUCT_URL})
    by_file = upload(client, html)

    for response in (by_url, by_file):
        assert response.status_code == 422
        assert set(response.json()) == {"error", "hint"}
        assert "layout may have changed" in response.json()["hint"]


def test_invalid_input_returns_400(client):
    assert client.post("/api/analyze", json={}).status_code == 400
    assert client.post("/api/analyze", json={"url": "https://example.com"}).status_code == 400
    assert client.post("/api/analyze/html").status_code == 400
    assert upload(client, b"   ").status_code == 400
    assert upload(client, b"x" * (5 * 1024 * 1024 + 1)).status_code == 400


def test_home_serves_the_page(api_client):
    response = api_client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "Amazon Review Sentiment Analyzer" in response.text


def test_home_page_is_self_contained(api_client):
    html = api_client.get("/").text

    # No external scripts, styles, images or fonts; the page must work without internet
    assert re.findall(r"""(?:src|href)=["'](?!/docs"|data:)""", html) == []
    assert re.search(r"@import|url\(", html) is None
    # Review texts are untrusted
    assert re.search(r"\.(inner|outer)HTML\s*=|insertAdjacentHTML", html) is None


def test_docs_stay_reachable(api_client):
    assert api_client.get("/docs").status_code == 200
