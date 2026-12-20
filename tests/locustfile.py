"""Load test for the API with Locust (Module 7).

Simulated users send short English reviews to POST /api/predict (5 of 6 requests)
and call GET /health (1 of 6). A prediction counts as failed if the status is not
200 or if the API returns a different number of labels than texts sent.

Not a pytest file (pytest only collects test_*.py). Needs the running API:
    docker compose up -d

Usage (1 minute, 20 users, 5 new users per second, results in monitoring/reports/):
    locust -f tests/locustfile.py --host http://localhost:8000 --headless -u 20 -r 5 -t 1m \
        --csv monitoring/reports/loadtest --html monitoring/reports/loadtest.html
"""

import random

from locust import HttpUser, between, task

REVIEWS = [
    "I love it, great quality and fast delivery.",
    "Works perfectly, exactly as described. Highly recommend.",
    "It broke after two days. Waste of money.",
    "Terrible customer service and the item arrived damaged.",
    "It is okay, nothing special, does the job.",
    "Good product but the shipping took far too long.",
    "The size is smaller than in the pictures, but it works.",
    "Excellent value for the price, my kids use it every day.",
    "Stopped charging after a week, very disappointed.",
    "Average quality, I expected a bit more for this price.",
]
MAX_TEXTS_PER_REQUEST = 5


class ApiUser(HttpUser):
    """One simulated client of the sentiment API."""

    wait_time = between(0.5, 2)

    @task(5)
    def predict(self) -> None:
        texts = random.sample(REVIEWS, k=random.randint(1, MAX_TEXTS_PER_REQUEST))
        with self.client.post(
            "/api/predict", json={"texts": texts}, catch_response=True
        ) as response:
            if response.status_code != 200:
                response.failure(f"status {response.status_code}")
            elif len(response.json().get("predictions", [])) != len(texts):
                response.failure("wrong number of predictions")
            else:
                response.success()

    @task(1)
    def health(self) -> None:
        self.client.get("/health")
