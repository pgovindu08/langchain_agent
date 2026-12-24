import os

import requests
from dotenv import load_dotenv

load_dotenv()

NEWSAPI_BASE_URL = "https://newsapi.org/v2"
NEWSAPI_TIMEOUT_SECONDS = 15


class NewsClient:
    def __init__(self, api_key: str | None = None):
        # Read lazily rather than requiring the key at import time, so the
        # rest of the graph still works before NEWSAPI_API_KEY is set in .env.
        self.api_key = api_key or os.environ.get("NEWSAPI_API_KEY")

    def request(self, endpoint: str, params: dict) -> dict:
        if not self.api_key:
            raise RuntimeError("NEWSAPI_API_KEY is not set -- add it to .env.")

        # The key goes in a header, not a query param -- requests includes
        # the full request URL in any error it raises (e.g. from
        # raise_for_status()), and a query param would put the key straight
        # into that error text, which can end up in logs or even in a final
        # answer surfaced to an end user.
        response = requests.get(
            f"{NEWSAPI_BASE_URL}/{endpoint}",
            params=params,
            headers={"X-Api-Key": self.api_key},
            timeout=NEWSAPI_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        return response.json()


news_connection = NewsClient()
