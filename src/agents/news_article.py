import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json

import requests

from agents.claude_cli_patches import model
from agents.json_calls import ask_for_json, ask_for_text
from news_client import news_connection
from prompts import NEWS_PROMPT, NEWS_SUMMARY_PROMPT

MAX_NEWS_SEARCHES = 2


def summarize_articles(data: dict) -> str:
    """Keeps only the fields the agent actually needs from newsapi.org's
    response, instead of handing it the full raw payload."""
    articles = [
        {
            "title": article.get("title"),
            "source": (article.get("source") or {}).get("name"),
            "published_at": article.get("publishedAt"),
            "url": article.get("url"),
            "description": article.get("description"),
        }
        for article in data.get("articles", [])
    ]
    return json.dumps(articles, indent=2)


def search_news(query: str, from_date: str = None, to_date: str = None) -> str:
    """Searches recent news articles matching a query, optionally restricted
    to a date range ('YYYY-MM-DD', inclusive). Returns up to 10 articles as
    JSON: title, source, published_at, url, description.

    Note: the free newsapi.org plan only allows searching about the last
    month -- a date range older than that is refused, not just limited."""
    params = {"q": query, "language": "en", "sortBy": "relevancy", "pageSize": 10}
    if from_date:
        params["from"] = from_date
    if to_date:
        params["to"] = to_date

    try:
        data = news_connection.request("everything", params)
    except requests.HTTPError as error:
        if error.response is not None and error.response.status_code == 426:
            return (
                "This search's date range is older than the free newsapi.org plan allows "
                "(about the last month). Retry without from_date/to_date, or with a more "
                "recent range."
            )
        return f"News API error: {error}"
    except Exception as error:
        return f"News API error: {error}"

    return summarize_articles(data)


def top_headlines(query: str = None, category: str = None) -> str:
    """Gets current top US news headlines, optionally filtered by a search
    query or a category (business, entertainment, general, health, science,
    sports, technology). Returns up to 10 headlines as JSON."""
    params = {"country": "us", "pageSize": 10}
    if query:
        params["q"] = query
    if category:
        params["category"] = category

    try:
        data = news_connection.request("top-headlines", params)
    except Exception as error:
        return f"News API error: {error}"

    return summarize_articles(data)


# The searches the model may ask for, by name. The model never calls these
# itself: it names them in a JSON reply and run_news() calls them.
NEWS_SEARCHES = {
    "search_news": search_news,
    "top_headlines": top_headlines,
}


def run_news(question: str) -> str:
    """Find news context in two model calls with no tools.

    1. The model replies with JSON naming the searches to run.
    2. Our code runs them.
    3. The model summarizes what was found.
    """
    plan = ask_for_json(model, NEWS_PROMPT, f"Question: {question}", label="news")
    calls = plan.get("calls") or []
    if not isinstance(calls, list) or not calls:
        return "No news search was needed for this question."

    outputs = []
    for call in calls[:MAX_NEWS_SEARCHES]:
        if not isinstance(call, dict):
            continue
        name = str(call.get("tool", ""))
        args = call.get("args") if isinstance(call.get("args"), dict) else {}
        function = NEWS_SEARCHES.get(name)
        if function is None:
            outputs.append(f"Unknown search '{name}'.")
            continue
        try:
            result = function(**args)
        except TypeError as error:
            result = f"Wrong arguments for {name}: {error}"
        outputs.append(f"{name}({json.dumps(args)}):\n{result[:4000]}")

    if not outputs:
        return "No news search could be run for this question."

    summary_input = f"Question: {question}\n\nSearch results:\n\n" + "\n\n".join(outputs)
    return ask_for_text(model, NEWS_SUMMARY_PROMPT, summary_input, label="news")


if __name__ == "__main__":
    print(run_news("Any recent news about traffic safety in Tennessee?"))
