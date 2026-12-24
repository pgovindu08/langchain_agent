import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json

import requests
from langchain.agents import create_agent
from langchain.tools import tool

from agents.claude_cli_patches import model, CleanModelOutputMiddleware
from news_client import news_connection
from prompts import NEWS_PROMPT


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


@tool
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


@tool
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


NEWS_TOOLS = [search_news, top_headlines]

news_agent = create_agent(
    model,
    system_prompt=NEWS_PROMPT,
    tools=NEWS_TOOLS,
    middleware=[CleanModelOutputMiddleware(tools=NEWS_TOOLS)],
)


if __name__ == "__main__":
    result = news_agent.invoke(
        {"messages": [{"role": "user", "content": "Any recent news about traffic safety in Tennessee?"}]}
    )
    print(result["messages"][-1].content)
