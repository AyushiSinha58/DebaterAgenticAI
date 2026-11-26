import os
import re
from urllib.parse import urlparse
from dotenv import load_dotenv

import requests
from bs4 import BeautifulSoup

from ssrf import safe_get

# ---------- config (module-level globals) ----------
SEARCH_URL = "https://api.tavily.com/search"   # check your search provider's current docs
MAX_RESULTS = 5
REQUEST_TIMEOUT = 15          # connect and per-read timeout
TOTAL_TIMEOUT = 20            # hard cap on one whole fetch, redirects included
MAX_DOWNLOAD_BYTES = 2_000_000
USER_AGENT = "debate-app/0.1"

# Low-quality or login-walled sources the agent should not use.
BLOCKED_DOMAINS = [
    "reddit.com", "quora.com", "pinterest.com", "facebook.com",
    "x.com", "twitter.com", "tiktok.com", "instagram.com",
]

# Tool schemas in the OpenAI function-calling format.
WEB_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the web. Returns up to 5 results with title, URL and a text snippet.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_page",
            "description": "Fetch a web page and return its readable text (truncated).",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Full http(s) URL of the page."},
                },
                "required": ["url"],
            },
        },
    },
]

# Schemas for the tools that are not web tools.
# The implementations live in debate.py, next to the database and the state they use.

RECALL_TOOL = {
    "type": "function",
    "function": {
        "name": "recall_state",
        "description": ("Returns the debate state tracked so far: points you already made, points the "
                        "opponent made, opponent points you still owe an answer to, and sources you "
                        "already cited. Takes no arguments."),
        "parameters": {"type": "object", "properties": {}},
    },
}

VERIFY_TOOL = {
    "type": "function",
    "function": {
        "name": "verify_quote",
        "description": ("Checks that a quote appears in the text of a page you retrieved in this debate. "
                        "Use it on every quote you plan to cite, before submit_reply. Returns OK or "
                        "FAILED with the reason."),
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "The URL exactly as search_web or fetch_page returned it."},
                "quote": {"type": "string", "description": "The quote, copied exactly from the page or snippet."},
            },
            "required": ["url", "quote"],
        },
    },
}

SUBMIT_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_reply",
        "description": ("The only way to finish your turn. Call it alone, after you have seen the results "
                        "of your other tool calls. If the reply breaks a rule it comes back REJECTED with "
                        "the problems; fix them and submit again."),
        "parameters": {
            "type": "object",
            "properties": {
                "reply": {"type": "string", "description": "Your reply to the opponent. Plain prose, no URLs, no headers."},
                "sources": {
                    "type": "array",
                    "description": "One entry per source you relied on. Empty if you used none.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "url": {"type": "string"},
                            "quote": {"type": "string", "description": "Short quote copied exactly from that page or snippet."},
                        },
                        "required": ["url", "quote"],
                    },
                },
                "my_point": {"type": "string", "description": "One short sentence: the main point you made in this reply, or 'none'."},
                "opponent_point": {"type": "string", "description": "One short sentence: the argument the opponent made in their last message, or 'none'."},
                "unanswered": {
                    "type": "array",
                    "description": "Opponent points from any turn that you still owe an answer to. Empty if none.",
                    "items": {"type": "string"},
                },
            },
            "required": ["reply", "sources", "my_point", "opponent_point", "unanswered"],
        },
    },
}

# What the model may call on a normal step. On the last step only SUBMIT_TOOL is offered.
AGENT_TOOLS = [RECALL_TOOL, VERIFY_TOOL, SUBMIT_TOOL]

def domain_blocked(url):
    host = (urlparse(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in BLOCKED_DOMAINS)


def search_web(query):
    key = os.environ.get("SEARCH_API_KEY", "")
    if not key:
        return "ERROR: SEARCH_API_KEY is not set."
    try:
        r = requests.post(
            SEARCH_URL,
            json={"query": query, "max_results": MAX_RESULTS + 3, "search_depth": "basic"},
            headers={"Authorization": "Bearer " + key},
            timeout=REQUEST_TIMEOUT,
        )
        r.raise_for_status()
        results = r.json().get("results", [])
    except (requests.RequestException, ValueError) as e:
        return f"ERROR: search failed ({type(e).__name__})."

    lines = []
    n = 0
    for item in results:
        url = item.get("url", "")
        if not url or domain_blocked(url):
            continue
        n += 1
        title = (item.get("title") or "").strip()
        snippet = (item.get("content") or "").strip()[:500]
        lines.append(f"{n}. {title}\n   {url}\n   {snippet}")
        if n >= MAX_RESULTS:
            break
    return "\n".join(lines) if lines else "No results."


def fetch_page(url, limit=6000):
    raw, ctype, final_url, err = safe_get(
        url, {"User-Agent": USER_AGENT}, REQUEST_TIMEOUT, TOTAL_TIMEOUT,
        MAX_DOWNLOAD_BYTES, ("html", "text/plain"), blocked=domain_blocked)
    if err:
        return "ERROR: " + err

    html = raw.decode("utf-8", errors="ignore")
    if "html" in ctype:
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
            tag.decompose()
        text = soup.get_text(" ", strip=True)
    else:
        text = html
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return "ERROR: page had no readable text."
    return text[:limit]

if __name__ == "__main__":

    from topics import pick_topic      # only the smoke test needs it

    load_dotenv()                      # so SEARCH_API_KEY is read from backend/.env
    topic = pick_topic()
    print("Searching:", topic)
    print(search_web(topic))