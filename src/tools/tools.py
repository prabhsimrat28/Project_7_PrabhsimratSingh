from langchain_core.tools import tool
from datetime import datetime
from src.config.settings import settings
from tavily import TavilyClient
@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression and return the result."""
    try:
        # Evaluate the expression safely
        result = eval(expression, {"__builtins__": None}, {})
        return str(result)
    except Exception as e:
        return f"Error evaluating expression: {e}"

@tool 
def get_current_date() -> str:
    """
    Returns today's date, current day of the week, and year.
    Use this when the user's query references 'today', 'now', 'current quarter', or relative dates.
    """    
    now = datetime.now()
    return now.strftime("%A, %B %d, %Y (%Y-%m-%d)")

@tool
def search_web(query: str) -> str:
    """
    Searches the live web for current real-time information, news, or general knowledge.
    """
    try:
        tavily = TavilyClient(api_key=settings.tavily_api_key)
        response=tavily.search(query=query, max_results=3)
        results = [
            f"Title: {r.get('title')}\nURL: {r.get('url')}\nContent: {r.get('content')}"
            for r in response.get("results", [])
        ]
        return "\n\n".join(results) if results else "No results found."
    
    except Exception as e:
        return f"Web search unavailable ({e}). Proceed using retrieved enterprise context only."