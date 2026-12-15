import os

from dotenv import load_dotenv
from firecrawl import FirecrawlApp, ScrapeOptions

load_dotenv()  # Load environment variables from .env file
FIRECRAWL_API_KEY: str | None = os.getenv("FIRECRAWL_API_KEY")
firecrawl = FirecrawlApp(api_key=FIRECRAWL_API_KEY or "")

def web_search(query: str):
    search_result = firecrawl.search(
        query = query,
        limit=5,
        scrape_options = ScrapeOptions(formats=["markdown"])
    )
    for result in search_result.web or []:
        metadata = result.metadata
        title = metadata.title if metadata and metadata.title else "No title"
        url: str = metadata.url if metadata and metadata.url else "No URL"
        content: str = result.markdown[:3000] or ""
        text = f"TITLE: {title}\nURL: {url}\nCONTENT:\n{content}"
        print(text)

web_search("Python programming language")