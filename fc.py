import os

import firecrawl
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

firecrawl = firecrawl.Firecrawl(
    api_key=os.getenv("FIRECRAWL_API_KEY") | None
)