"""
URL manager for BFS crawling with depth tracking.
"""
import time
from collections import deque
from typing import List, Set, Optional, Tuple
from urllib.parse import urlparse
from search_engine.config import settings
from search_engine.crawler.scraper import WebScraper
from search_engine.crawler.text_processor import TextProcessor


class URLManager:
    """Manage URL crawling with BFS and depth tracking."""

    def __init__(self, seed_urls: List[str]):
        """
        Initialize URL manager.

        Args:
            seed_urls: List of starting URLs
        """
        self.queue = deque()
        self.visited = set()
        self.url_depth = {}

        # Add seed URLs
        for url in seed_urls:
            self.queue.append(url)
            self.url_depth[url] = 0

        self.scraper = WebScraper()
        self.text_processor = TextProcessor()
        self.crawled_pages = []

    def is_same_domain(self, url1: str, url2: str) -> bool:
        """
        Check if two URLs are from the same domain.

        Args:
            url1: First URL
            url2: Second URL

        Returns:
            True if same domain
        """
        domain1 = urlparse(url1).netloc
        domain2 = urlparse(url2).netloc
        return domain1 == domain2

    def should_crawl(self, url: str, parent_url: str) -> bool:
        """
        Determine if a URL should be crawled.

        Args:
            url: URL to check
            parent_url: Parent URL

        Returns:
            True if should crawl
        """
        # Already visited
        if url in self.visited:
            return False

        # Check depth limit
        parent_depth = self.url_depth.get(parent_url, 0)
        if parent_depth >= settings.MAX_DEPTH:
            return False

        # Check page limit
        if len(self.crawled_pages) >= settings.MAX_PAGES:
            return False

        return True

    def add_url(self, url: str, parent_url: str):
        """
        Add a URL to the crawl queue.

        Args:
            url: URL to add
            parent_url: Parent URL (for depth tracking)
        """
        if url not in self.visited and url not in self.url_depth:
            parent_depth = self.url_depth.get(parent_url, 0)
            self.url_depth[url] = parent_depth + 1
            self.queue.append(url)

    def get_next_url(self) -> Optional[str]:
        """
        Get the next URL to crawl.

        Returns:
            Next URL or None if queue is empty
        """
        if self.queue:
            return self.queue.popleft()
        return None

    def mark_visited(self, url: str):
        """
        Mark a URL as visited.

        Args:
            url: URL to mark
        """
        self.visited.add(url)

    def crawl(self) -> List[dict]:
        """
        Perform BFS crawling.

        Returns:
            List of crawled page data
        """
        print(f"Starting crawl with {len(self.queue)} seed URLs...")

        while self.queue and len(self.crawled_pages) < settings.MAX_PAGES:
            # Get next URL
            url = self.get_next_url()
            if not url or url in self.visited:
                continue

            # Mark as visited
            self.mark_visited(url)

            # Get depth
            depth = self.url_depth.get(url, 0)

            print(f"Crawling [{len(self.crawled_pages)+1}/{settings.MAX_PAGES}] "
                  f"(depth {depth}): {url[:80]}...")

            # Scrape page
            page_data = self.scraper.scrape(url)

            if page_data:
                # Process text
                tokens = self.text_processor.process(page_data['text'])
                positions = self.text_processor.get_word_positions(page_data['text'])

                # Store processed data
                crawled_data = {
                    'url': url,
                    'title': page_data['title'],
                    'text': page_data['text'],
                    'tokens': tokens,
                    'positions': positions,
                    'links': page_data['links'],
                    'depth': depth
                }

                self.crawled_pages.append(crawled_data)

                # Add discovered links to queue
                for link in page_data['links']:
                    if self.should_crawl(link, url):
                        self.add_url(link, url)

                # Respect crawl delay
                time.sleep(settings.CRAWL_DELAY)

        print(f"\nCrawl completed: {len(self.crawled_pages)} pages crawled")
        return self.crawled_pages

    def get_crawled_pages(self) -> List[dict]:
        """
        Get all crawled pages.

        Returns:
            List of crawled page data
        """
        return self.crawled_pages

    def close(self):
        """Clean up resources."""
        self.scraper.close()
