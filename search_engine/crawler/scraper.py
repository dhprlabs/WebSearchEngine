"""
Web scraper with boilerplate removal.
"""
import requests
from bs4 import BeautifulSoup
from typing import Tuple, List, Optional
from urllib.parse import urljoin, urlparse
from search_engine.config import settings


class WebScraper:
    """Scrape web pages and extract clean content."""

    def __init__(self):
        """Initialize the web scraper."""
        self.session = requests.Session()
        # Add proper headers for Wikipedia and other sites
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Accept-Language': 'en-US,en;q=0.9',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8'
        })
        # Disable SSL verification for demo (not recommended for production)
        self.session.verify = False
        import urllib3
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

    def fetch_page(self, url: str) -> Optional[str]:
        """
        Fetch HTML content from a URL.

        Args:
            url: URL to fetch

        Returns:
            HTML content as string, or None if failed
        """
        try:
            response = self.session.get(
                url,
                timeout=settings.REQUEST_TIMEOUT,
                allow_redirects=True
            )
            response.raise_for_status()
            if response.text:
                return response.text
            else:
                print(f"Empty response for {url}")
                return None
        except requests.exceptions.ConnectionError as e:
            print(f"Connection error fetching {url}: {e}")
            return None
        except requests.exceptions.Timeout as e:
            print(f"Timeout fetching {url}: {e}")
            return None
        except requests.exceptions.HTTPError as e:
            print(f"HTTP error {response.status_code} fetching {url}: {e}")
            return None
        except requests.RequestException as e:
            print(f"Error fetching {url}: {type(e).__name__}: {e}")
            return None

    def is_boilerplate_element(self, element) -> bool:
        """
        Check if an element is likely boilerplate content.

        Args:
            element: BeautifulSoup element

        Returns:
            True if element should be removed
        """
        if not element or not hasattr(element, 'name'):
            return False

        # Check tag name
        if element.name in settings.BOILERPLATE_TAGS:
            return True

        # Check class and id attributes
        try:
            classes = element.get('class', []) if hasattr(element, 'get') else []
            element_id = element.get('id', '') if hasattr(element, 'get') else ''
        except (AttributeError, TypeError):
            return False

        # Convert to lowercase strings
        class_str = ' '.join(classes).lower() if classes else ''
        id_str = element_id.lower() if element_id else ''

        # Check for boilerplate keywords
        for keyword in settings.BOILERPLATE_KEYWORDS:
            if keyword in class_str or keyword in id_str:
                return True

        return False

    def remove_boilerplate(self, soup: BeautifulSoup) -> BeautifulSoup:
        """
        Remove boilerplate content from HTML.

        Args:
            soup: BeautifulSoup object

        Returns:
            Cleaned BeautifulSoup object
        """
        # Remove specific tags that are definitely boilerplate
        for tag in settings.BOILERPLATE_TAGS:
            try:
                for element in soup.find_all(tag):
                    element.decompose()
            except (AttributeError, RuntimeError):
                pass

        # Only remove elements with specific boilerplate classes/ids
        # Be more selective - only remove common ad/nav/footer containers
        boilerplate_container_tags = ['div', 'section', 'aside']

        try:
            for container_tag in boilerplate_container_tags:
                for element in soup.find_all(container_tag):
                    if element.parent:
                        classes = element.get('class', [])
                        element_id = element.get('id', '')

                        class_str = ' '.join(classes).lower() if classes else ''
                        id_str = element_id.lower() if element_id else ''
                        combined = f"{class_str} {id_str}"

                        # Only remove if it matches strong boilerplate indicators
                        strong_indicators = ['navbar', 'sidebar', 'footer', 'header',
                                           'advertisement', 'advert', 'ad-', '-ad ',
                                           'cookie', 'popup', 'modal', 'overlay']

                        if any(indicator in combined for indicator in strong_indicators):
                            try:
                                element.decompose()
                            except (AttributeError, RuntimeError):
                                pass
        except (AttributeError, RuntimeError):
            pass

        return soup

    def extract_text(self, soup: BeautifulSoup) -> str:
        """
        Extract clean text from HTML.

        Args:
            soup: BeautifulSoup object

        Returns:
            Extracted text
        """
        # Remove boilerplate
        soup = self.remove_boilerplate(soup)

        # Extract text
        text = soup.get_text(separator=' ', strip=True)

        return text

    def extract_title(self, soup: BeautifulSoup) -> str:
        """
        Extract page title.

        Args:
            soup: BeautifulSoup object

        Returns:
            Page title or empty string
        """
        title_tag = soup.find('title')
        if title_tag:
            return title_tag.get_text(strip=True)

        # Fallback to h1
        h1_tag = soup.find('h1')
        if h1_tag:
            return h1_tag.get_text(strip=True)

        return ''

    def extract_links(self, soup: BeautifulSoup, base_url: str) -> List[str]:
        """
        Extract all links from HTML.

        Args:
            soup: BeautifulSoup object
            base_url: Base URL for resolving relative links

        Returns:
            List of absolute URLs
        """
        links = []

        for a_tag in soup.find_all('a', href=True):
            href = a_tag['href']

            # Convert to absolute URL
            absolute_url = urljoin(base_url, href)

            # Parse URL
            parsed = urlparse(absolute_url)

            # Filter valid HTTP(S) URLs
            if parsed.scheme in ('http', 'https'):
                # Remove fragment
                clean_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
                if parsed.query:
                    clean_url += f"?{parsed.query}"

                links.append(clean_url)

        return list(set(links))  # Remove duplicates

    def scrape(self, url: str) -> Optional[dict]:
        """
        Scrape a web page and extract content and links.

        Args:
            url: URL to scrape

        Returns:
            Dictionary with 'url', 'title', 'text', 'links', or None if failed
        """
        # Fetch HTML
        html = self.fetch_page(url)
        if not html:
            return None

        try:
            # Parse HTML
            soup = BeautifulSoup(html, 'lxml')

            if not soup:
                print(f"Failed to parse {url}: BeautifulSoup returned None")
                return None

            # Extract components
            try:
                title = self.extract_title(soup)
            except Exception as e:
                title = ''
                print(f"Error extracting title from {url}: {e}")

            try:
                text = self.extract_text(soup)
            except Exception as e:
                text = ''
                print(f"Error extracting text from {url}: {e}")

            try:
                links = self.extract_links(soup, url)
            except Exception as e:
                links = []
                print(f"Error extracting links from {url}: {e}")

            # Only return if we got some content
            if text:
                return {
                    'url': url,
                    'title': title,
                    'text': text,
                    'links': links
                }
            else:
                return None

        except Exception as e:
            print(f"Error parsing {url}: {type(e).__name__}: {e}")
            return None

    def close(self):
        """Close the session."""
        self.session.close()
