"""
Configuration settings for the search engine.
"""
import os

# Base directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Crawling Configuration
MAX_DEPTH = 2
MAX_PAGES = 50
CRAWL_DELAY = 1.0  # seconds between requests
USER_AGENT = 'SearchEngineBot/1.0'
REQUEST_TIMEOUT = 10  # seconds

# Seed URLs for crawling
SEED_URLS = [
    'https://en.wikipedia.org/wiki/Quantum_computing',
    'https://en.wikipedia.org/wiki/Artificial_intelligence',
    'https://en.wikipedia.org/wiki/Machine_learning',
    'https://en.wikipedia.org/wiki/Python_(programming_language)',
    'https://en.wikipedia.org/wiki/Web_scraping',
]

# PageRank Configuration
DAMPING_FACTOR = 0.85
MAX_ITERATIONS = 100
CONVERGENCE_THRESHOLD = 1e-6

# Search Configuration
TFIDF_WEIGHT = 0.6
PAGERANK_WEIGHT = 0.4
TOP_K_RESULTS = 10

# Text Processing
MIN_WORD_LENGTH = 3
MAX_WORD_LENGTH = 50

# Storage Configuration
DATA_DIR = os.path.join(os.path.dirname(BASE_DIR), 'data')
INDEX_FILE = os.path.join(DATA_DIR, 'index.pkl')
PAGERANK_FILE = os.path.join(DATA_DIR, 'pagerank.pkl')
GRAPH_FILE = os.path.join(DATA_DIR, 'graph.pkl')
CRAWLED_PAGES_FILE = os.path.join(DATA_DIR, 'crawled_pages.json')
URL_MAPPING_FILE = os.path.join(DATA_DIR, 'url_mapping.pkl')

# Flask Configuration
FLASK_HOST = '0.0.0.0'
FLASK_PORT = 5000
FLASK_DEBUG = True

# Boilerplate removal - tags to remove
BOILERPLATE_TAGS = [
    'nav', 'header', 'footer', 'aside',
    'script', 'style', 'meta', 'link',
    'iframe', 'noscript'
]

# Boilerplate removal - class/id keywords to remove
BOILERPLATE_KEYWORDS = [
    'nav', 'menu', 'sidebar', 'footer', 'header',
    'ad', 'advertisement', 'promo', 'banner',
    'social', 'share', 'comment', 'related',
    'cookie', 'popup', 'modal'
]
