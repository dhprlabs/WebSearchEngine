# Search Engine with Inverted Index and PageRank

A complete search engine implementation from scratch featuring:
- **Inverted Index** using Pandas DataFrame for O(1) document lookup
- **PageRank Algorithm** using NumPy power iteration for authority-based ranking
- **TF-IDF** for content relevance scoring
- **Web Scraping** with BeautifulSoup and boilerplate removal
- **Flask Web Interface** for user-friendly search experience
- **Analytics Dashboard** with Matplotlib visualizations

## Project Structure

```
PDS/
├── search_engine/              # Main package
│   ├── config/                # Configuration settings
│   ├── crawler/               # Web scraping and text processing
│   ├── indexer/               # Inverted index and TF-IDF
│   ├── ranker/                # PageRank algorithm
│   ├── search/                # Query processing and result ranking
│   ├── storage/               # Data persistence
│   ├── visualization/         # Analytics charts
│   └── web/                   # Flask application
├── data/                      # Stored index and PageRank data
├── scripts/                   # Command-line scripts
│   ├── build_index.py        # Build search index offline
│   └── run_search.py         # Start Flask web server
├── tests/                     # Unit tests
└── requirements.txt           # Python dependencies
```

## Features

### 1. Inverted Index
- Pandas DataFrame structure: `[word, url, frequency, positions]`
- Efficient O(1) word → document lookup
- Stores word positions for phrase searching

### 2. PageRank Algorithm
- Power iteration method: `v_{n+1} = M @ v_n`
- Google Matrix with damping factor (default 0.85)
- Handles dangling nodes (pages with no outlinks)
- Convergence detection with configurable threshold

### 3. TF-IDF Scoring
- **TF** (Term Frequency): `frequency / doc_length`
- **IDF** (Inverse Document Frequency): `log(total_docs / docs_with_term)`
- **TF-IDF**: `TF * IDF`

### 4. Combined Ranking
- Final score: `0.6 * TF-IDF + 0.4 * PageRank`
- Normalizes both scores to [0, 1] range
- Configurable weights in settings

### 5. Web Scraping
- BeautifulSoup4 with lxml parser
- Boilerplate removal (nav, footer, header, ads)
- BFS URL crawling with depth limit
- Respects crawl delays

### 6. Flask Web Interface
- Google-like search interface
- Search results with snippets
- Analytics dashboard with charts
- Real-time search statistics

## Installation

### 1. Activate Virtual Environment

```bash
source pds/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Download NLTK Data

This will be done automatically when you run `build_index.py`, but you can also do it manually:

```python
import nltk
nltk.download('stopwords')
nltk.download('punkt')
```

## Usage

### Step 1: Build the Index

Crawl web pages, build the inverted index, and compute PageRank:

```bash
python scripts/build_index.py
```

This will:
1. Crawl 50 pages (configurable) from seed URLs
2. Build inverted index with ~5000-10000 unique words
3. Construct web graph adjacency matrix
4. Compute PageRank scores using power iteration
5. Save all data to `data/` directory

**Expected output:**
```
Crawling [1/50] (depth 0): https://en.wikipedia.org/wiki/Quantum_computing...
Building inverted index...
Index built: 8543 entries, 2145 unique words, 50 documents
Building web graph...
Graph built: 127 nodes, 453 edges
Computing PageRank...
PageRank converged after 23 iterations
```

### Step 2: Run the Search Engine

Start the Flask web server:

```bash
python scripts/run_search.py
```

Open your browser and navigate to:
```
http://localhost:5000
```

### Step 3: Search and Explore

1. **Search**: Enter queries like "quantum computing" or "machine learning"
2. **View Results**: See ranked results with TF-IDF and PageRank scores
3. **Analytics**: Visit `/analytics` to see:
   - PageRank distribution histogram
   - Top pages by PageRank
   - Most frequent words
   - Graph and index statistics

## Configuration

Edit `search_engine/config/settings.py` to customize:

```python
# Crawling
MAX_DEPTH = 2           # Maximum crawl depth
MAX_PAGES = 50          # Maximum pages to crawl
CRAWL_DELAY = 1.0       # Delay between requests (seconds)

# PageRank
DAMPING_FACTOR = 0.85   # Probability of following links
MAX_ITERATIONS = 100    # Maximum power iterations
CONVERGENCE_THRESHOLD = 1e-6

# Search
TFIDF_WEIGHT = 0.6      # Weight for TF-IDF in final score
PAGERANK_WEIGHT = 0.4   # Weight for PageRank in final score
TOP_K_RESULTS = 10      # Number of results to return

# Seed URLs
SEED_URLS = [
    'https://en.wikipedia.org/wiki/Quantum_computing',
    'https://en.wikipedia.org/wiki/Artificial_intelligence',
    # Add more URLs...
]
```

## Algorithms

### Inverted Index Construction

```python
For each crawled page:
    tokens = tokenize(page.text)
    For each unique word in tokens:
        index[word].append({
            'url': page.url,
            'frequency': count(word, tokens),
            'positions': [pos1, pos2, ...]
        })
```

### PageRank Power Iteration

```python
# Build transition matrix
M = damping_factor * (A / out_degree) + (1 - damping_factor) / N

# Initialize uniformly
v = [1/N, 1/N, ..., 1/N]

# Iterate until convergence
while not converged:
    v_next = M.T @ v
    if ||v_next - v|| < threshold:
        converged = True
    v = v_next
```

### TF-IDF Calculation

```python
For each query word:
    posting_list = index[word]
    For each document in posting_list:
        tf = frequency / doc_length
        idf = log(total_docs / docs_with_word)
        tfidf[word, doc] = tf * idf
```

### Result Ranking

```python
For each document matching query:
    tfidf_score = sum(tfidf[word, doc] for word in query)
    pagerank_score = pagerank[doc]

    # Normalize to [0, 1]
    tfidf_norm = (tfidf_score - min) / (max - min)
    pr_norm = (pagerank_score - min) / (max - min)

    final_score = 0.6 * tfidf_norm + 0.4 * pr_norm

Sort by final_score descending
```

## Technologies Used

- **NumPy** 2.2.6: PageRank matrix operations
- **Pandas** 2.3.2: Inverted index DataFrame
- **Matplotlib** 3.4.3: Analytics visualizations
- **Flask** 3.1.0: Web framework
- **BeautifulSoup4** 4.12.0: HTML parsing
- **Requests** 2.32.0: HTTP requests
- **lxml** 5.3.0: Fast HTML parsing
- **NLTK** 3.10.0: Text processing (stopwords, tokenization)

## Performance

- **Indexing**: ~1-2 minutes for 50 pages
- **Search**: Sub-second query response (<100ms)
- **PageRank**: Converges in 20-30 iterations for small graphs
- **Memory**: ~50MB for 50 pages with full index and PageRank

## Examples

### Search Query: "quantum computing"

```
Results:
1. Quantum computing - Wikipedia
   Score: 0.9542 (TF-IDF: 0.8734, PageRank: 0.0125)
   ...quantum computers are devices that perform quantum computations...

2. Quantum algorithm - Wikipedia
   Score: 0.7821 (TF-IDF: 0.6543, PageRank: 0.0098)
   ...quantum algorithms leverage quantum computing principles...
```

### Analytics Dashboard

- **PageRank Distribution**: Histogram showing power-law distribution
- **Top Pages**: Bar chart of highest-ranked pages
- **Word Frequency**: Most common words in corpus
- **Graph Stats**: Nodes, edges, avg degree, dangling nodes

## Limitations

- **Scalability**: Designed for ~100-1000 pages (for larger corpora, use sparse matrices)
- **Boilerplate Removal**: Heuristic-based (not perfect)
- **Crawl Etiquette**: No robots.txt support (demo only)
- **Single-language**: English stopwords only

## Future Enhancements

- Phrase-based searching using position information
- Query spell correction
- Synonym expansion using WordNet
- Snippet highlighting
- Result caching
- Distributed crawling
- Database storage (SQLite/PostgreSQL)
- User click-through data for ranking improvement

## License

Educational project - free to use and modify.

## Author

Built with Python, NumPy, Pandas, and Flask.

## Acknowledgments

- PageRank algorithm: Inspired by Google's original paper
- TF-IDF: Classic information retrieval metric
- BeautifulSoup: Excellent HTML parsing library
