#!/usr/bin/env python3
"""
Build search engine index offline.

This script:
1. Crawls web pages from seed URLs
2. Builds inverted index with TF-IDF
3. Constructs web graph
4. Computes PageRank scores
5. Saves everything to disk
"""
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from search_engine.config import settings
from search_engine.crawler.url_manager import URLManager
from search_engine.indexer.inverted_index import InvertedIndex
from search_engine.ranker.graph_builder import GraphBuilder
from search_engine.ranker.pagerank import PageRank
from search_engine.storage.data_manager import DataManager


def download_nltk_data():
    """Download required NLTK data."""
    try:
        import nltk
        print("Downloading NLTK data...")
        nltk.download('stopwords', quiet=True)
        nltk.download('punkt', quiet=True)
        print("NLTK data downloaded successfully\n")
    except Exception as e:
        print(f"Warning: Failed to download NLTK data: {e}")
        print("Continuing with basic stopword list...\n")


def main():
    """Main indexing pipeline."""
    print("=" * 70)
    print("SEARCH ENGINE INDEX BUILDER")
    print("=" * 70)
    print()

    # Download NLTK data
    download_nltk_data()

    # Initialize components
    data_manager = DataManager()

    print(f"Configuration:")
    print(f"  Seed URLs: {len(settings.SEED_URLS)}")
    print(f"  Max depth: {settings.MAX_DEPTH}")
    print(f"  Max pages: {settings.MAX_PAGES}")
    print(f"  Damping factor: {settings.DAMPING_FACTOR}")
    print()

    # Step 1: Crawl web pages
    print("=" * 70)
    print("STEP 1: CRAWLING WEB PAGES")
    print("=" * 70)
    print()

    url_manager = URLManager(settings.SEED_URLS)
    crawled_pages = url_manager.crawl()

    print(f"\nCrawled {len(crawled_pages)} pages")
    print()

    if not crawled_pages:
        print("Error: No pages were crawled!")
        return 1

    # Step 2: Build inverted index
    print("=" * 70)
    print("STEP 2: BUILDING INVERTED INDEX")
    print("=" * 70)
    print()

    inverted_index = InvertedIndex()
    inverted_index.build_from_crawled_pages(crawled_pages)

    stats = inverted_index.get_index_stats()
    print(f"\nIndex Statistics:")
    print(f"  Total entries: {stats['total_entries']}")
    print(f"  Unique words: {stats['unique_words']}")
    print(f"  Documents: {stats['total_documents']}")
    print(f"  Avg doc length: {stats['avg_doc_length']:.1f}")
    print()

    # Step 3: Build web graph
    print("=" * 70)
    print("STEP 3: BUILDING WEB GRAPH")
    print("=" * 70)
    print()

    graph_builder = GraphBuilder()
    graph_builder.build_graph(crawled_pages)

    graph_stats = graph_builder.get_graph_stats()
    print(f"\nGraph Statistics:")
    print(f"  Nodes: {graph_stats['num_nodes']}")
    print(f"  Edges: {graph_stats['num_edges']}")
    print(f"  Avg out-degree: {graph_stats['avg_out_degree']:.2f}")
    print(f"  Dangling nodes: {graph_stats['dangling_nodes']}")
    print()

    # Step 4: Compute PageRank
    print("=" * 70)
    print("STEP 4: COMPUTING PAGERANK")
    print("=" * 70)
    print()

    pagerank = PageRank(graph_builder)
    pagerank.compute_pagerank()

    pr_stats = pagerank.get_pagerank_stats()
    print(f"\nPageRank Statistics:")
    print(f"  Pages ranked: {pr_stats['num_pages']}")
    print(f"  Iterations: {pr_stats['num_iterations']}")
    print(f"  Mean score: {pr_stats['mean_score']:.6f}")
    print(f"  Max score: {pr_stats['max_score']:.6f}")
    print()

    print("Top 5 pages by PageRank:")
    top_pages = pagerank.get_top_pages(5)
    for i, (url, score) in enumerate(top_pages, 1):
        print(f"  {i}. {url[:60]}... ({score:.6f})")
    print()

    # Step 5: Save data
    print("=" * 70)
    print("STEP 5: SAVING DATA")
    print("=" * 70)
    print()

    data_manager.save_index(inverted_index)
    data_manager.save_graph(graph_builder)
    data_manager.save_pagerank(pagerank)
    data_manager.save_crawled_pages(crawled_pages)

    # Save URL mapping (for snippets in search results)
    url_mapping = {}
    for page in crawled_pages:
        url_mapping[page['url']] = {
            'title': page['title'],
            'text': page['text']
        }
    data_manager.save_url_mapping(url_mapping)

    print()
    print("=" * 70)
    print("INDEX BUILD COMPLETE!")
    print("=" * 70)
    print()
    print("You can now run the search engine with:")
    print("  python scripts/run_search.py")
    print()

    return 0


if __name__ == '__main__':
    sys.exit(main())
