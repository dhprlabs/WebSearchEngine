"""
Data manager for persistence of index, PageRank, and graph data.
"""
import pickle
import json
import os
from typing import Dict, Any
from search_engine.config import settings
from search_engine.indexer.inverted_index import InvertedIndex
from search_engine.ranker.graph_builder import GraphBuilder
from search_engine.ranker.pagerank import PageRank


class DataManager:
    """Manage saving and loading of search engine data."""

    def __init__(self):
        """Initialize data manager."""
        # Ensure data directory exists
        os.makedirs(settings.DATA_DIR, exist_ok=True)

    def save_index(self, inverted_index: InvertedIndex):
        """
        Save inverted index to disk.

        Args:
            inverted_index: InvertedIndex instance
        """
        print(f"Saving index to {settings.INDEX_FILE}...")

        data = {
            'index_df': inverted_index.index_df,
            'doc_lengths': inverted_index.doc_lengths,
            'url_to_id': inverted_index.url_to_id,
            'id_to_url': inverted_index.id_to_url,
            'next_id': inverted_index.next_id
        }

        with open(settings.INDEX_FILE, 'wb') as f:
            pickle.dump(data, f)

        print("Index saved successfully")

    def load_index(self) -> InvertedIndex:
        """
        Load inverted index from disk.

        Returns:
            InvertedIndex instance
        """
        print(f"Loading index from {settings.INDEX_FILE}...")

        with open(settings.INDEX_FILE, 'rb') as f:
            data = pickle.load(f)

        inverted_index = InvertedIndex()
        inverted_index.index_df = data['index_df']
        inverted_index.doc_lengths = data['doc_lengths']
        inverted_index.url_to_id = data['url_to_id']
        inverted_index.id_to_url = data['id_to_url']
        inverted_index.next_id = data['next_id']

        print(f"Index loaded: {len(inverted_index.index_df)} entries")
        return inverted_index

    def save_pagerank(self, pagerank: PageRank):
        """
        Save PageRank scores to disk.

        Args:
            pagerank: PageRank instance
        """
        print(f"Saving PageRank to {settings.PAGERANK_FILE}...")

        data = {
            'scores': pagerank.pagerank_scores,
            'num_iterations': pagerank.num_iterations,
            'url_to_id': pagerank.graph.url_to_id,
            'id_to_url': pagerank.graph.id_to_url
        }

        with open(settings.PAGERANK_FILE, 'wb') as f:
            pickle.dump(data, f)

        print("PageRank saved successfully")

    def load_pagerank(self, graph_builder: GraphBuilder) -> PageRank:
        """
        Load PageRank scores from disk.

        Args:
            graph_builder: GraphBuilder instance (for URL mapping)

        Returns:
            PageRank instance
        """
        print(f"Loading PageRank from {settings.PAGERANK_FILE}...")

        with open(settings.PAGERANK_FILE, 'rb') as f:
            data = pickle.load(f)

        pagerank = PageRank(graph_builder)
        pagerank.pagerank_scores = data['scores']
        pagerank.num_iterations = data['num_iterations']

        print(f"PageRank loaded: {len(pagerank.pagerank_scores)} pages")
        return pagerank

    def save_graph(self, graph_builder: GraphBuilder):
        """
        Save web graph to disk.

        Args:
            graph_builder: GraphBuilder instance
        """
        print(f"Saving graph to {settings.GRAPH_FILE}...")

        data = {
            'adjacency_matrix': graph_builder.adjacency_matrix,
            'url_to_id': graph_builder.url_to_id,
            'id_to_url': graph_builder.id_to_url,
            'num_nodes': graph_builder.num_nodes
        }

        with open(settings.GRAPH_FILE, 'wb') as f:
            pickle.dump(data, f)

        print("Graph saved successfully")

    def load_graph(self) -> GraphBuilder:
        """
        Load web graph from disk.

        Returns:
            GraphBuilder instance
        """
        print(f"Loading graph from {settings.GRAPH_FILE}...")

        with open(settings.GRAPH_FILE, 'rb') as f:
            data = pickle.load(f)

        graph_builder = GraphBuilder()
        graph_builder.adjacency_matrix = data['adjacency_matrix']
        graph_builder.url_to_id = data['url_to_id']
        graph_builder.id_to_url = data['id_to_url']
        graph_builder.num_nodes = data['num_nodes']

        print(f"Graph loaded: {graph_builder.num_nodes} nodes")
        return graph_builder

    def save_crawled_pages(self, crawled_pages: list):
        """
        Save crawled pages to disk.

        Args:
            crawled_pages: List of page data
        """
        print(f"Saving crawled pages to {settings.CRAWLED_PAGES_FILE}...")

        # Convert to JSON-serializable format
        serializable_pages = []
        for page in crawled_pages:
            serializable_page = {
                'url': page['url'],
                'title': page['title'],
                'text': page['text'][:500],  # Save only snippet
                'num_links': len(page['links']),
                'depth': page['depth']
            }
            serializable_pages.append(serializable_page)

        with open(settings.CRAWLED_PAGES_FILE, 'w') as f:
            json.dump(serializable_pages, f, indent=2)

        print(f"Saved {len(serializable_pages)} crawled pages")

    def load_crawled_pages(self) -> list:
        """
        Load crawled pages from disk.

        Returns:
            List of page data
        """
        print(f"Loading crawled pages from {settings.CRAWLED_PAGES_FILE}...")

        with open(settings.CRAWLED_PAGES_FILE, 'r') as f:
            pages = json.load(f)

        print(f"Loaded {len(pages)} crawled pages")
        return pages

    def save_url_mapping(self, url_to_data: Dict[str, Dict[str, Any]]):
        """
        Save URL to metadata mapping.

        Args:
            url_to_data: Dictionary mapping URLs to page metadata
        """
        path = settings.URL_MAPPING_FILE

        print(f"Saving URL mapping to {path}...")

        with open(path, 'wb') as f:
            pickle.dump(url_to_data, f)

        print(f"Saved mapping for {len(url_to_data)} URLs")

    def load_url_mapping(self) -> Dict[str, Dict[str, Any]]:
        """
        Load URL to metadata mapping.

        Returns:
            Dictionary mapping URLs to page metadata
        """
        path = settings.URL_MAPPING_FILE

        if not os.path.exists(path):
            return {}

        print(f"Loading URL mapping from {path}...")

        with open(path, 'rb') as f:
            url_to_data = pickle.load(f)

        print(f"Loaded mapping for {len(url_to_data)} URLs")
        return url_to_data

    def index_exists(self) -> bool:
        """Check if index file exists."""
        return os.path.exists(settings.INDEX_FILE)

    def pagerank_exists(self) -> bool:
        """Check if PageRank file exists."""
        return os.path.exists(settings.PAGERANK_FILE)

    def graph_exists(self) -> bool:
        """Check if graph file exists."""
        return os.path.exists(settings.GRAPH_FILE)
