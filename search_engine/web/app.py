"""
Flask web application for search engine.
"""
from flask import Flask
from search_engine.config import settings
from search_engine.storage.data_manager import DataManager
from search_engine.indexer.inverted_index import InvertedIndex
from search_engine.indexer.tfidf import TFIDFCalculator
from search_engine.ranker.pagerank import PageRank
from search_engine.ranker.graph_builder import GraphBuilder
from search_engine.search.query_processor import QueryProcessor
from search_engine.search.result_ranker import ResultRanker
from search_engine.visualization.analytics import Analytics


def create_app():
    """
    Create and configure Flask application.

    Returns:
        Flask app instance
    """
    app = Flask(__name__)
    app.config['SECRET_KEY'] = 'search-engine-secret-key-change-in-production'

    # Load search engine components
    print("Initializing search engine...")

    data_manager = DataManager()

    # Check if index exists
    if not data_manager.index_exists():
        print("\nError: Index not found!")
        print("Please run 'python scripts/build_index.py' first to build the index.")
        return None

    # Load index
    inverted_index = data_manager.load_index()

    # Load graph
    graph_builder = data_manager.load_graph()

    # Load PageRank
    pagerank = data_manager.load_pagerank(graph_builder)

    # Load URL mapping
    url_mapping = data_manager.load_url_mapping()

    # Initialize search components
    tfidf_calculator = TFIDFCalculator(inverted_index)
    query_processor = QueryProcessor()
    result_ranker = ResultRanker(tfidf_calculator, pagerank)
    analytics = Analytics(pagerank, inverted_index)

    # Store in app config for access in routes
    app.config['inverted_index'] = inverted_index
    app.config['graph_builder'] = graph_builder
    app.config['pagerank'] = pagerank
    app.config['tfidf_calculator'] = tfidf_calculator
    app.config['query_processor'] = query_processor
    app.config['result_ranker'] = result_ranker
    app.config['analytics'] = analytics
    app.config['url_mapping'] = url_mapping

    print("Search engine initialized successfully!\n")

    return app


def get_app():
    """
    Get or create Flask app instance.

    Returns:
        Flask app
    """
    return create_app()
