"""
Flask routes for search engine.
"""
from flask import render_template, request, current_app
import time


def init_routes(app):
    """
    Initialize Flask routes.

    Args:
        app: Flask application instance
    """

    @app.route('/')
    def index():
        """Home page with search form."""
        return render_template('index.html')

    @app.route('/search')
    def search():
        """
        Search endpoint.

        Query params:
            q: Search query
        """
        # Get query from URL
        query = request.args.get('q', '').strip()

        if not query:
            return render_template('index.html', error="Please enter a search query")

        # Get search components
        query_processor = current_app.config['query_processor']
        result_ranker = current_app.config['result_ranker']
        url_mapping = current_app.config['url_mapping']

        # Process query
        start_time = time.time()

        query_tokens = query_processor.process_query(query)

        if not query_tokens:
            return render_template('results.html',
                                 query=query,
                                 results=[],
                                 num_results=0,
                                 search_time=0)

        # Rank results
        results = result_ranker.rank_results(query_tokens)

        search_time = time.time() - start_time

        # Enhance results with metadata
        enhanced_results = []
        for result in results:
            url = result['url']

            # Get title and snippet from URL mapping
            metadata = url_mapping.get(url, {})
            title = metadata.get('title', url)
            text = metadata.get('text', '')

            # Create snippet around query words
            snippet = create_snippet(text, query_tokens)

            enhanced_results.append({
                'url': url,
                'title': title,
                'snippet': snippet,
                'tfidf_score': result['tfidf_score'],
                'pagerank_score': result['pagerank_score'],
                'final_score': result['final_score']
            })

        return render_template('results.html',
                             query=query,
                             results=enhanced_results,
                             num_results=len(enhanced_results),
                             search_time=search_time)

    @app.route('/analytics')
    def analytics():
        """Analytics dashboard with charts."""
        analytics_obj = current_app.config['analytics']
        graph_builder = current_app.config['graph_builder']

        # Generate charts
        charts = analytics_obj.generate_all_charts()

        # Get statistics
        graph_stats = graph_builder.get_graph_stats()
        pagerank = current_app.config['pagerank']
        pr_stats = pagerank.get_pagerank_stats()
        index = current_app.config['inverted_index']
        index_stats = index.get_index_stats()

        # Get top pages
        top_pages = pagerank.get_top_pages(10)

        return render_template('analytics.html',
                             charts=charts,
                             graph_stats=graph_stats,
                             pr_stats=pr_stats,
                             index_stats=index_stats,
                             top_pages=top_pages)

    @app.route('/about')
    def about():
        """About page with system information."""
        index = current_app.config['inverted_index']
        index_stats = index.get_index_stats()

        return render_template('about.html',
                             index_stats=index_stats)


def create_snippet(text: str, query_tokens: list, context_words: int = 20) -> str:
    """
    Create a snippet of text around query words.

    Args:
        text: Full text
        query_tokens: List of query tokens
        context_words: Number of words of context on each side

    Returns:
        Snippet string
    """
    if not text:
        return ""

    # Convert text to lowercase for matching
    text_lower = text.lower()
    words = text.split()

    # Find first occurrence of any query word
    first_match_idx = -1

    for i, word in enumerate(words):
        word_lower = word.lower()
        # Remove punctuation for matching
        word_clean = ''.join(c for c in word_lower if c.isalnum())

        if any(token in word_clean for token in query_tokens):
            first_match_idx = i
            break

    if first_match_idx == -1:
        # No match found, return first N words
        snippet_words = words[:context_words * 2]
        return ' '.join(snippet_words) + '...'

    # Get context around match
    start_idx = max(0, first_match_idx - context_words)
    end_idx = min(len(words), first_match_idx + context_words + 1)

    snippet_words = words[start_idx:end_idx]

    prefix = '...' if start_idx > 0 else ''
    suffix = '...' if end_idx < len(words) else ''

    return prefix + ' '.join(snippet_words) + suffix
