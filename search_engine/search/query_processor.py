"""
Query processor for search queries.
"""
from typing import List
from search_engine.crawler.text_processor import TextProcessor


class QueryProcessor:
    """Process search queries."""

    def __init__(self):
        """Initialize query processor."""
        self.text_processor = TextProcessor()

    def process_query(self, query: str) -> List[str]:
        """
        Process a search query into tokens.

        Args:
            query: Raw query string

        Returns:
            List of query tokens
        """
        # Use same text processing as documents
        tokens = self.text_processor.process(
            query,
            remove_stopwords=True,
            stem=False
        )

        return tokens

    def expand_query(self, tokens: List[str]) -> List[str]:
        """
        Expand query with synonyms (optional feature).

        Args:
            tokens: Query tokens

        Returns:
            Expanded query tokens
        """
        # Simple implementation - just return original tokens
        # In a production system, you might add:
        # - Synonym expansion using WordNet
        # - Query spelling correction
        # - Related terms

        return tokens

    def parse(self, query: str) -> dict:
        """
        Parse a query and return structured representation.

        Args:
            query: Raw query string

        Returns:
            Dictionary with query metadata
        """
        tokens = self.process_query(query)

        return {
            'raw_query': query,
            'tokens': tokens,
            'num_terms': len(tokens),
            'unique_terms': len(set(tokens))
        }
