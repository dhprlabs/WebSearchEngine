"""
Inverted index implementation using Pandas DataFrame.
"""
import pandas as pd
from typing import List, Dict


class InvertedIndex:
    """
    Inverted index data structure using Pandas DataFrame.

    Structure:
        word | url | frequency | positions
        -----|-----|-----------|----------
        'ai' | url1| 5         | [10, 25, 40, 55, 70]
        'ai' | url2| 2         | [15, 100]
    """

    def __init__(self):
        """Initialize empty inverted index."""
        self.index_df = pd.DataFrame(columns=['word', 'url', 'frequency', 'positions'])
        self.doc_lengths = {}  # url -> total word count
        self.url_to_id = {}    # url -> numeric id
        self.id_to_url = {}    # numeric id -> url
        self.next_id = 0

    def _get_url_id(self, url: str) -> int:
        """
        Get or create numeric ID for URL.

        Args:
            url: URL string

        Returns:
            Numeric ID
        """
        if url not in self.url_to_id:
            self.url_to_id[url] = self.next_id
            self.id_to_url[self.next_id] = url
            self.next_id += 1
        return self.url_to_id[url]

    def build_from_crawled_pages(self, crawled_pages: List[dict]):
        """
        Build inverted index from crawled pages.

        Args:
            crawled_pages: List of page data from crawler
                          Each page: {'url', 'tokens', 'positions', ...}
        """
        print("Building inverted index...")

        index_data = []

        for page in crawled_pages:
            url = page['url']
            tokens = page['tokens']
            positions = page['positions']

            # Store document length
            self.doc_lengths[url] = len(tokens)

            # Build posting list for each word
            word_freq = {}
            word_positions = {}

            for token in tokens:
                word_freq[token] = word_freq.get(token, 0) + 1

            # Get positions from the positions dict
            for word, freq in word_freq.items():
                pos_list = positions.get(word, [])

                index_data.append({
                    'word': word,
                    'url': url,
                    'frequency': freq,
                    'positions': pos_list
                })

        # Create DataFrame
        self.index_df = pd.DataFrame(index_data)

        print(f"Index built: {len(self.index_df)} entries, "
              f"{self.index_df['word'].nunique()} unique words, "
              f"{self.index_df['url'].nunique()} documents")

    def get_posting_list(self, word: str) -> pd.DataFrame:
        """
        Get posting list for a word.

        Args:
            word: Query word

        Returns:
            DataFrame with rows for this word
        """
        return self.index_df[self.index_df['word'] == word].copy()

    def get_document_frequency(self, word: str) -> int:
        """
        Get document frequency for a word (number of docs containing it).

        Args:
            word: Query word

        Returns:
            Number of documents containing the word
        """
        return len(self.index_df[self.index_df['word'] == word]['url'].unique())

    def get_total_documents(self) -> int:
        """
        Get total number of indexed documents.

        Returns:
            Total document count
        """
        return len(self.doc_lengths)

    def get_document_length(self, url: str) -> int:
        """
        Get length of a document (total tokens).

        Args:
            url: Document URL

        Returns:
            Token count
        """
        return self.doc_lengths.get(url, 0)

    def search(self, query_words: List[str]) -> pd.DataFrame:
        """
        Search for documents containing query words.

        Args:
            query_words: List of query terms

        Returns:
            DataFrame with matching documents
        """
        if not query_words:
            return pd.DataFrame()

        # Get all documents matching any query word
        matching_docs = self.index_df[
            self.index_df['word'].isin(query_words)
        ].copy()

        return matching_docs

    def get_vocabulary_size(self) -> int:
        """
        Get total number of unique words in index.

        Returns:
            Vocabulary size
        """
        return self.index_df['word'].nunique()

    def get_index_stats(self) -> dict:
        """
        Get statistics about the index.

        Returns:
            Dictionary with index statistics
        """
        return {
            'total_entries': len(self.index_df),
            'unique_words': self.index_df['word'].nunique(),
            'total_documents': self.get_total_documents(),
            'avg_doc_length': sum(self.doc_lengths.values()) / len(self.doc_lengths) if self.doc_lengths else 0,
            'vocabulary_size': self.get_vocabulary_size()
        }

    def to_dataframe(self) -> pd.DataFrame:
        """
        Get the index as a DataFrame.

        Returns:
            Index DataFrame
        """
        return self.index_df.copy()
