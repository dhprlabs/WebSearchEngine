"""
TF-IDF calculation module.
"""
import numpy as np
import pandas as pd
from typing import List, Dict
from search_engine.indexer.inverted_index import InvertedIndex


class TFIDFCalculator:
    """Calculate TF-IDF scores for documents."""

    def __init__(self, inverted_index: InvertedIndex):
        """
        Initialize TF-IDF calculator.

        Args:
            inverted_index: InvertedIndex instance
        """
        self.index = inverted_index

    def calculate_tf(self, frequency: int, doc_length: int) -> float:
        """
        Calculate term frequency.

        TF = frequency / doc_length

        Args:
            frequency: Word frequency in document
            doc_length: Total words in document

        Returns:
            TF score
        """
        if doc_length == 0:
            return 0.0
        return frequency / doc_length

    def calculate_idf(self, word: str) -> float:
        """
        Calculate inverse document frequency.

        IDF = log(N / df)
        where N = total documents, df = documents containing word

        Args:
            word: Query word

        Returns:
            IDF score
        """
        total_docs = self.index.get_total_documents()
        doc_freq = self.index.get_document_frequency(word)

        if doc_freq == 0:
            return 0.0

        return np.log(total_docs / doc_freq)

    def calculate_tfidf(self, word: str, url: str) -> float:
        """
        Calculate TF-IDF score for a word in a document.

        TF-IDF = TF * IDF

        Args:
            word: Query word
            url: Document URL

        Returns:
            TF-IDF score
        """
        # Get posting list for word
        posting_list = self.index.get_posting_list(word)

        # Filter for this document
        doc_entry = posting_list[posting_list['url'] == url]

        if doc_entry.empty:
            return 0.0

        # Get frequency
        frequency = doc_entry.iloc[0]['frequency']

        # Get document length
        doc_length = self.index.get_document_length(url)

        # Calculate TF
        tf = self.calculate_tf(frequency, doc_length)

        # Calculate IDF
        idf = self.calculate_idf(word)

        # Calculate TF-IDF
        tfidf = tf * idf

        return tfidf

    def calculate_query_tfidf(self, query_words: List[str]) -> pd.DataFrame:
        """
        Calculate TF-IDF scores for all documents matching query.

        Args:
            query_words: List of query terms

        Returns:
            DataFrame with columns: ['url', 'tfidf_score']
        """
        # Get all matching documents
        matching_docs = self.index.search(query_words)

        if matching_docs.empty:
            return pd.DataFrame(columns=['url', 'tfidf_score'])

        # Calculate TF-IDF for each word-document pair
        scores = []

        for _, row in matching_docs.iterrows():
            word = row['word']
            url = row['url']
            frequency = row['frequency']

            # Get document length
            doc_length = self.index.get_document_length(url)

            # Calculate TF
            tf = self.calculate_tf(frequency, doc_length)

            # Calculate IDF (cached per word)
            idf = self.calculate_idf(word)

            # Calculate TF-IDF
            tfidf = tf * idf

            scores.append({
                'word': word,
                'url': url,
                'tfidf': tfidf
            })

        # Create DataFrame
        scores_df = pd.DataFrame(scores)

        # Aggregate scores by document (sum TF-IDF for all query words)
        doc_scores = scores_df.groupby('url')['tfidf'].sum().reset_index()
        doc_scores.columns = ['url', 'tfidf_score']

        # Sort by score
        doc_scores = doc_scores.sort_values('tfidf_score', ascending=False)

        return doc_scores

    def get_top_terms_for_document(self, url: str, top_k: int = 10) -> pd.DataFrame:
        """
        Get top TF-IDF terms for a document.

        Args:
            url: Document URL
            top_k: Number of top terms to return

        Returns:
            DataFrame with top terms
        """
        # Get all words in this document
        doc_words = self.index.index_df[
            self.index.index_df['url'] == url
        ].copy()

        if doc_words.empty:
            return pd.DataFrame()

        # Calculate TF-IDF for each word
        tfidf_scores = []

        for _, row in doc_words.iterrows():
            word = row['word']
            frequency = row['frequency']

            doc_length = self.index.get_document_length(url)
            tf = self.calculate_tf(frequency, doc_length)
            idf = self.calculate_idf(word)
            tfidf = tf * idf

            tfidf_scores.append({
                'word': word,
                'tfidf': tfidf
            })

        # Create DataFrame and sort
        terms_df = pd.DataFrame(tfidf_scores)
        terms_df = terms_df.sort_values('tfidf', ascending=False).head(top_k)

        return terms_df
