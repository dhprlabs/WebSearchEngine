"""
Result ranker combining TF-IDF and PageRank scores.
"""
import pandas as pd
from typing import List, Dict
from search_engine.config import settings
from search_engine.indexer.tfidf import TFIDFCalculator
from search_engine.ranker.pagerank import PageRank


class ResultRanker:
    """Rank search results using TF-IDF and PageRank."""

    def __init__(self, tfidf_calculator: TFIDFCalculator, pagerank: PageRank):
        """
        Initialize result ranker.

        Args:
            tfidf_calculator: TFIDFCalculator instance
            pagerank: PageRank instance
        """
        self.tfidf = tfidf_calculator
        self.pagerank = pagerank

    def normalize_scores(self, scores: pd.Series) -> pd.Series:
        """
        Normalize scores to [0, 1] range.

        Args:
            scores: Series of scores

        Returns:
            Normalized scores
        """
        if scores.empty:
            return scores

        min_score = scores.min()
        max_score = scores.max()

        if max_score == min_score:
            return pd.Series([1.0] * len(scores), index=scores.index)

        return (scores - min_score) / (max_score - min_score)

    def rank_results(self, query_words: List[str], top_k: int = None) -> List[Dict]:
        """
        Rank search results combining TF-IDF and PageRank.

        Algorithm:
            final_score = w1 * tfidf_norm + w2 * pagerank_norm

        where:
            w1 = TFIDF_WEIGHT (default 0.6)
            w2 = PAGERANK_WEIGHT (default 0.4)

        Args:
            query_words: List of query terms
            top_k: Number of results to return (default: TOP_K_RESULTS)

        Returns:
            List of result dictionaries sorted by score
        """
        if top_k is None:
            top_k = settings.TOP_K_RESULTS

        # Get TF-IDF scores
        tfidf_scores = self.tfidf.calculate_query_tfidf(query_words)

        if tfidf_scores.empty:
            return []

        # Get PageRank scores for these URLs
        pagerank_scores = []
        for url in tfidf_scores['url']:
            pr_score = self.pagerank.get_pagerank_for_url(url)
            pagerank_scores.append(pr_score)

        tfidf_scores['pagerank'] = pagerank_scores

        # Normalize both scores to [0, 1]
        tfidf_scores['tfidf_norm'] = self.normalize_scores(
            tfidf_scores['tfidf_score']
        )
        tfidf_scores['pagerank_norm'] = self.normalize_scores(
            tfidf_scores['pagerank']
        )

        # Calculate combined score
        w1 = settings.TFIDF_WEIGHT
        w2 = settings.PAGERANK_WEIGHT

        tfidf_scores['final_score'] = (
            w1 * tfidf_scores['tfidf_norm'] +
            w2 * tfidf_scores['pagerank_norm']
        )

        # Sort by final score
        tfidf_scores = tfidf_scores.sort_values(
            'final_score',
            ascending=False
        ).head(top_k)

        # Convert to list of dicts
        results = []
        for _, row in tfidf_scores.iterrows():
            results.append({
                'url': row['url'],
                'tfidf_score': float(row['tfidf_score']),
                'pagerank_score': float(row['pagerank']),
                'final_score': float(row['final_score'])
            })

        return results

    def rank_by_tfidf_only(self, query_words: List[str], top_k: int = None) -> List[Dict]:
        """
        Rank results using TF-IDF only (for comparison).

        Args:
            query_words: List of query terms
            top_k: Number of results to return

        Returns:
            List of result dictionaries
        """
        if top_k is None:
            top_k = settings.TOP_K_RESULTS

        tfidf_scores = self.tfidf.calculate_query_tfidf(query_words)

        if tfidf_scores.empty:
            return []

        tfidf_scores = tfidf_scores.head(top_k)

        results = []
        for _, row in tfidf_scores.iterrows():
            results.append({
                'url': row['url'],
                'tfidf_score': float(row['tfidf_score']),
                'final_score': float(row['tfidf_score'])
            })

        return results

    def rank_by_pagerank_only(self, query_words: List[str], top_k: int = None) -> List[Dict]:
        """
        Rank results using PageRank only (for comparison).

        Args:
            query_words: List of query terms (used to filter candidates)
            top_k: Number of results to return

        Returns:
            List of result dictionaries
        """
        if top_k is None:
            top_k = settings.TOP_K_RESULTS

        # Get candidate documents from TF-IDF
        tfidf_scores = self.tfidf.calculate_query_tfidf(query_words)

        if tfidf_scores.empty:
            return []

        # Rank by PageRank
        pagerank_scores = []
        for url in tfidf_scores['url']:
            pr_score = self.pagerank.get_pagerank_for_url(url)
            pagerank_scores.append({
                'url': url,
                'pagerank_score': pr_score,
                'final_score': pr_score
            })

        # Sort by PageRank
        pagerank_scores.sort(key=lambda x: x['final_score'], reverse=True)

        return pagerank_scores[:top_k]
