"""
Analytics and visualization module using Matplotlib.
"""
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for server
import matplotlib.pyplot as plt
import numpy as np
from io import BytesIO
import base64
from typing import Dict, List
from search_engine.ranker.pagerank import PageRank
from search_engine.indexer.inverted_index import InvertedIndex


class Analytics:
    """Generate analytics charts and visualizations."""

    def __init__(self, pagerank: PageRank = None, inverted_index: InvertedIndex = None):
        """
        Initialize analytics.

        Args:
            pagerank: PageRank instance
            inverted_index: InvertedIndex instance
        """
        self.pagerank = pagerank
        self.index = inverted_index

    def plot_to_base64(self, fig) -> str:
        """
        Convert matplotlib figure to base64 string for HTML embedding.

        Args:
            fig: Matplotlib figure

        Returns:
            Base64 encoded image string
        """
        buf = BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode('utf-8')
        buf.close()
        plt.close(fig)
        return img_base64

    def generate_pagerank_distribution(self) -> str:
        """
        Generate PageRank distribution histogram.

        Returns:
            Base64 encoded image string
        """
        if not self.pagerank or self.pagerank.pagerank_scores is None:
            return None

        scores = self.pagerank.pagerank_scores

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.hist(scores, bins=30, edgecolor='black', alpha=0.7)
        ax.set_xlabel('PageRank Score')
        ax.set_ylabel('Frequency')
        ax.set_title('PageRank Score Distribution')
        ax.grid(True, alpha=0.3)

        return self.plot_to_base64(fig)

    def generate_top_pages_chart(self, top_k: int = 10) -> str:
        """
        Generate bar chart of top pages by PageRank.

        Args:
            top_k: Number of top pages

        Returns:
            Base64 encoded image string
        """
        if not self.pagerank:
            return None

        top_pages = self.pagerank.get_top_pages(top_k)

        if not top_pages:
            return None

        # Extract URLs and scores
        urls = [url[:50] + '...' if len(url) > 50 else url for url, _ in top_pages]
        scores = [score for _, score in top_pages]

        fig, ax = plt.subplots(figsize=(12, 6))

        y_pos = np.arange(len(urls))
        ax.barh(y_pos, scores, align='center', alpha=0.7)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(urls, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel('PageRank Score')
        ax.set_title(f'Top {top_k} Pages by PageRank')
        ax.grid(True, alpha=0.3, axis='x')

        plt.tight_layout()

        return self.plot_to_base64(fig)

    def generate_graph_stats_chart(self, graph_stats: Dict) -> str:
        """
        Generate chart showing graph statistics.

        Args:
            graph_stats: Dictionary with graph statistics

        Returns:
            Base64 encoded image string
        """
        if not graph_stats:
            return None

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Stats summary
        ax = axes[0, 0]
        ax.axis('off')
        stats_text = f"""
        Graph Statistics

        Nodes: {graph_stats.get('num_nodes', 0)}
        Edges: {graph_stats.get('num_edges', 0)}

        Avg Out-Degree: {graph_stats.get('avg_out_degree', 0):.2f}
        Max Out-Degree: {graph_stats.get('max_out_degree', 0)}

        Avg In-Degree: {graph_stats.get('avg_in_degree', 0):.2f}
        Max In-Degree: {graph_stats.get('max_in_degree', 0)}

        Dangling Nodes: {graph_stats.get('dangling_nodes', 0)}
        """
        ax.text(0.1, 0.5, stats_text, fontsize=12, family='monospace',
                verticalalignment='center')

        # PageRank stats
        if self.pagerank:
            pr_stats = self.pagerank.get_pagerank_stats()

            ax = axes[0, 1]
            ax.axis('off')
            pr_text = f"""
            PageRank Statistics

            Pages: {pr_stats.get('num_pages', 0)}
            Iterations: {pr_stats.get('num_iterations', 0)}

            Min Score: {pr_stats.get('min_score', 0):.6f}
            Max Score: {pr_stats.get('max_score', 0):.6f}
            Mean Score: {pr_stats.get('mean_score', 0):.6f}
            Median Score: {pr_stats.get('median_score', 0):.6f}
            Std Dev: {pr_stats.get('std_score', 0):.6f}
            """
            ax.text(0.1, 0.5, pr_text, fontsize=12, family='monospace',
                    verticalalignment='center')

        # Index stats
        if self.index:
            index_stats = self.index.get_index_stats()

            ax = axes[1, 0]
            ax.axis('off')
            index_text = f"""
            Index Statistics

            Total Entries: {index_stats.get('total_entries', 0)}
            Unique Words: {index_stats.get('unique_words', 0)}
            Documents: {index_stats.get('total_documents', 0)}

            Avg Doc Length: {index_stats.get('avg_doc_length', 0):.1f}
            Vocabulary Size: {index_stats.get('vocabulary_size', 0)}
            """
            ax.text(0.1, 0.5, index_text, fontsize=12, family='monospace',
                    verticalalignment='center')

        # Remove empty subplot
        axes[1, 1].axis('off')

        plt.tight_layout()

        return self.plot_to_base64(fig)

    def generate_word_frequency_chart(self, top_k: int = 20) -> str:
        """
        Generate chart of most frequent words in index.

        Args:
            top_k: Number of top words

        Returns:
            Base64 encoded image string
        """
        if not self.index:
            return None

        # Get word frequencies
        word_freq = self.index.index_df.groupby('word')['frequency'].sum()
        word_freq = word_freq.sort_values(ascending=False).head(top_k)

        fig, ax = plt.subplots(figsize=(12, 6))

        words = word_freq.index.tolist()
        freqs = word_freq.values.tolist()

        y_pos = np.arange(len(words))
        ax.barh(y_pos, freqs, align='center', alpha=0.7)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(words, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel('Total Frequency')
        ax.set_title(f'Top {top_k} Most Frequent Words')
        ax.grid(True, alpha=0.3, axis='x')

        plt.tight_layout()

        return self.plot_to_base64(fig)

    def generate_all_charts(self) -> Dict[str, str]:
        """
        Generate all analytics charts.

        Returns:
            Dictionary mapping chart names to base64 images
        """
        charts = {}

        # PageRank distribution
        pr_dist = self.generate_pagerank_distribution()
        if pr_dist:
            charts['pagerank_distribution'] = pr_dist

        # Top pages
        top_pages = self.generate_top_pages_chart()
        if top_pages:
            charts['top_pages'] = top_pages

        # Word frequency
        word_freq = self.generate_word_frequency_chart()
        if word_freq:
            charts['word_frequency'] = word_freq

        return charts
