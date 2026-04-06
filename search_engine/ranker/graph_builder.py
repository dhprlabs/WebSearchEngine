"""
Graph builder for PageRank computation.
"""
import numpy as np
from typing import List, Dict, Tuple


class GraphBuilder:
    """Build web graph from crawled pages."""

    def __init__(self):
        """Initialize graph builder."""
        self.url_to_id = {}
        self.id_to_url = {}
        self.adjacency_matrix = None
        self.num_nodes = 0

    def build_graph(self, crawled_pages: List[dict]) -> np.ndarray:
        """
        Build adjacency matrix from crawled pages.

        Args:
            crawled_pages: List of page data with 'url' and 'links'

        Returns:
            Adjacency matrix (N x N) where A[i,j] = 1 if page i links to page j
        """
        print("Building web graph...")

        # Collect all URLs (both pages and their links)
        all_urls = set()

        for page in crawled_pages:
            all_urls.add(page['url'])
            all_urls.update(page['links'])

        # Create URL -> ID mapping
        self.num_nodes = len(all_urls)
        for idx, url in enumerate(sorted(all_urls)):
            self.url_to_id[url] = idx
            self.id_to_url[idx] = url

        # Initialize adjacency matrix
        self.adjacency_matrix = np.zeros((self.num_nodes, self.num_nodes))

        # Build edges
        for page in crawled_pages:
            source_url = page['url']
            source_id = self.url_to_id[source_url]

            for link in page['links']:
                if link in self.url_to_id:
                    target_id = self.url_to_id[link]
                    self.adjacency_matrix[source_id, target_id] = 1

        print(f"Graph built: {self.num_nodes} nodes, "
              f"{int(self.adjacency_matrix.sum())} edges")

        return self.adjacency_matrix

    def get_adjacency_matrix(self) -> np.ndarray:
        """
        Get the adjacency matrix.

        Returns:
            Adjacency matrix
        """
        return self.adjacency_matrix

    def get_out_degrees(self) -> np.ndarray:
        """
        Get out-degree for each node.

        Returns:
            Array of out-degrees
        """
        return self.adjacency_matrix.sum(axis=1)

    def get_url_id(self, url: str) -> int:
        """
        Get numeric ID for URL.

        Args:
            url: URL string

        Returns:
            Numeric ID or -1 if not found
        """
        return self.url_to_id.get(url, -1)

    def get_id_url(self, node_id: int) -> str:
        """
        Get URL for numeric ID.

        Args:
            node_id: Numeric ID

        Returns:
            URL string or empty string if not found
        """
        return self.id_to_url.get(node_id, '')

    def get_graph_stats(self) -> dict:
        """
        Get statistics about the graph.

        Returns:
            Dictionary with graph statistics
        """
        if self.adjacency_matrix is None:
            return {}

        out_degrees = self.get_out_degrees()
        in_degrees = self.adjacency_matrix.sum(axis=0)

        stats = {
            'num_nodes': self.num_nodes,
            'num_edges': int(self.adjacency_matrix.sum()),
            'avg_out_degree': float(out_degrees.mean()),
            'avg_in_degree': float(in_degrees.mean()),
            'max_out_degree': int(out_degrees.max()),
            'max_in_degree': int(in_degrees.max()),
            'dangling_nodes': int((out_degrees == 0).sum())
        }

        return stats

    def get_top_linked_pages(self, top_k: int = 10) -> List[Tuple[str, int]]:
        """
        Get pages with most incoming links.

        Args:
            top_k: Number of top pages to return

        Returns:
            List of (url, in_degree) tuples
        """
        if self.adjacency_matrix is None:
            return []

        in_degrees = self.adjacency_matrix.sum(axis=0)

        # Get top k indices
        top_indices = np.argsort(in_degrees)[::-1][:top_k]

        results = []
        for idx in top_indices:
            url = self.id_to_url[idx]
            degree = int(in_degrees[idx])
            results.append((url, degree))

        return results
