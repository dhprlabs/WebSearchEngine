"""
PageRank algorithm implementation using power iteration.
"""
import numpy as np
from typing import Dict, List, Tuple
from search_engine.config import settings
from search_engine.ranker.graph_builder import GraphBuilder


class PageRank:
    """
    Compute PageRank scores using power iteration.

    Algorithm:
        v_{n+1} = M @ v_n

        where M = damping_factor * (A / out_degree) + (1 - damping_factor) / N

    The "Google Matrix" M includes:
    - Transition probabilities from the web graph
    - Damping factor (probability of following a link vs random jump)
    - Handling of dangling nodes (pages with no outlinks)
    """

    def __init__(self, graph_builder: GraphBuilder):
        """
        Initialize PageRank calculator.

        Args:
            graph_builder: GraphBuilder instance with adjacency matrix
        """
        self.graph = graph_builder
        self.pagerank_scores = None
        self.num_iterations = 0

    def build_transition_matrix(self) -> np.ndarray:
        """
        Build transition matrix from adjacency matrix.

        M = d * P + (1-d) * E

        where:
            P = transition probabilities (A / out_degree)
            E = teleportation matrix (uniform distribution)
            d = damping factor

        Returns:
            Transition matrix (N x N)
        """
        adjacency = self.graph.get_adjacency_matrix()
        n = adjacency.shape[0]

        # Get out degrees
        out_degrees = self.graph.get_out_degrees()

        # Handle dangling nodes (no outlinks)
        # Replace 0 out-degrees with 1 to avoid division by zero
        out_degrees_safe = np.where(out_degrees == 0, 1, out_degrees)

        # Build transition probability matrix P
        # P[i,j] = probability of going from i to j
        P = adjacency / out_degrees_safe[:, np.newaxis]

        # Handle dangling nodes by distributing to all pages uniformly
        dangling_nodes = (out_degrees == 0)
        if dangling_nodes.any():
            # For dangling nodes, set uniform transition to all pages
            P[dangling_nodes, :] = 1.0 / n

        # Build Google Matrix M
        d = settings.DAMPING_FACTOR
        teleport = (1 - d) / n

        M = d * P + teleport * np.ones((n, n))

        return M

    def compute_pagerank(self) -> np.ndarray:
        """
        Compute PageRank scores using power iteration.

        Returns:
            PageRank vector (normalized to sum to 1)
        """
        print("Computing PageRank...")

        adjacency = self.graph.get_adjacency_matrix()
        n = adjacency.shape[0]

        if n == 0:
            print("Warning: Empty graph, returning empty PageRank")
            return np.array([])

        # Build transition matrix
        M = self.build_transition_matrix()

        # Initialize PageRank uniformly
        pagerank = np.ones(n) / n

        # Power iteration
        for iteration in range(settings.MAX_ITERATIONS):
            # Compute next iteration
            pagerank_next = M.T @ pagerank

            # Normalize (should sum to 1)
            pagerank_next = pagerank_next / pagerank_next.sum()

            # Check convergence
            diff = np.linalg.norm(pagerank_next - pagerank, ord=1)

            if diff < settings.CONVERGENCE_THRESHOLD:
                print(f"PageRank converged after {iteration + 1} iterations "
                      f"(diff={diff:.2e})")
                pagerank = pagerank_next
                self.num_iterations = iteration + 1
                break

            pagerank = pagerank_next

        else:
            print(f"PageRank did not converge after {settings.MAX_ITERATIONS} "
                  f"iterations (diff={diff:.2e})")
            self.num_iterations = settings.MAX_ITERATIONS

        self.pagerank_scores = pagerank

        print(f"PageRank computed for {n} pages")
        return pagerank

    def get_pagerank_scores(self) -> np.ndarray:
        """
        Get computed PageRank scores.

        Returns:
            PageRank vector
        """
        return self.pagerank_scores

    def get_pagerank_for_url(self, url: str) -> float:
        """
        Get PageRank score for a specific URL.

        Args:
            url: URL to query

        Returns:
            PageRank score or 0.0 if not found
        """
        if self.pagerank_scores is None:
            return 0.0

        node_id = self.graph.get_url_id(url)
        if node_id == -1:
            return 0.0

        return float(self.pagerank_scores[node_id])

    def get_top_pages(self, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Get pages with highest PageRank scores.

        Args:
            top_k: Number of top pages to return

        Returns:
            List of (url, score) tuples
        """
        if self.pagerank_scores is None:
            return []

        # Get top k indices
        top_indices = np.argsort(self.pagerank_scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            url = self.graph.get_id_url(idx)
            score = float(self.pagerank_scores[idx])
            results.append((url, score))

        return results

    def get_pagerank_stats(self) -> dict:
        """
        Get statistics about PageRank distribution.

        Returns:
            Dictionary with PageRank statistics
        """
        if self.pagerank_scores is None:
            return {}

        stats = {
            'num_pages': len(self.pagerank_scores),
            'num_iterations': self.num_iterations,
            'min_score': float(self.pagerank_scores.min()),
            'max_score': float(self.pagerank_scores.max()),
            'mean_score': float(self.pagerank_scores.mean()),
            'median_score': float(np.median(self.pagerank_scores)),
            'std_score': float(self.pagerank_scores.std())
        }

        return stats

    def get_pagerank_dict(self) -> Dict[str, float]:
        """
        Get PageRank scores as URL -> score dictionary.

        Returns:
            Dictionary mapping URLs to PageRank scores
        """
        if self.pagerank_scores is None:
            return {}

        pagerank_dict = {}
        for node_id, score in enumerate(self.pagerank_scores):
            url = self.graph.get_id_url(node_id)
            pagerank_dict[url] = float(score)

        return pagerank_dict
