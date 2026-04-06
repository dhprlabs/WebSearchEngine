"""
Text processing utilities for cleaning and tokenizing text.
"""
import re
import string
from typing import List, Set
from search_engine.config import settings


class TextProcessor:
    """Process and clean text for indexing."""

    def __init__(self):
        """Initialize the text processor with stopwords."""
        self.stopwords = self._load_stopwords()

    def _load_stopwords(self) -> Set[str]:
        """Load English stopwords."""
        try:
            import nltk
            try:
                from nltk.corpus import stopwords
                return set(stopwords.words('english'))
            except LookupError:
                # NLTK data not downloaded yet
                print("Warning: NLTK stopwords not found. Using basic stopword list.")
                return self._get_basic_stopwords()
        except ImportError:
            print("Warning: NLTK not installed. Using basic stopword list.")
            return self._get_basic_stopwords()

    def _get_basic_stopwords(self) -> Set[str]:
        """Return a basic set of common English stopwords."""
        return {
            'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from',
            'has', 'he', 'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the',
            'to', 'was', 'will', 'with', 'the', 'this', 'but', 'they', 'have',
            'had', 'what', 'when', 'where', 'who', 'which', 'why', 'how'
        }

    def clean_text(self, text: str) -> str:
        """
        Clean text by removing extra whitespace and normalizing.

        Args:
            text: Raw text string

        Returns:
            Cleaned text string
        """
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove leading/trailing whitespace
        text = text.strip()
        return text

    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words.

        Args:
            text: Input text string

        Returns:
            List of tokens
        """
        # Convert to lowercase
        text = text.lower()

        # Remove punctuation and split
        # Keep only alphanumeric characters and spaces
        text = re.sub(f'[{re.escape(string.punctuation)}]', ' ', text)

        # Split and filter
        tokens = text.split()

        # Filter by length
        tokens = [
            token for token in tokens
            if settings.MIN_WORD_LENGTH <= len(token) <= settings.MAX_WORD_LENGTH
        ]

        return tokens

    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """
        Remove stopwords from token list.

        Args:
            tokens: List of tokens

        Returns:
            Filtered list of tokens
        """
        return [token for token in tokens if token not in self.stopwords]

    def stem(self, tokens: List[str]) -> List[str]:
        """
        Apply stemming to tokens (optional feature).

        Args:
            tokens: List of tokens

        Returns:
            List of stemmed tokens
        """
        try:
            from nltk.stem import PorterStemmer
            stemmer = PorterStemmer()
            return [stemmer.stem(token) for token in tokens]
        except (ImportError, LookupError):
            # If NLTK is not available, return tokens as-is
            return tokens

    def process(self, text: str, remove_stopwords: bool = True,
                stem: bool = False) -> List[str]:
        """
        Complete text processing pipeline.

        Args:
            text: Raw text input
            remove_stopwords: Whether to remove stopwords
            stem: Whether to apply stemming

        Returns:
            List of processed tokens
        """
        # Clean and tokenize
        text = self.clean_text(text)
        tokens = self.tokenize(text)

        # Remove stopwords
        if remove_stopwords:
            tokens = self.remove_stopwords(tokens)

        # Apply stemming
        if stem:
            tokens = self.stem(tokens)

        return tokens

    def get_word_positions(self, text: str, remove_stopwords: bool = True) -> dict:
        """
        Get word positions in text for phrase searching.

        Args:
            text: Raw text input
            remove_stopwords: Whether to filter stopwords

        Returns:
            Dictionary mapping words to their positions
        """
        text = self.clean_text(text)
        text_lower = text.lower()

        # Tokenize without losing position information
        words = []
        positions = {}

        # Simple word boundary detection
        word_pattern = re.compile(r'\b\w+\b')
        for match in word_pattern.finditer(text_lower):
            word = match.group()
            pos = match.start()

            # Apply same filters as tokenize
            if settings.MIN_WORD_LENGTH <= len(word) <= settings.MAX_WORD_LENGTH:
                if not remove_stopwords or word not in self.stopwords:
                    if word not in positions:
                        positions[word] = []
                    positions[word].append(pos)

        return positions
