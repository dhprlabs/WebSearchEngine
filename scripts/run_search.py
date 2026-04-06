#!/usr/bin/env python3
"""
Run the search engine Flask web application.
"""
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from search_engine.web.app import create_app
from search_engine.web.routes import init_routes
from search_engine.config import settings


def main():
    """Start Flask web server."""
    print("=" * 70)
    print("SEARCH ENGINE WEB SERVER")
    print("=" * 70)
    print()

    # Create Flask app
    app = create_app()

    if app is None:
        print("\nFailed to initialize search engine.")
        print("Make sure to run 'python scripts/build_index.py' first.")
        return 1

    # Initialize routes
    init_routes(app)

    print("Starting web server...")
    print(f"Server running at: http://{settings.FLASK_HOST}:{settings.FLASK_PORT}")
    print("\nPress Ctrl+C to stop the server")
    print()

    # Run Flask app
    app.run(
        host=settings.FLASK_HOST,
        port=settings.FLASK_PORT,
        debug=settings.FLASK_DEBUG
    )

    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n\nServer stopped.")
        sys.exit(0)
