"""Starts the web application from a source checkout: python app.py [--port 8000 --device cpu ...]

Same as the installed command `sorani-hwr-app`.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from sorani_hwr.web import main  # noqa: E402

if __name__ == "__main__":
    main()
