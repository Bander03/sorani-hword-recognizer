"""Downloads the trained weights into weights/ of this checkout and checks their SHA-256 sums.

  python tools/download_weights.py            # files already present and correct are kept
Same as the installed command `sorani-hwr-weights --dest weights`.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from sorani_hwr.weights import main  # noqa: E402

if __name__ == "__main__":
    main(["--dest", str(ROOT / "weights")] + sys.argv[1:])
