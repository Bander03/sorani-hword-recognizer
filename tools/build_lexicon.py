"""Builds a word list for the recognizer from a CSV manifest (e.g. the Sorani-HWord manifest) or a text file.

  python tools/build_lexicon.py --manifest path/to/manifest.csv --out lexicon/sorani_hword_words.txt
  python tools/build_lexicon.py --manifest words.csv --column word --out my_words.txt

Words are written in their original spelling, one per line, without duplicates (two spellings with the same
internal form count as one word; the first is kept). Entries with characters outside the 33 Sorani letters or
with more than one word are reported and skipped.
"""
import argparse
import csv
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from sorani_hwr.text import normalize  # noqa: E402
from sorani_hwr.weights import load_config  # noqa: E402


def build(words, charset):
    """Returns (kept words in original spelling, skipped words)."""
    cs = set(charset)
    seen, kept, skipped = set(), [], []
    for w in words:
        w = unicodedata.normalize("NFC", str(w).strip())
        if not w:
            continue
        if any(ch.isspace() for ch in w):            # one word per entry
            skipped.append(w)
            continue
        n = normalize(w)
        if not n or not all(c in cs for c in n):
            skipped.append(w)
            continue
        if n not in seen:
            seen.add(n)
            kept.append(w)
    return sorted(kept, key=normalize), skipped


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True, help="CSV file with a column of words, or a .txt file")
    ap.add_argument("--column", default="ground_truth", help="CSV column with the words (default: ground_truth)")
    ap.add_argument("--out", default="lexicon/sorani_hword_words.txt")
    a = ap.parse_args(argv)
    src = Path(a.manifest)
    if src.suffix.lower() == ".txt":
        words = [ln.split()[0] for ln in src.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    else:
        with open(src, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if a.column not in (reader.fieldnames or []):
                sys.exit(f"column {a.column!r} not found; columns are: {', '.join(reader.fieldnames or [])}")
            words = [r[a.column] for r in reader]
    kept, skipped = build(words, load_config()["charset"])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(kept) + "\n", encoding="utf-8")
    print(f"{len(kept):,} words -> {out}")
    if skipped:
        print(f"{len(set(skipped)):,} words skipped (characters outside the 33 Sorani letters), e.g. "
              + ", ".join(sorted(set(skipped))[:5]))


if __name__ == "__main__":
    main()
