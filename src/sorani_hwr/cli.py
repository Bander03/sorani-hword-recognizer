"""Command-line recognition.

  sorani-hwr word1.png word2.jpg
  sorani-hwr images_folder --lexicon-file words.txt --output results.csv
  sorani-hwr images_folder --output results.jsonl --review-below 0.8
(`python -m sorani_hwr` works the same way.)
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

from . import __version__
from .preprocess import read_image
from .recognizer import Recognizer
from .weights import default_lexicon

EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
FIELDS = ["file", "prediction", "confidence", "share", "agreement", "in_word_list", "needs_review", "no_list_word",
          "fallback", "candidates", "model_readings", "error"]


def collect(inputs):
    """Expands folders (recursively, image extensions only); keeps files as given, also missing ones."""
    files = []
    for p in map(Path, inputs):
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in EXT)
        else:
            files.append(p)
    return files


def row(path, r=None, error=""):
    if r is None:
        return dict(file=str(path), prediction="", confidence="", share="", agreement="", in_word_list="",
                    needs_review="", no_list_word="", fallback="", candidates="", model_readings="", error=error)
    return dict(file=str(path), prediction=r["text"], confidence=r["confidence"], share=r["share"],
                agreement=f"{r['agreement']}/{r['n_models']}",
                in_word_list="" if r["in_lexicon"] is None else int(r["in_lexicon"]),
                needs_review=int(r["needs_review"]), no_list_word=int(r["no_list_word"]), fallback=r["fallback"],
                candidates=" | ".join(f"{c['text']}:{c['share']}" for c in r["candidates"]),
                model_readings=" | ".join(f"{s}:{g}" for s, g in r["greedy"].items()), error="")


class Writer:
    """Writes rows as they are produced to .csv, .tsv, .json (list) or .jsonl, chosen by the file extension."""

    def __init__(self, path):
        self.path = Path(path) if path else None
        self.kind = self.path.suffix.lower() if self.path else None
        self.rows = []
        self.fh = None
        if self.path is None:
            return
        if self.kind not in (".csv", ".tsv", ".json", ".jsonl"):
            raise SystemExit(f"unsupported output format {self.kind!r}: use .csv, .tsv, .json or .jsonl")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.kind in (".csv", ".tsv"):
            self.fh = open(self.path, "w", encoding="utf-8-sig", newline="")
            self.csv = csv.DictWriter(self.fh, FIELDS, delimiter="\t" if self.kind == ".tsv" else ",")
            self.csv.writeheader()
        elif self.kind == ".jsonl":
            self.fh = open(self.path, "w", encoding="utf-8")

    def write(self, d):
        if self.path is None:
            return
        if self.kind in (".csv", ".tsv"):
            self.csv.writerow(d)
            self.fh.flush()
        elif self.kind == ".jsonl":
            self.fh.write(json.dumps(d, ensure_ascii=False) + "\n")
            self.fh.flush()
        else:
            self.rows.append(d)

    def close(self):
        if self.path is None:
            return
        if self.kind == ".json":
            self.path.write_text(json.dumps(self.rows, ensure_ascii=False, indent=1), encoding="utf-8")
        elif self.fh:
            self.fh.close()


def build_parser():
    ap = argparse.ArgumentParser(prog="sorani-hwr", description="Recognise handwritten Sorani word images.",
                                 allow_abbrev=False)
    ap.add_argument("inputs", nargs="+", help="image files or folders (searched recursively)")
    ap.add_argument("--weights", help="folder with the weight files (default: found automatically)")
    ap.add_argument("--seeds", type=int, nargs="+", help="models to use, e.g. --seeds 1 (default: all = ensemble)")
    ap.add_argument("--lexicon-file", help="word list (UTF-8, one word per line); enables word-list decoding")
    ap.add_argument("--lexicon", action="store_true",
                    help="use the default word list lexicon/sorani_hword_words.txt (see lexicon/README.md)")
    ap.add_argument("--strict", action="store_true", help="return only words from the word list")
    ap.add_argument("--penalty", type=float, default=20.0,
                    help="preference for list words: penalty for strings outside the list (default 20)")
    ap.add_argument("--review-below", type=float, metavar="C",
                    help="flag results whose confidence is below C (0-1) for human checking")
    ap.add_argument("--topk", type=int, default=5, help="number of candidates to report (default 5)")
    ap.add_argument("--device", help="cpu or cuda (default: automatic)")
    ap.add_argument("--batch", type=int, default=32, help="images per batch (does not change the results)")
    ap.add_argument("--output", "--csv", dest="output",
                    help="write the results to this file (.csv, .tsv, .json or .jsonl)")
    ap.add_argument("--quiet", action="store_true", help="do not print results or progress")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return ap


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):            # Sorani text on Windows consoles and redirected output
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.lexicon and not a.lexicon_file:
        a.lexicon_file = default_lexicon()
        if a.lexicon_file is None:
            ap.error("--lexicon: lexicon/sorani_hword_words.txt not found (see lexicon/README.md), "
                     "or give a list with --lexicon-file")
    if a.strict and not a.lexicon_file:
        ap.error("--strict needs a word list (--lexicon-file or --lexicon)")
    if a.topk < 1 or a.batch < 1:
        ap.error("--topk and --batch must be at least 1")
    if a.output and Path(a.output).suffix.lower() not in (".csv", ".tsv", ".json", ".jsonl"):
        ap.error("--output must end in .csv, .tsv, .json or .jsonl")
    if a.review_below is not None and not 0 <= a.review_below <= 1:
        ap.error("--review-below must be between 0 and 1")
    if math.isnan(a.penalty) or a.penalty < 0:
        ap.error("--penalty must be a number >= 0")
    files = collect(a.inputs)
    if not files:
        ap.error("no images found")
    try:
        rec = Recognizer(a.weights, device=a.device, seeds=a.seeds, lexicon_path=a.lexicon_file)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"error: {e}")
    if rec.lexicon is not None and not a.quiet:
        print(f"word list: {len(rec.lexicon):,} words"
              + (f", {rec.lexicon.skipped:,} entries skipped (not Sorani letters, or more than one word)"
                 if rec.lexicon.skipped else ""), file=sys.stderr)
        if not len(rec.lexicon):
            sys.exit("error: the word list contains no usable Sorani words")
    use_lex = rec.lexicon is not None
    pen = math.inf if a.strict else a.penalty
    out = Writer(a.output)
    n_ok = n_err = 0
    try:
        for i in range(0, len(files), a.batch):
            chunk = files[i:i + a.batch]
            imgs, ok = [], []
            for f in chunk:
                im = read_image(f) if f.is_file() else None
                if im is None:
                    msg = "file not found" if not f.exists() else "cannot read this file as an image"
                    out.write(row(f, error=msg))
                    n_err += 1
                    if not a.quiet:
                        print(f"{f}\t[{msg}]")
                    continue
                imgs.append(im)
                ok.append(f)
            if imgs:
                try:
                    results = rec.recognize(imgs, use_lexicon=use_lex, penalty=pen, topk=a.topk,
                                            review_below=a.review_below, batch_size=a.batch)
                except Exception:                     # noqa: BLE001 - retry one by one, report the failing files
                    results = []
                    for im in imgs:
                        try:
                            results.append(rec.recognize([im], use_lexicon=use_lex, penalty=pen, topk=a.topk,
                                                         review_below=a.review_below)[0])
                        except Exception as e:        # noqa: BLE001
                            results.append(e)
                for f, r in zip(ok, results):
                    if isinstance(r, Exception):
                        out.write(row(f, error=f"recognition failed: {type(r).__name__}"))
                        n_err += 1
                        if not a.quiet:
                            print(f"{f}\t[recognition failed: {type(r).__name__}]")
                        continue
                    out.write(row(f, r))
                    n_ok += 1
                    if not a.quiet:
                        flag = "  [no list word]" if r["no_list_word"] else ("  [check]" if r["needs_review"] else "")
                        print(f"{f}\t{r['text']}{flag}")
            if not a.quiet and len(files) > a.batch:
                print(f"{min(i + a.batch, len(files))}/{len(files)} images", file=sys.stderr)
    finally:
        out.close()
    if a.output and not a.quiet:
        print(f"wrote {a.output} ({n_ok} recognised, {n_err} not readable)")
    return 0 if n_ok else 1


if __name__ == "__main__":
    sys.exit(main())
