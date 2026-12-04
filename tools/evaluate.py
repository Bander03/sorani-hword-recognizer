"""Character and word error rate (CER, WER) of the recognizer on labelled images.

Any labelled images, as a CSV file with the columns path,label (paths are relative to the folder of the CSV file,
or absolute):
  python tools/evaluate.py --csv my_test.csv [--seeds 1] [--lexicon-file words.txt [--strict]]

Test sets of the Sorani-HWord experiments (needs the dataset images and the split file of those experiments,
which is available from the authors on request; see README "Accuracy"):
  python tools/evaluate.py --root ".../images_grayscale" --split split.json --set I

CER = total edit distance / total reference characters; WER = share of images whose reading differs from the
label. Both are computed on the internal spelling (see sorani_hwr.text.normalize). The script stops if images
are missing, so a wrong path cannot produce a misleading score.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from sorani_hwr.preprocess import read_image  # noqa: E402
from sorani_hwr.recognizer import Recognizer, _levenshtein  # noqa: E402
from sorani_hwr.text import normalize  # noqa: E402

EXPECTED = {"A": 4236, "B": 463, "I": 4699, "B2": 4608}   # image counts in the Sorani-HWord experiments


def load_csv(path):
    path = Path(path)
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"path", "label"} <= set(rows[0]):
        sys.exit("the CSV needs the columns path,label")
    return [(str(Path(r["path"]) if Path(r["path"]).is_absolute() else path.parent / r["path"]), r["label"])
            for r in rows]


def load_split(root, split, which):
    root = Path(root)
    sp = json.loads(Path(split).read_text(encoding="utf-8"))
    unseen = {normalize(w) for w in sp["unseen_words"]}
    if which in ("A", "B", "I"):
        forms = set(sp["test_writers"])
    else:
        forms = set(sp["train_writers"]) | set(sp["val_writers"]) | set(sp["test_writers"])
    items = []
    with open(root / "manifest.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["form_id"] not in forms:
                continue
            lab = normalize(r["ground_truth"])
            held_out = lab in unseen
            if (which == "A" and held_out) or (which in ("B", "B2") and not held_out):
                continue
            items.append((str(root / r["form_id"] / Path(r["grayscale_path"].replace("\\", "/")).name), lab))
    return items


def score(pairs):
    """pairs: (prediction, reference) in internal spelling -> dict with counts and rates."""
    ce = cn = we = 0
    for pred, ref in pairs:
        d = _levenshtein(pred, ref)
        ce += d
        cn += len(ref)
        we += d > 0
    n = len(pairs)
    return dict(images=n, ref_chars=cn, char_edits=ce, word_errors=we,
                cer=100 * ce / cn if cn else math.nan, wer=100 * we / n if n else math.nan)


def main(argv=None):
    ap = argparse.ArgumentParser(description="CER and WER of the recognizer on labelled images.")
    ap.add_argument("--csv", help="CSV file with columns path,label")
    ap.add_argument("--root", help="images_grayscale folder of the dataset (with manifest.csv)")
    ap.add_argument("--split", help="split file of the Sorani-HWord experiments")
    ap.add_argument("--set", default="I", choices=["A", "B", "I", "B2"],
                    help="A: unseen writers; B: held-out words of unseen writers; I: A+B; "
                         "B2: held-out words, mostly seen writers")
    ap.add_argument("--weights")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--lexicon-file", help="word list for word-list decoding")
    ap.add_argument("--strict", action="store_true", help="only words from the word list")
    ap.add_argument("--penalty", type=float, default=20.0)
    ap.add_argument("--device")
    ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N images (for a quick test)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--json", help="also write the counts and rates to this JSON file")
    a = ap.parse_args(argv)
    if bool(a.csv) == bool(a.root):
        ap.error("give either --csv or --root with --split")
    if a.root and not a.split:
        ap.error("--root needs --split")
    if a.strict and not a.lexicon_file:
        ap.error("--strict needs --lexicon-file")

    items = load_csv(a.csv) if a.csv else load_split(a.root, a.split, a.set)
    missing = [p for p, _ in items if not Path(p).is_file()]
    if missing:
        sys.exit(f"{len(missing)} of {len(items)} images not found, e.g. {missing[0]}; check the paths")
    if not a.csv and not a.limit and len(items) != EXPECTED[a.set]:
        print(f"warning: {len(items)} images, but Test {a.set} of the Sorani-HWord experiments has "
              f"{EXPECTED[a.set]}; check the dataset version and split file", file=sys.stderr)
    if a.limit:
        items = items[:a.limit]
    if not items:
        sys.exit("no images to evaluate")

    rec = Recognizer(a.weights, device=a.device, seeds=a.seeds, lexicon_path=a.lexicon_file)
    charset = set(rec.charset)
    outside = sum(1 for _, lab in items if any(c not in charset for c in normalize(lab)))
    pen = math.inf if a.strict else a.penalty
    pairs = []
    for i in range(0, len(items), a.batch):
        chunk = items[i:i + a.batch]
        imgs = [read_image(p) for p, _ in chunk]
        bad = [p for (p, _), im in zip(chunk, imgs) if im is None]
        if bad:
            sys.exit(f"cannot read image {bad[0]}")
        res = rec.recognize(imgs, use_lexicon=rec.lexicon is not None, penalty=pen, batch_size=a.batch)
        pairs += [(r["raw"], normalize(lab)) for (_, lab), r in zip(chunk, res)]
        print(f"\r{min(i + a.batch, len(items))}/{len(items)}", end="", file=sys.stderr)
    print(file=sys.stderr)
    s = score(pairs)
    s.update(models=sorted(rec.models), device=str(rec.device), word_list=len(rec.lexicon) if rec.lexicon else 0,
             strict=a.strict, set=None if a.csv else a.set, labels_outside_charset=outside)
    print(f"images {s['images']} | models {s['models']} | word list {s['word_list']} words, strict {a.strict} | "
          f"char edits {s['char_edits']} / {s['ref_chars']} | word errors {s['word_errors']} | "
          f"CER {s['cer']:.2f}% | WER {s['wer']:.2f}%")
    if outside:
        print(f"note: {outside} labels contain characters the model cannot output", file=sys.stderr)
    if a.json:
        Path(a.json).write_text(json.dumps(s, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
