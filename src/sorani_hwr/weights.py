"""Finding, checking and downloading the trained weights.

The weight files are release assets of the GitHub repository (about 65 MB each). They are looked for in:
  1. the folder given by the caller (--weights),
  2. the folder in the environment variable SORANI_HWR_WEIGHTS,
  3. weights/ in the current folder, then weights/ of a source checkout (next to src/),
  4. the user's cache folder (~/.cache/sorani-hwr/weights, or %LOCALAPPDATA%\\sorani-hwr\\weights on Windows),
     where `sorani-hwr-weights` downloads them by default.
"""
import argparse
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

REPO = "Bander03/sorani-hword-recognizer"
PACKAGE_CONFIG = Path(__file__).resolve().parent / "data" / "config.json"
CHECKOUT_WEIGHTS = Path(__file__).resolve().parents[2] / "weights"


def cache_dir():
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return base / "sorani-hwr" / "weights"
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "sorani-hwr" / "weights"


def load_config(weights_dir=None):
    """config.json of the weights folder if present, else the copy shipped with the package."""
    if weights_dir is not None:
        p = Path(weights_dir) / "config.json"
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
    return json.loads(PACKAGE_CONFIG.read_text(encoding="utf-8"))


def _has_any_weights(folder, cfg):
    return any((Path(folder) / m["file"]).is_file() for m in cfg["models"])


def find_weights_dir(explicit=None):
    """Returns the first folder that contains at least one weight file (explicit folder is returned as given)."""
    if explicit:
        return Path(explicit)
    cfg = load_config()
    for cand in (os.environ.get("SORANI_HWR_WEIGHTS"), Path.cwd() / "weights", CHECKOUT_WEIGHTS, cache_dir()):
        if cand and Path(cand).is_dir() and _has_any_weights(cand, cfg):
            return Path(cand)
    return CHECKOUT_WEIGHTS if CHECKOUT_WEIGHTS.is_dir() else cache_dir()


def _checkout_or_cwd(*parts):
    """Path in the current folder, else in the source checkout; None if neither exists."""
    for base in (Path.cwd(), CHECKOUT_WEIGHTS.parent):
        p = base.joinpath(*parts)
        if p.exists():
            return p
    return None


def default_lexicon():
    """lexicon/sorani_hword_words.txt in the current folder or the source checkout, if present."""
    return _checkout_or_cwd("lexicon", "sorani_hword_words.txt")


def default_examples():
    """examples/ in the current folder or the source checkout, if present."""
    return _checkout_or_cwd("examples")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(weights_dir, cfg=None):
    """Returns {file: 'ok' | 'missing' | 'checksum mismatch'} for every model in the config."""
    cfg = cfg or load_config(weights_dir)
    out = {}
    for m in cfg["models"]:
        p = Path(weights_dir) / m["file"]
        if not p.is_file():
            out[m["file"]] = "missing"
        elif "sha256" in m and sha256(p) != m["sha256"]:
            out[m["file"]] = "checksum mismatch"
        else:
            out[m["file"]] = "ok"
    return out


def download(dest=None, timeout=60, quiet=False):
    """Downloads missing or damaged weight files into dest (default: user cache folder) and checks them.

    Files that are already present and correct are kept. Returns the folder. Raises RuntimeError on failure.
    """
    cfg = load_config()
    dest = Path(dest) if dest else cache_dir()
    dest.mkdir(parents=True, exist_ok=True)
    tag = cfg.get("weights_release", "v" + cfg.get("version", "1.1.0"))
    status = check(dest, cfg)
    for m in cfg["models"]:
        if status[m["file"]] == "ok":
            if not quiet:
                print(f"{m['file']}: already present")
            continue
        url = f"https://github.com/{REPO}/releases/download/{tag}/{m['file']}"
        tmp = dest / (m["file"] + ".part")
        if not quiet:
            print(f"downloading {url}")
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r, open(tmp, "wb") as f:
                total = int(r.headers.get("Content-Length") or 0)
                done = 0
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if total and not quiet:
                        print(f"\r  {done * 100 // total:3d}%", end="", flush=True)
        except BaseException as e:                     # network errors, IncompleteRead, Ctrl+C: no .part left
            if tmp.exists():
                tmp.unlink()
            if isinstance(e, KeyboardInterrupt):
                raise
            raise RuntimeError(f"{m['file']}: download failed ({type(e).__name__}: {e}). "
                               "Check the internet connection and try again.")
        if not quiet:
            print()
        if sha256(tmp) != m["sha256"]:
            tmp.unlink()
            raise RuntimeError(f"{m['file']}: checksum does not match, download discarded. Please try again.")
        tmp.replace(dest / m["file"])
        if not quiet:
            print(f"{m['file']}: ok")
    return dest


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sorani-hwr-weights",
                                 description="Download and check the trained weights of Sorani-HWord Recognizer.")
    ap.add_argument("--dest", help=f"target folder (default: {cache_dir()})")
    ap.add_argument("--check", action="store_true", help="only check the files, do not download")
    a = ap.parse_args(argv)
    dest = Path(a.dest) if a.dest else (find_weights_dir() if a.check else cache_dir())
    if a.check:
        status = check(dest)
        for f, s in status.items():
            print(f"{dest / f}: {s}")
        sys.exit(0 if all(s == "ok" for s in status.values()) else 1)
    try:
        download(dest)
    except RuntimeError as e:
        sys.exit(str(e))
    print(f"weights ready in {dest}")


if __name__ == "__main__":
    main()
