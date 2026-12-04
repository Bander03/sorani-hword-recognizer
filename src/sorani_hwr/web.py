"""Web application: recognise handwritten Sorani words in the browser.

  sorani-hwr-app                      # http://127.0.0.1:7860
  sorani-hwr-app --port 8000 --device cpu --seeds 1
The server runs on your own computer. Uploaded images are processed in memory or in temporary files of the web
server and are not kept after processing.
"""
import argparse
import base64
import math
import os
from pathlib import Path

import cv2
from flask import Flask, jsonify, request, send_from_directory
from werkzeug.exceptions import HTTPException

from . import __version__
from .preprocess import decode_image_bytes
from .recognizer import Recognizer
from .weights import default_examples, default_lexicon

PKG = Path(__file__).resolve().parent
MAX_FILES = 64
MAX_WORDLIST_BYTES = 5 * 1024 * 1024
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def png_data_url(img):
    ok, buf = cv2.imencode(".png", img)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


def create_app(recognizer, examples=None):
    """Returns the Flask app for a loaded Recognizer (examples: optional folder of example images)."""
    app = Flask(__name__, static_folder=str(PKG / "static"), static_url_path="/static")
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024
    app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
    rec = recognizer
    ex_dir = Path(examples).resolve() if examples and Path(examples).is_dir() else None

    @app.route("/")
    def index():
        return send_from_directory(app.static_folder, "index.html")

    @app.route("/api/info")
    def info():
        d = rec.info()
        d.pop("missing", None)
        d["version"] = __version__
        return jsonify(d)

    @app.route("/api/recognize", methods=["POST"])
    def recognize():
        all_files = request.files.getlist("images")
        if not all_files:
            return jsonify(error="no images received"), 400
        files = all_files[:MAX_FILES]
        mode = request.form.get("models", "ensemble")
        if mode == "ensemble":
            seeds = None
        else:
            try:
                seeds = [int(mode)]
            except ValueError:
                return jsonify(error=f"unknown model choice: {mode!r}"), 400
            if seeds[0] not in rec.models:
                return jsonify(error=f"model {seeds[0]} is not loaded"), 400
        lex_mode = request.form.get("lexicon", "off")
        if lex_mode not in ("off", "prefer", "strict"):
            return jsonify(error=f"unknown word-list setting: {lex_mode!r}"), 400
        try:
            penalty = float(request.form.get("penalty", 20))
        except ValueError:
            return jsonify(error="penalty must be a number"), 400
        if math.isnan(penalty) or not 0 <= penalty <= 1000:
            return jsonify(error="penalty must be between 0 and 1000"), 400
        review_below = request.form.get("review_below")
        try:
            review_below = float(review_below) if review_below not in (None, "") else None
        except ValueError:
            return jsonify(error="review_below must be a number"), 400
        if review_below is not None and not 0 <= review_below <= 1:
            return jsonify(error="review_below must be between 0 and 1"), 400

        lexicon = None
        wl = request.files.get("wordlist")
        if wl is not None and wl.filename:
            data = wl.read(MAX_WORDLIST_BYTES + 1)
            if len(data) > MAX_WORDLIST_BYTES:
                return jsonify(error="word list too large (limit 5 MB)"), 400
            try:
                text = data.decode("utf-8-sig")
            except UnicodeDecodeError:
                return jsonify(error="the word list must be a UTF-8 text file"), 400
            lexicon = rec.load_lexicon(ln.split()[0] for ln in text.splitlines() if ln.strip())
            if not len(lexicon):
                return jsonify(error="the word list contains no usable Sorani words"), 400
        if lex_mode != "off" and lexicon is None:
            lexicon = rec.lexicon
            if lexicon is None:
                return jsonify(error="no word list: upload one or start the app with --lexicon-file"), 400
        use_lex = lex_mode != "off" and lexicon is not None
        pen = math.inf if lex_mode == "strict" else penalty

        out = []
        for f in files:                                   # one image at a time: a bad file affects only itself
            im = decode_image_bytes(f.read())
            if im is None:
                out.append(dict(name=f.filename, error="cannot read this file as an image"))
                continue
            try:
                r = rec.recognize([im], seeds=seeds, use_lexicon=use_lex, penalty=pen, lexicon=lexicon,
                                  review_below=review_below)[0]
            except Exception as e:                        # noqa: BLE001 - report per file, keep the others
                out.append(dict(name=f.filename, error=f"recognition failed: {type(e).__name__}"))
                continue
            out.append(dict(name=f.filename, text=r["text"], confidence=r["confidence"], share=r["share"],
                            agreement=r["agreement"],
                            n_models=r["n_models"], in_lexicon=r["in_lexicon"], no_list_word=r["no_list_word"],
                            fallback=r["fallback"], needs_review=r["needs_review"], candidates=r["candidates"],
                            greedy=r["greedy"], ms=r["ms_per_image"], net_input=png_data_url(r["net_input"])))
        return jsonify(results=out, lexicon_used=use_lex, lexicon_words=len(lexicon) if use_lex else 0,
                       lexicon_skipped=lexicon.skipped if use_lex else 0,
                       truncated=max(0, len(all_files) - MAX_FILES))

    @app.route("/api/examples")
    def examples_list():
        if ex_dir is None:
            return jsonify(examples=[])
        names = sorted(p.name for p in ex_dir.iterdir() if p.suffix.lower() in IMG_EXT)[:24]
        return jsonify(examples=names)

    @app.route("/examples/<path:name>")
    def example_file(name):
        if ex_dir is None:
            return jsonify(error="no examples folder"), 404
        return send_from_directory(str(ex_dir), name)

    @app.errorhandler(HTTPException)
    def http_error(e):
        if e.code == 413:
            return jsonify(error="upload too large (limit 64 MB per request)"), 413
        return jsonify(error=e.description or e.name), e.code

    @app.errorhandler(Exception)
    def server_error(e):                                  # noqa: ARG001
        return jsonify(error=f"internal error: {type(e).__name__}"), 500

    return app


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sorani-hwr-app", description="Start the Sorani-HWord Recognizer web page.",
                                 allow_abbrev=False)
    ap.add_argument("--host", default="127.0.0.1", help="address to listen on (default: only this computer)")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 7860)))
    ap.add_argument("--weights", help="folder with the weight files (default: found automatically)")
    ap.add_argument("--seeds", type=int, nargs="+", help="models to load (default: all three = ensemble)")
    ap.add_argument("--lexicon-file", "--lexicon", dest="lexicon",
                    help="default word list (default: lexicon/sorani_hword_words.txt if present; "
                         "users can also upload their own on the page)")
    ap.add_argument("--device", default=None, help="cpu or cuda (default: automatic)")
    ap.add_argument("--examples", help="folder of example word images shown on the page (default: examples/ "
                                       "in the current folder or the source checkout, if present)")
    ap.add_argument("--open", action="store_true", help="open the page in the default web browser")
    a = ap.parse_args(argv)
    lexicon = a.lexicon or default_lexicon()
    examples = a.examples or default_examples()
    print("loading the models ...")
    try:
        rec = Recognizer(a.weights, device=a.device, seeds=a.seeds, lexicon_path=lexicon)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"error: {e}")
    i = rec.info()
    url = f"http://{a.host}:{a.port}"
    print(f"models {i['seeds']} on {i['device']} | word list: {i['lexicon_words']:,} words")
    print(f"\n  Sorani-HWord Recognizer is running at {url}\n  Close this window (or press Ctrl+C) to stop it.\n")
    if a.open:
        import threading
        import webbrowser
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    create_app(rec, examples).run(host=a.host, port=a.port, debug=False, threaded=False)


if __name__ == "__main__":
    main()
