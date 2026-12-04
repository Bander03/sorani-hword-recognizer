import csv
import io
import json

import cv2
import pytest

from conftest import load_tool, synthetic_word
from sorani_hwr import cli
from sorani_hwr.recognizer import Recognizer
from sorani_hwr.web import create_app
from sorani_hwr.weights import check, load_config


def png_bytes(img):
    return cv2.imencode(".png", img)[1].tobytes()


@pytest.fixture
def images(tmp_path):
    d = tmp_path / "imgs"
    d.mkdir()
    for i in range(3):
        (d / f"w{i}.png").write_bytes(png_bytes(synthetic_word(400 + 100 * i)))
    (d / "empty.png").write_bytes(b"")
    return d


# ---------------------------------------------------------------- CLI
def test_cli_writes_all_rows_despite_bad_and_missing_files(images, random_weights, tmp_path, capsys):
    out = tmp_path / "res.csv"
    code = cli.main([str(images), str(tmp_path / "missing.png"), "--weights", str(random_weights),
                     "--device", "cpu", "--output", str(out)])
    assert code == 0
    with open(out, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 5
    errors = {r["file"].split("/")[-1].split("\\")[-1]: r["error"] for r in rows}
    assert errors["empty.png"] == "cannot read this file as an image"
    assert errors["missing.png"] == "file not found"
    assert sum(1 for r in rows if not r["error"]) == 3


@pytest.mark.parametrize("ext", [".jsonl", ".json", ".tsv"])
def test_cli_other_formats(images, random_weights, tmp_path, ext):
    out = tmp_path / f"res{ext}"
    cli.main([str(images), "--weights", str(random_weights), "--device", "cpu", "--output", str(out), "--quiet"])
    text = out.read_text(encoding="utf-8-sig")
    if ext == ".jsonl":
        assert len([json.loads(x) for x in text.splitlines()]) == 4
    elif ext == ".json":
        assert len(json.loads(text)) == 4
    else:
        assert text.splitlines()[0].startswith("file\tprediction")


def test_cli_strict_needs_word_list(images, random_weights):
    with pytest.raises(SystemExit):
        cli.main([str(images), "--weights", str(random_weights), "--strict"])


def test_cli_rejects_abbreviations_and_bad_values(images, random_weights, tmp_path):
    for extra in (["--lex", "x.txt"], ["--topk", "0"], ["--batch", "0"], ["--output", str(tmp_path / "a.xlsx")],
                  ["--review-below", "2"]):
        with pytest.raises(SystemExit):
            cli.main([str(images), "--weights", str(random_weights)] + extra)


def test_cli_word_list_and_review_columns(images, random_weights, tmp_path, monkeypatch):
    monkeypatch.setattr(Recognizer, "greedy", lambda self, lp: "کتێبی")      # one edit from a list word
    wl = tmp_path / "words.txt"
    wl.write_text("کتێب\nشاه\n", encoding="utf-8")
    out = tmp_path / "res.jsonl"
    cli.main([str(images), "--weights", str(random_weights), "--device", "cpu", "--lexicon-file", str(wl),
              "--strict", "--review-below", "0.9", "--output", str(out), "--quiet"])
    rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    ok = [r for r in rows if not r["error"]]
    assert len(ok) == 3
    for r in ok:
        assert r["prediction"] == "کتێب" and r["in_word_list"] == 1 and r["no_list_word"] == 0
        assert 0 <= r["confidence"] <= 1 and r["agreement"] == "0/2"      # the models read کتێبی, not the list word


# ---------------------------------------------------------------- web app
@pytest.fixture
def client(rec, tmp_path):
    ex = tmp_path / "ex"
    ex.mkdir()
    (ex / "a.png").write_bytes(png_bytes(synthetic_word()))
    (tmp_path / "secret.txt").write_text("must not be served", encoding="utf-8")
    return create_app(rec, ex).test_client()


def post(client, files, **form):
    data = {k: str(v) for k, v in form.items()}
    data["images"] = [(io.BytesIO(b), n) for n, b in files]
    return client.post("/api/recognize", data=data, content_type="multipart/form-data")


def test_web_bad_file_does_not_break_request(client):
    r = post(client, [("ok.png", png_bytes(synthetic_word())), ("empty.png", b"")])
    assert r.status_code == 200
    res = r.get_json()["results"]
    assert "text" in res[0] and res[1]["error"]


def test_web_validates_inputs(client):
    good = [("ok.png", png_bytes(synthetic_word()))]
    assert post(client, good, models="abc").status_code == 400
    assert post(client, good, models="7").status_code == 400
    assert post(client, good, penalty="nan").status_code == 400
    assert post(client, good, lexicon="sometimes").status_code == 400
    assert post(client, []).status_code == 400


def test_web_uploaded_word_list(client, monkeypatch):
    monkeypatch.setattr(Recognizer, "greedy", lambda self, lp: "شا")          # one edit from شاه
    data = {"lexicon": "strict", "images": [(io.BytesIO(png_bytes(synthetic_word())), "ok.png")],
            "wordlist": (io.BytesIO("ئئئئئئئئ\nشاه\n".encode("utf-8")), "words.txt")}     # only شاه is within reach
    r = client.post("/api/recognize", data=data, content_type="multipart/form-data")
    d = r.get_json()
    assert r.status_code == 200 and d["lexicon_used"] and d["lexicon_words"] == 2
    x = d["results"][0]
    assert x["text"] == "شاه" and x["in_lexicon"] and not x["no_list_word"]


def test_web_strict_without_word_list_is_refused(client):
    r = post(client, [("ok.png", png_bytes(synthetic_word()))], lexicon="strict")
    assert r.status_code == 400
    assert post(client, [("ok.png", png_bytes(synthetic_word()))], review_below="2").status_code == 400


def test_web_examples_and_traversal(client):
    assert client.get("/api/examples").get_json()["examples"] == ["a.png"]
    assert client.get("/examples/a.png").status_code == 200
    for url in ("/examples/../secret.txt", "/examples/%2e%2e/secret.txt", "/examples/..%2fsecret.txt"):
        r = client.get(url)
        assert r.status_code == 404 and b"must not be served" not in r.data
    assert client.get("/api/info").get_json()["version"]


def test_web_errors_are_json(client):
    r = client.get("/no/such/page")
    assert r.status_code == 404 and r.is_json


# ---------------------------------------------------------------- tools and weights
def test_evaluate_scoring_arithmetic():
    score = load_tool("evaluate").score
    s = score([("کتێب", "کتێب"), ("کتب", "کتێب"), ("", "شاھ")])
    assert s["images"] == 3 and s["ref_chars"] == 11 and s["char_edits"] == 4 and s["word_errors"] == 2
    assert abs(s["cer"] - 400 / 11) < 1e-9 and abs(s["wer"] - 200 / 3) < 1e-9


def test_evaluate_stops_on_missing_images(random_weights, tmp_path):
    ev = load_tool("evaluate")
    c = tmp_path / "t.csv"
    c.write_text("path,label\nnope.png,کتێب\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        ev.main(["--csv", str(c), "--weights", str(random_weights), "--device", "cpu"])


def test_evaluate_on_csv(random_weights, tmp_path):
    ev = load_tool("evaluate")
    (tmp_path / "a.png").write_bytes(png_bytes(synthetic_word()))
    c = tmp_path / "t.csv"
    c.write_text("path,label\na.png,کتێب\n", encoding="utf-8")
    out = tmp_path / "s.json"
    ev.main(["--csv", str(c), "--weights", str(random_weights), "--device", "cpu", "--json", str(out)])
    s = json.loads(out.read_text(encoding="utf-8"))
    assert s["images"] == 1 and s["ref_chars"] == 4


def test_weights_check_reports_missing_and_mismatch(tmp_path):
    cfg = load_config()
    (tmp_path / cfg["models"][0]["file"]).write_bytes(b"not the real weights")
    status = check(tmp_path, cfg)
    assert status[cfg["models"][0]["file"]] == "checksum mismatch"
    assert all(v == "missing" for k, v in status.items() if k != cfg["models"][0]["file"])


def test_build_lexicon_cli(tmp_path):
    bl = load_tool("build_lexicon")
    m = tmp_path / "manifest.csv"
    m.write_text("ground_truth\nشاه\nكتێب\nکتێب\nabc\n", encoding="utf-8")
    out = tmp_path / "w.txt"
    bl.main(["--manifest", str(m), "--out", str(out)])
    assert out.read_text(encoding="utf-8").split() == ["شاه", "كتێب"] or \
        sorted(out.read_text(encoding="utf-8").split()) == sorted(["شاه", "كتێب"])
