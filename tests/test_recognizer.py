import math
import warnings

import numpy as np
import pytest

from conftest import CHARSET, load_tool, make_weights, synthetic_word
from sorani_hwr.recognizer import Lexicon, Recognizer, _levenshtein


def test_levenshtein():
    assert _levenshtein("کتێب", "کتێبی") == 1
    assert _levenshtein("", "ab") == 2


def test_lexicon_filters_keeps_spelling_and_finds_neighbours():
    lx = Lexicon(["کتێب", "کتێبخانە", "abc", "کتێب", "شاه"], CHARSET)
    assert len(lx) == 3 and "کتێب" in lx and lx.skipped == 1
    assert lx.neighbours("کتێبی")[0] == "کتێب"
    assert lx.display("شاھ") == "شاه"                    # list spelling kept (consonant h, not the vowel ە)


def test_lexicon_round_trip_of_built_list(tmp_path):
    build = load_tool("build_lexicon").build
    words = ["شاه", "گوناه", "هەولێر", "جوانکیلە", "كتێب", "کتێب"]
    kept, skipped = build(words, CHARSET)
    f = tmp_path / "w.txt"
    f.write_text("\n".join(kept) + "\n", encoding="utf-8")
    lx = Lexicon.from_file(f, CHARSET)
    assert len(lx) == len(kept) == 5 and not skipped
    assert {lx.display(w) for w in lx.words} == set(kept)


def test_result_fields(rec):
    r = rec.recognize([synthetic_word()])[0]
    for k in ("text", "raw", "confidence", "share", "prob", "agreement", "n_models", "in_lexicon", "no_list_word", "fallback",
              "needs_review", "candidates", "greedy", "net_input", "ms_per_image"):
        assert k in r
    assert r["n_models"] == 2 and r["in_lexicon"] is None


def test_result_does_not_depend_on_batch(rec):
    a, wide = synthetic_word(300, 200, 40, 200), synthetic_word(900, 150, 50, 850)
    alone = rec.log_probs([rec_input(rec, a)], [1])[1][0]
    together = rec.log_probs([rec_input(rec, a), rec_input(rec, wide)], [1])[1][0]
    np.testing.assert_allclose(alone, together, atol=1e-5)
    assert rec.recognize([a])[0]["candidates"] == rec.recognize([a, wide])[0]["candidates"]


def rec_input(rec, img):
    from sorani_hwr.preprocess import preprocess
    return preprocess(img, rec.height, rec.max_width)


def test_strict_mode_returns_only_list_words_or_flags(rec, monkeypatch):
    monkeypatch.setattr(rec, "greedy", lambda lp: "کتێب")          # every model reads کتێب
    img = synthetic_word()
    far = rec.load_lexicon(["ئئئئئئئئئئئئ"])                          # more than 4 edits away
    r = rec.recognize([img], use_lexicon=True, lexicon=far, penalty=math.inf)[0]
    assert r["text"] == "" and r["no_list_word"] and r["needs_review"] and r["fallback"] == "کتێب"
    assert r["candidates"] == []
    near = rec.load_lexicon(["کتێبی", "ئئئئئئئئئئئئ"])                  # one edit away
    r = rec.recognize([img], use_lexicon=True, lexicon=near, penalty=math.inf)[0]
    assert r["text"] == "کتێبی" and r["in_lexicon"] and not r["no_list_word"]
    assert r["agreement"] == 0 and r["needs_review"]                 # chosen by the list, read by no model
    assert all(c["in_lexicon"] for c in r["candidates"])
    r = rec.recognize([img], use_lexicon=True, lexicon=far, penalty=20.0)[0]   # prefer mode keeps the reading
    assert r["text"] == "کتێب" and r["in_lexicon"] is False and not r["no_list_word"]
    assert r["agreement"] == 2


def test_list_word_keeps_list_spelling(rec, monkeypatch):
    monkeypatch.setattr(rec, "greedy", lambda lp: "شاھ")
    lx = rec.load_lexicon(["شاه"])
    r = rec.recognize([synthetic_word()], use_lexicon=True, lexicon=lx, penalty=math.inf)[0]
    assert r["text"] == "شاه" and r["raw"] == "شاھ"


def test_confidence_and_review_threshold(rec, monkeypatch):
    monkeypatch.setattr(rec, "greedy", lambda lp: "کتێب")
    r = rec.recognize([synthetic_word()])[0]
    assert 0 <= r["confidence"] <= 1 and r["share"] == 1.0     # one candidate: share 1.0; a random network is unsure
    assert not r["needs_review"]
    assert rec.recognize([synthetic_word()], review_below=1.01)[0]["needs_review"]
    assert not rec.recognize([synthetic_word()], review_below=0.0)[0]["needs_review"]


def test_empty_reading_is_flagged(rec, monkeypatch):
    monkeypatch.setattr(rec, "greedy", lambda lp: "")
    for kw in ({}, dict(use_lexicon=True, lexicon=rec.load_lexicon(["کتێب"]), penalty=math.inf)):
        r = rec.recognize([synthetic_word()], **kw)[0]
        assert r["text"] == "" and r["needs_review"] and r["confidence"] == 0.0


def test_bad_topk_and_batch_do_not_crash(rec):
    r = rec.recognize([synthetic_word()], topk=0, batch_size=0)[0]
    assert "text" in r


def test_unknown_seed(random_weights):
    with pytest.raises(ValueError):
        Recognizer(random_weights, device="cpu", seeds=[9])


def test_lexicon_skips_multiword_entries():
    lx = Lexicon(["کتێب خانە", "کتێب"], CHARSET)
    assert len(lx) == 1 and lx.skipped == 1


def test_missing_weight_file_is_skipped(tmp_path):
    folder = make_weights(tmp_path, seeds=(1, 2))
    (folder / "m2.pt").unlink()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = Recognizer(folder, device="cpu")
    assert sorted(r.models) == [1] and r.missing == ["m2.pt"] and w


def test_no_weights_at_all(tmp_path):
    folder = make_weights(tmp_path, seeds=(1,))
    (folder / "m1.pt").unlink()
    with pytest.raises(FileNotFoundError):
        Recognizer(folder, device="cpu")


def test_missing_word_list_raises(random_weights, tmp_path):
    with pytest.raises(FileNotFoundError):
        Recognizer(random_weights, device="cpu", lexicon_path=tmp_path / "none.txt")
