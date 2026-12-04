"""Word recognition with one or more trained ConvNeXt CRNN-CTC models.

Decoding follows the evaluation code of the Sorani-HWord experiments:
  * greedy CTC decoding of every model;
  * with several models (ensemble), the candidate strings are the models' greedy outputs and each candidate is
    scored by the sum of its CTC log-likelihoods under all models;
  * with a word list, the list words within edit distance 4 of the greedy strings are added as candidates, and
    strings that are not in the list lose `penalty` (in log-likelihood units). With penalty = inf ("strict"),
    only list words are returned; if no list word is within reach, the result is empty and marked
    `no_list_word`, and the best reading is given in `fallback`.

Every image is run at its own width, so its result does not depend on the other images processed with it.
"""
import math
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .model import ConvNeXtCRNN
from .preprocess import H, MAXW, MINW, preprocess
from .text import normalize, to_standard
from .weights import find_weights_dir, load_config

try:
    from rapidfuzz import process as _rf_process
    from rapidfuzz.distance import Levenshtein as _rf_lev
except ImportError:                                    # optional dependency
    _rf_process = _rf_lev = None


def _levenshtein(a, b):
    if _rf_lev is not None:
        return _rf_lev.distance(a, b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


class Lexicon:
    """Word list. Words are matched in the internal form (see text.normalize) and shown in the list's spelling.

    Words with characters outside the charset are skipped (counted in `skipped`).
    """

    def __init__(self, words, charset):
        cs = set(charset)
        self._display = {}
        self.skipped = 0
        for w in words:
            w = str(w).strip()
            if not w:
                continue
            if any(ch.isspace() for ch in w):         # one word per entry
                self.skipped += 1
                continue
            n = normalize(w)
            if n and all(c in cs for c in n):
                self._display.setdefault(n, w)
            else:
                self.skipped += 1
        self.words = sorted(self._display)
        self._set = set(self.words)

    @classmethod
    def from_file(cls, path, charset):
        """UTF-8 text file, one word per line; anything after the first space or tab is ignored."""
        with open(path, encoding="utf-8-sig") as f:
            return cls((ln.split()[0] for ln in f if ln.strip()), charset)

    @classmethod
    def from_text(cls, text, charset):
        return cls((ln.split()[0] for ln in str(text).splitlines() if ln.strip()), charset)

    def __contains__(self, w):
        return w in self._set

    def __len__(self):
        return len(self.words)

    def display(self, w):
        """Spelling of an internal-form word as written in the list."""
        return self._display.get(w, to_standard(w))

    def neighbours(self, s, limit=30, max_dist=4):
        if not s:
            return []
        if _rf_process is not None:
            return [r[0] for r in _rf_process.extract(s, self.words, scorer=_rf_lev.distance,
                                                      limit=limit, score_cutoff=max_dist)]
        d = sorted((_levenshtein(s, w), w) for w in self.words)
        return [w for k, w in d if k <= max_dist][:limit]


class Recognizer:
    """Loads the trained models and recognises word images.

    weights_dir: folder with the .pt files (default: see sorani_hwr.weights.find_weights_dir).
    device: "cpu", "cuda" or None (automatic). On CUDA the network runs with float16 autocast, on CPU in
    float32; results can differ slightly between the two.
    seeds: which models to load (default: all three = ensemble).
    lexicon_path: optional word list file (see Lexicon.from_file).
    """

    def __init__(self, weights_dir=None, device=None, seeds=None, lexicon_path=None):
        self.weights_dir = find_weights_dir(weights_dir)
        cfg = load_config(self.weights_dir)
        self.config = cfg
        self.charset = cfg["charset"]
        self.height = int(cfg.get("height", H))
        self.max_width = int(cfg.get("max_width", MAXW))
        self.itos = {i + 1: c for i, c in enumerate(self.charset)}
        self.vocab = {c: i + 1 for i, c in enumerate(self.charset)}
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.models = {}
        self.missing = []
        for m in cfg["models"]:
            if seeds and m["seed"] not in seeds:
                continue
            path = self.weights_dir / m["file"]
            if not path.is_file():
                self.missing.append(m["file"])
                continue
            net = ConvNeXtCRNN(len(self.charset) + 1, self.height)
            sd = torch.load(path, map_location="cpu", weights_only=True)
            net.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}, strict=True)
            self.models[m["seed"]] = net.to(self.device).eval()
        if self.missing and self.models:
            warnings.warn(f"weight files not found in {self.weights_dir}: {', '.join(self.missing)}; "
                          "run `sorani-hwr-weights` to download them", stacklevel=2)
        if not self.models:
            known = sorted(m["seed"] for m in cfg["models"])
            if seeds and not set(seeds) & set(known):
                raise ValueError(f"unknown model seed(s) {seeds}; available: {known}")
            raise FileNotFoundError(f"no model weights found in {self.weights_dir}. Run `sorani-hwr-weights` to "
                                    "download them to the user cache folder (or tools/download_weights.py for weights/ "
                                    "of a source checkout), or give the folder with --weights.")
        self.lexicon = None
        if lexicon_path:
            if not Path(lexicon_path).is_file():
                raise FileNotFoundError(f"word list not found: {lexicon_path}")
            self.lexicon = Lexicon.from_file(lexicon_path, self.charset)

    def load_lexicon(self, words):
        """Builds a Lexicon from an iterable of words with this model's charset."""
        return Lexicon(words, self.charset)

    # ------------------------------------------------------------------ network
    def _tensor(self, imgs, width):
        x = torch.ones(len(imgs), 1, self.height, width)
        for i, im in enumerate(imgs):
            x[i, 0, :, :im.shape[1]] = (torch.from_numpy(im.astype(np.float32)) / 255.0 - 0.5) / 0.5
        return x

    @staticmethod
    def _own_width(im):
        return ((max(im.shape[1], MINW) + 31) // 32) * 32

    @torch.no_grad()
    def log_probs(self, net_inputs, seeds, batch_size=32):
        """Per model: list of (T_i, C) log-probability arrays, one per image.

        Images are grouped by their own padded width, so each result equals the result of the image run alone.
        """
        out = {s: [None] * len(net_inputs) for s in seeds}
        groups = {}
        for i, im in enumerate(net_inputs):
            groups.setdefault(self._own_width(im), []).append(i)
        for width, idx in groups.items():
            for k in range(0, len(idx), batch_size):
                part = idx[k:k + batch_size]
                x = self._tensor([net_inputs[i] for i in part], width).to(self.device)
                for s in seeds:
                    with torch.autocast("cuda", enabled=self.device.type == "cuda"):
                        o = self.models[s](x)
                    lp = o.float().log_softmax(2).cpu().numpy()
                    for b, i in enumerate(part):
                        n = (max(net_inputs[i].shape[1], MINW) // 4) * 2
                        out[s][i] = lp[b, :n]
        return out

    def greedy(self, lp):
        s, prev = [], 0
        for k in lp.argmax(1):
            k = int(k)
            if k != prev and k != 0:
                s.append(self.itos[k])
            prev = k
        return "".join(s)[::-1]                        # labels were reversed for left-to-right CTC

    def ctc_loglik(self, lp, words):
        T, C = lp.shape
        inp = torch.from_numpy(np.ascontiguousarray(lp, dtype=np.float32)).unsqueeze(1).expand(T, len(words), C)
        tg = [[self.vocab[c] for c in w[::-1]] for w in words]
        tl = torch.tensor([len(t) for t in tg], dtype=torch.long)
        tgt = torch.tensor([v for t in tg for v in t], dtype=torch.long)
        il = torch.full((len(words),), T, dtype=torch.long)
        nll = F.ctc_loss(inp.contiguous(), tgt, il, tl, blank=0, reduction="none", zero_infinity=False)
        return (-torch.nan_to_num(nll, nan=1e4, posinf=1e4)).numpy()

    # ------------------------------------------------------------------ public API
    def recognize(self, images, seeds=None, use_lexicon=False, penalty=20.0, topk=5, lexicon=None,
                  review_below=None, batch_size=32):
        """Recognises a list of word images (arrays of any size, gray or colour).

        use_lexicon: use the word list loaded at start-up (or `lexicon`, a Lexicon, if given).
        penalty: log-likelihood penalty for strings outside the list; math.inf = only list words ("strict").
        review_below: if set, results whose `confidence` is below this value are flagged `needs_review`.

        Returns one dict per image:
          text          recognised word in standard spelling ("" if nothing was read, or no list word in strict mode)
          raw           the same in the internal form (used for error rates)
          confidence    the models' probability of the result: geometric mean over the models of the CTC
                        probability of the word (0-1; not calibrated)
          share         share of the result among the scored candidates (0-1; 1.0 when there is no other candidate;
                        `prob` is the same value, kept for compatibility)
          agreement     number of models whose own reading equals the result, out of `n_models`
          in_lexicon    True/False if a word list was used, else None
          no_list_word  True in strict mode when no list word was within 4 edits of the readings
          fallback      in that case: the best reading outside the list
          needs_review  True if nothing was returned, if no model read the result on its own (a word chosen only
                        because it is in the word list), or if confidence < review_below
          candidates    up to `topk` dicts (text, raw, loglik, in_lexicon, share), best first
          greedy        each model's own reading
          net_input     the network input image (uint8 array)
          ms_per_image  processing time of the call divided by the number of images
        """
        seeds = [s for s in (seeds or sorted(self.models)) if s in self.models] or sorted(self.models)
        topk, batch_size = max(1, int(topk)), max(1, int(batch_size))
        t0 = time.perf_counter()
        inputs = [preprocess(im, self.height, self.max_width) for im in images]
        lps = self.log_probs(inputs, seeds, batch_size)
        lex = (lexicon if lexicon is not None else self.lexicon) if use_lexicon else None
        strict = lex is not None and math.isinf(penalty) and penalty > 0
        show = lex.display if lex is not None else to_standard
        results = []
        for i, net_in in enumerate(inputs):
            greedy = {s: self.greedy(lps[s][i]) for s in seeds}
            cands = [g for g in greedy.values() if g]
            if lex is not None:
                for g in list(dict.fromkeys(cands)):
                    cands += lex.neighbours(g)
            words = list(dict.fromkeys(cands))
            scored = []
            if words:
                ll = sum(self.ctc_loglik(lps[s][i], words) for s in seeds)     # summed, as in the evaluation
                for w, l in zip(words, ll):
                    in_lex = lex is not None and w in lex
                    sc = float(l) if (lex is None or in_lex) else float(l) - penalty
                    scored.append((sc, w, float(l), in_lex))
                scored.sort(key=lambda t: -t[0])
            finite = [t for t in scored if math.isfinite(t[0])]
            cand_out, best, prob, conf = [], "", 0.0, 0.0
            if finite:
                m = max(t[0] for t in finite)
                z = sum(math.exp(t[0] - m) for t in finite)
                cand_out = [dict(text=show(w), raw=w, loglik=round(l, 3), in_lexicon=inl,
                                 share=round(math.exp(sc - m) / z, 4)) for sc, w, l, inl in finite[:topk]]
                for c in cand_out:
                    c["prob"] = c["share"]                   # name used in version 1.0
                best, prob = finite[0][1], cand_out[0]["share"]
                conf = round(math.exp(finite[0][2] / len(seeds)), 4)
            no_list_word = strict and not finite and bool(scored)
            fallback = ""
            if no_list_word:
                fallback = to_standard(max(scored, key=lambda t: t[2])[1])   # best reading by summed likelihood
            elif not finite and scored:                                        # cannot happen without strict mode
                best = max(scored, key=lambda t: t[2])[1]
            r = dict(text=show(best) if best else "", raw=best, confidence=conf, share=prob, prob=prob,
                     agreement=sum(1 for g in greedy.values() if g and g == best), n_models=len(seeds),
                     in_lexicon=(best in lex) if lex is not None and best else (False if lex is not None else None),
                     no_list_word=no_list_word, fallback=fallback,
                     needs_review=bool(not best or not any(g == best for g in greedy.values())
                                       or (review_below is not None and conf < review_below)),
                     candidates=cand_out, greedy={str(s): to_standard(g) for s, g in greedy.items()},
                     net_input=net_in)
            results.append(r)
        dt = (time.perf_counter() - t0) * 1000
        for r in results:
            r["ms_per_image"] = round(dt / max(1, len(results)), 1)
        return results

    def info(self):
        return dict(device=str(self.device), seeds=sorted(self.models), missing=self.missing, charset=self.charset,
                    lexicon_words=len(self.lexicon) if self.lexicon else 0,
                    model=self.config.get("model", ""), results=self.config.get("results", {}))
