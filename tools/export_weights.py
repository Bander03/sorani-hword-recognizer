"""Converts training checkpoints (best_seed<N>.pth, EMA weights) into the release format of the app.

  python tools/export_weights.py --results path/to/ckb_results_convnext --out weights

Writes weights/convnext_seed<N>.pt (float16 state dicts, about 65 MB each) and weights/config.json
(copy config.json to src/sorani_hwr/data/ for a release).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from sorani_hwr.model import ConvNeXtCRNN  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="folder with best_seed<N>.pth and charset.json")
    ap.add_argument("--out", default="weights")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--summary", default=None, help="optional JSON with test results to store in config.json")
    ap.add_argument("--version", default="1.1.0", help="software version written to config.json")
    ap.add_argument("--release", default="v1.1.0", help="GitHub release that holds the weight files")
    a = ap.parse_args()
    res, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    charset = json.loads((res / "charset.json").read_text(encoding="utf-8"))
    models = []
    for s in a.seeds:
        sd = torch.load(res / f"best_seed{s}.pth", map_location="cpu", weights_only=True)
        net = ConvNeXtCRNN(len(charset) + 1)
        net.load_state_dict(sd, strict=True)               # checks that the architecture matches
        half = {k: (v.half() if v.is_floating_point() else v) for k, v in sd.items()}
        name = f"convnext_seed{s}.pt"
        torch.save(half, out / name)
        data = (out / name).read_bytes()
        models.append(dict(seed=s, file=name, sha256=hashlib.sha256(data).hexdigest(), bytes=len(data)))
        print(f"seed {s}: {sum(v.numel() for v in sd.values()):,} values -> {out / name}")
    cfg = dict(model="ConvNeXt-Tiny CRNN-CTC (Sorani-HWord)", version=a.version, weights_release=a.release,
               height=96, max_width=320,
               charset=charset, models=models)
    if a.summary:
        cfg["results"] = json.loads(Path(a.summary).read_text(encoding="utf-8"))
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out / 'config.json'}")


if __name__ == "__main__":
    main()
