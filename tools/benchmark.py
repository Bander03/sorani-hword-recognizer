"""Measures recognition speed on this computer.

  python tools/benchmark.py examples --device cpu --threads 8 --repeat 5
Prints the device, PyTorch version, number of CPU threads, batch size and the mean time per image for a single
model and for the ensemble of all loaded models (after one warm-up run).
"""
import argparse
import platform
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import torch  # noqa: E402

from sorani_hwr.cli import collect  # noqa: E402
from sorani_hwr.preprocess import read_image  # noqa: E402
from sorani_hwr.recognizer import Recognizer  # noqa: E402


def timed(rec, imgs, seeds, batch, repeat):
    rec.recognize(imgs, seeds=seeds, batch_size=batch)                # warm-up
    if rec.device.type == "cuda":
        torch.cuda.synchronize()
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        rec.recognize(imgs, seeds=seeds, batch_size=batch)
        if rec.device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000 / len(imgs))
    return statistics.mean(times), statistics.pstdev(times)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Recognition speed per image.")
    ap.add_argument("inputs", nargs="+", help="image files or folders")
    ap.add_argument("--weights")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, help="CPU threads for PyTorch (default: PyTorch's choice)")
    ap.add_argument("--batch", type=int, default=1, help="images per batch (default 1: one image at a time)")
    ap.add_argument("--repeat", type=int, default=5)
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    imgs = [im for im in (read_image(f) for f in collect(a.inputs)) if im is not None]
    if not imgs:
        sys.exit("no readable images")
    rec = Recognizer(a.weights, device=a.device)
    seeds = sorted(rec.models)
    print(f"device {rec.device} | torch {torch.__version__} | CPU threads {torch.get_num_threads()} | "
          f"{platform.processor() or platform.machine()} | {len(imgs)} images | batch {a.batch} | repeats {a.repeat}")
    m, s = timed(rec, imgs, seeds[:1], a.batch, a.repeat)
    print(f"single model (seed {seeds[0]}): {m:.1f} ± {s:.1f} ms per image")
    if len(seeds) > 1:
        m, s = timed(rec, imgs, seeds, a.batch, a.repeat)
        print(f"ensemble of {len(seeds)} models: {m:.1f} ± {s:.1f} ms per image")


if __name__ == "__main__":
    main()
