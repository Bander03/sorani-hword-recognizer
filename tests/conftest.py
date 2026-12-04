"""Shared fixtures. Most tests use a randomly initialised network, so they run without the trained weights."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from sorani_hwr.model import ConvNeXtCRNN
from sorani_hwr.weights import find_weights_dir, load_config

ROOT = Path(__file__).resolve().parent.parent
CHARSET = load_config()["charset"]
TRAINED = find_weights_dir()            # weights/, SORANI_HWR_WEIGHTS or the user cache folder
HAS_TRAINED = all((TRAINED / m["file"]).is_file() for m in load_config()["models"])


def synthetic_word(w=600, h=300, x0=100, x1=500):
    img = np.full((h, w), 255, np.uint8)
    img[120:180, x0:x1] = 30            # a dark bar standing in for ink
    img[100:200, x0 + 40:x0 + 60] = 30
    return img


def make_weights(folder, seeds=(1, 2)):
    models = []
    for s in seeds:
        torch.manual_seed(s)
        net = ConvNeXtCRNN(len(CHARSET) + 1)
        name = f"m{s}.pt"
        torch.save({k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}, folder / name)
        models.append(dict(seed=s, file=name))
    (folder / "config.json").write_text(json.dumps(dict(charset=CHARSET, models=models)), encoding="utf-8")
    return folder


@pytest.fixture(scope="session")
def random_weights(tmp_path_factory):
    return make_weights(tmp_path_factory.mktemp("weights"))


@pytest.fixture(scope="session")
def rec(random_weights):
    from sorani_hwr.recognizer import Recognizer
    return Recognizer(random_weights, device="cpu")


def load_tool(name):
    """Imports tools/<name>.py as a module."""
    spec = importlib.util.spec_from_file_location(f"tool_{name}", ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
