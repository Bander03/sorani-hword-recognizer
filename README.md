# Sorani-HWord Recognizer

[![tests](https://github.com/Bander03/sorani-hword-recognizer/actions/workflows/tests.yml/badge.svg)](https://github.com/Bander03/sorani-hword-recognizer/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24850270.svg)](https://doi.org/10.5281/zenodo.24850270)

Offline recognition of handwritten **Central Kurdish (Sorani)** words. You give it an image of one handwritten
word; it returns the word as Unicode text, with alternative readings, a confidence value and a flag for results that
a person should check. It runs on an ordinary computer, without an internet connection, as a **web page**, a
**command-line tool** or a **Python library**.

The recognizer is an ensemble of three ConvNeXt-Tiny CRNN-CTC networks trained on the Sorani-HWord dataset
([doi:10.17632/7g543z2yty.1](https://doi.org/10.17632/7g543z2yty.1): 46,347 word images from 951 writers).
An optional word list improves the accuracy when the possible words are known in advance.

![The web page with recognised example words](docs/web_app.png)

## Contents
[Features](#features) · [Installation](#installation) · [Usage](#usage) · [Accuracy](#accuracy) ·
[How it works](#how-it-works) · [Limitations](#limitations) · [Development](#development) ·
[Citation](#citation) · [Licence](#licence)

## Features

- **Web page** (`sorani-hwr-app`): drop word images (up to 64 at a time) or draw a word; every result card shows the
  word, its confidence, up to five candidates with their share, how many of the three models agree, and the image
  as the network sees it. Results can be downloaded as CSV.
- **Command line** (`sorani-hwr`): files or whole folders; results go to CSV, TSV, JSON or JSON Lines, written as
  they are produced, with one row per file (unreadable files get an error message instead of stopping the run).
- **Python API**: `Recognizer().recognize(images)` returns one dictionary per image.
- **Word lists**: "prefer" list words, or return "only" list words. Use the dataset's word list or your own
  (UTF-8 text file, one word per line); on the web page you can upload a list.
- **Review flag**: mark results whose confidence is below a level you choose, for checking by a person.
- **Runs locally**: uses an NVIDIA GPU if PyTorch finds one, otherwise the CPU. Images are not kept after
  processing.

## Installation

You need Python 3.10 or newer.

**Easiest (Windows):** download the repository (green **Code** button → **Download ZIP**), unzip it and
double-click **`Start_App.bat`**. On Linux or macOS run `sh start_app.sh`. The launcher asks before installing
the required packages into a private `.venv` folder (about 1 GB, first start only), downloads and checks the
trained weights, and opens the web page.

**With pip:**

```bash
git clone https://github.com/Bander03/sorani-hword-recognizer.git
cd sorani-hword-recognizer
python3 -m venv .venv && . .venv/bin/activate      # Windows: py -m venv .venv  then  .venv\Scriptsctivate
pip install -e .                    # installs the commands sorani-hwr, sorani-hwr-app, sorani-hwr-weights
sorani-hwr-weights                  # downloads the three weight files (about 65 MB each) and checks them
```

On Linux, `pip` installs the CUDA build of PyTorch (several GB). For a CPU-only machine, install the smaller CPU build
first: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`.

`pip install -e .` keeps the package linked to this folder, so the commands also find `examples/` and
`lexicon/` here. With a plain `pip install .` the commands look for `weights/`, `examples/` and
`lexicon/sorani_hword_words.txt` in the current folder.

On Windows, `pip` installs a CPU-only PyTorch. For an NVIDIA GPU, install PyTorch first as described
on [pytorch.org](https://pytorch.org/get-started/locally/).

The weights are looked for in `--weights DIR`, then in the folder named by the environment variable
`SORANI_HWR_WEIGHTS`, then in `weights/` of the current folder and of this folder, then in the user cache folder where
`sorani-hwr-weights` puts them (`~/.cache/sorani-hwr/weights`, or `%LOCALAPPDATA%\sorani-hwr\weights` on Windows).
`sorani-hwr-weights --check` reports whether the files are complete. If only one or two files are present, the
recognizer uses those models and prints a warning.

## Usage

### Web page

```bash
sorani-hwr-app --open               # or, without installing: python app.py --open
```

| Option | Meaning |
|---|---|
| `--open` | open the page in the browser |
| `--port 8000` | use another port (default 7860) |
| `--device cpu` | force the CPU |
| `--seeds 1` | load only one model (faster, less accurate) |
| `--lexicon-file words.txt` | default word list (default: `lexicon/sorani_hword_words.txt` if present) |
| `--examples FOLDER` | show clickable example images (default: `examples/` if present) |

The page listens only on your own computer (127.0.0.1) unless you choose another `--host`.

### Command line

```bash
sorani-hwr word.png
sorani-hwr my_images/ --output results.csv
sorani-hwr my_images/ --lexicon-file words.txt --output results.csv            # prefer list words
sorani-hwr my_images/ --lexicon-file words.txt --strict --output results.csv   # only list words
sorani-hwr my_images/ --lexicon --output results.csv                          # lexicon/sorani_hword_words.txt (build it first, see Word lists)
sorani-hwr my_images/ --review-below 0.8 --output results.jsonl                # flag uncertain results
sorani-hwr word.png --seeds 1                                                  # single model
```

(After installation, `python -m sorani_hwr ...` works the same way.) The output file has these columns:

| Column | Meaning |
|---|---|
| `prediction` | recognised word ("" if nothing was read, or no list word in `--strict` mode) |
| `confidence` | the models' probability of the result: geometric mean over the models of the CTC probability of the word (0–1; not calibrated) |
| `share` | share of the result among the candidates of this image (1.0 when there was no other candidate) |
| `agreement` | how many models read exactly this word on their own, e.g. `2/3` |
| `in_word_list` | 1 or 0 when a word list is used |
| `needs_review` | 1 if nothing was returned (also in `--strict` mode without a list word), if no model read the result on its own (a word chosen only because it is in the word list), or if `confidence` < `--review-below` |
| `no_list_word`, `fallback` | in `--strict` mode: no list word within 4 edits of the readings, and the best reading |
| `candidates` | up to five candidates with probabilities |
| `model_readings` | each model's own reading |
| `error` | why a file could not be processed |

### Python

```python
from sorani_hwr import Recognizer, read_image

rec = Recognizer(device="cpu")                        # ensemble of the three models; seeds=[1] for one model
r = rec.recognize([read_image("word.png")], review_below=0.8)[0]
print(r["text"], r["confidence"], r["agreement"], r["needs_review"])

words = rec.load_lexicon(["کتێب", "قوتابخانە", "مامۆستا"])      # your own word list
r = rec.recognize([read_image("word.png")], use_lexicon=True, lexicon=words, penalty=float("inf"))[0]
print(r["text"] or f"no list word (reading: {r['fallback']})")
```

`recognize` accepts NumPy arrays of any size (grey, colour or with transparency) and returns, for each image,
the fields listed in its docstring (`help(Recognizer.recognize)`).

### HTTP interface of the web page

The page talks to the local server through two endpoints that other programs can also use:

```bash
curl -s http://127.0.0.1:7860/api/info
curl -s -F images=@word1.png -F images=@word2.png -F lexicon=strict -F wordlist=@words.txt      -F review_below=0.8 http://127.0.0.1:7860/api/recognize
```

Form fields of `/api/recognize`: `images` (one or more files), `models` (`ensemble` or a seed such as `1`),
`lexicon` (`off`, `prefer` or `strict`), `penalty` (0–1000, default 20), `wordlist` (optional UTF-8 file) and
`review_below` (0–1). The answer is JSON with one entry per image, with the fields described above.

### Word lists

`tools/build_lexicon.py` makes a word list from a CSV file (for example the manifest of the dataset) or a text file:

```bash
python tools/build_lexicon.py --manifest "<Sorani-HWord>/manifest.csv" --column ground_truth --out lexicon/sorani_hword_words.txt
```

Words keep their spelling; words with characters outside the 33 Sorani letters are reported and skipped.
See [lexicon/README.md](lexicon/README.md).

## Accuracy

Character and word error rates (CER, WER) of the released models, measured in the Sorani-HWord experiments of
the authors' study (manuscript in preparation). "Unseen writers" means that no image of these writers was used in training.

| Setting | CER | WER |
|---|---|---|
| Single model, Test-I (4,699 images, unseen writers), mean ± sd of 3 seeds | 9.00 ± 0.20% | 38.20 ± 0.62% |
| Single model, Test B2 (4,608 images of held-out words, mostly seen writers) | 8.64 ± 0.41% | 37.59 ± 1.59% |
| Ensemble of the 3 models, Test A (4,236 images, unseen writers) | 8.05% | 33.92% |
| Ensemble + word list with about 90% of the test words, Test A | 4.22% | 13.90% |
| Ensemble + word list with all test words (upper bound), Test A | 2.87% | 7.32% |

For scale: a native reader who typed 300 of the test words without seeing the labels had 5.81% CER and 14.67% WER.
Word lists help most when the words to be read are in the list; the last row is an upper bound for that case. In
the word-list rows the penalty for strings outside the list was tuned on the validation set of the study; for the
list with all words the tuned setting was to keep only list words (as `--strict`). The lists had 7.7 to 8.9 thousand
words.

The numbers were measured with the evaluation code of the study. Version 1.1.0 decodes in the same way, with two
differences: every image is processed at its own width (the study padded images in batches), and "only list
words" returns an empty result when no list word is within reach. It gives the same readings as version 1.0.0 on
the example images, but it has not been re-scored on the test sets. Reproducing the numbers needs the dataset
images and the split of the experiments, which is available from the authors on request. With any labelled images
of your own you can measure the accuracy yourself:

```bash
python tools/evaluate.py --csv my_labelled_images.csv     # columns: path,label
```

Paths in the CSV file are relative to the folder of the CSV file (or absolute). `tools/benchmark.py` measures the
speed on your computer:

```bash
python tools/benchmark.py examples --device cpu --threads 8 --repeat 5
```

## How it works

1. **Preprocessing** (`src/sorani_hwr/preprocess.py`): grey by the per-pixel minimum of the colour channels (so
   coloured ink appears dark), tight crop to the ink (Otsu threshold, 12 px margin), resize to height 96 px with
   width at most 320 px, as in training. Added for images from other sources: transparency is composited on white,
   light writing on a dark background is inverted, and JPEG photos are turned upright by their EXIF orientation.
2. **Network** (`model.py`): ConvNeXt-Tiny feature extractor (1-channel input, downsampling only in height after the
   stem) → 2-layer bidirectional LSTM → 34 outputs (33 Sorani letters and the CTC blank); 32.4 million parameters.
3. **Decoding** (`recognizer.py`): greedy CTC decoding of each model; the ensemble scores the models' readings by the
   sum of their CTC log-likelihoods under all models. With a word list, list words within 4 edits of a reading are
   added as candidates, and strings outside the list lose a penalty (`--penalty`, default 20; "only list words"
   = infinite penalty). Each image is processed at its own width, so its result does not depend on other images.
4. **Spelling**: internally ه and ھ are one letter (they look the same in handwriting). In the output a word-final
   heh is written as the vowel ە, any other as ه; words from a word list keep the spelling of the list.

## Limitations

- One word per image. Text lines, whole pages and printed text are outside the scope; the image must be cut to the
  word first.
- The models read the 33 letters of the Sorani alphabet only: no digits, punctuation or Latin letters.
- The training writers come from two governorates (Sulaymaniyah and Halabja); other handwriting styles may be read
  less well. Mouse drawings are read less reliably than pen writing.
- Without a word list about one word in three is read with at least one wrong letter (see Accuracy). Use the
  candidates, the review flag or a word list where errors matter.
- `confidence` and `share` are not calibrated probabilities of being correct, and how well the confidence finds
  wrong readings has not been measured. The confidence also tends to be lower for long words and differs between one
  model and the ensemble. Choose a `--review-below` level on a few labelled images of your own.
- A genuine word-final consonant h (e.g. شاه) is shown as ە unless the word comes from a word list.
- On a GPU the network runs in 16-bit floating point, on a CPU in 32-bit; rare borderline words can differ.

## Development

```bash
pip install -e ".[dev]"
pytest
```

The tests use a randomly initialised network, so they run without the trained weights; with the weights in
`weights/` they also check the readings of the example images. GitHub Actions runs them on Linux and Windows.

```
src/sorani_hwr/   package: preprocess, model, recognizer, text, cli, web (Flask), weights, static/ (web page),
                  data/config.json (model configuration, character set, weight checksums)
tools/            build_lexicon, evaluate, benchmark, download_weights, export_weights
tests/            unit, CLI, web and regression tests
examples/         six example word images (adult writers; file names do not identify the writers)
weights/          place for the weight files (see weights/README.md)
lexicon/          place for word lists
```

Changes are listed in [CHANGELOG.md](CHANGELOG.md); the model is described in [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## Citation

Please cite the software and the dataset (see also [CITATION.cff](CITATION.cff)):

> B.S. Mahmood, P.A. Abdalla, G.A. Hassan, D.A. Hassan, N.H. Kak Ahmed, G.S. Salih. Sorani-HWord Recognizer,
> version 1.1.0 [software], Zenodo, 2026. https://doi.org/10.5281/zenodo.24850270

> P.A. Abdalla, B. Sdiq. Sorani-HWord: a multi-writer dataset of handwritten Central Kurdish (Sorani) word images
> [dataset]. Mendeley Data, V1, 2026. https://doi.org/10.17632/7g543z2yty.1

## Licence

The **code** is released under the MIT License ([LICENSE.txt](LICENSE.txt)). The **trained weights** and the
**example images** come from handwriting that the writers agreed to release for non-commercial research; they are
licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (see
[weights/LICENSE.md](weights/LICENSE.md)).
