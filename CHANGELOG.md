# Changelog

## 1.1.0 (2026-12-05)

The trained weights are unchanged; the same three files are attached to the release v1.1.0.

### Added
- Installation with `pip install .` and the commands `sorani-hwr`, `sorani-hwr-app` and `sorani-hwr-weights`.
- Result fields `confidence` (geometric mean of the models' probabilities of the word), `share` (share among the
  candidates; `prob` is kept as an alias), `agreement` (how many models read the same word), `in_lexicon`, `no_list_word`, `fallback` and
  `needs_review`; `--review-below` flags results with low confidence and empty results.
- Your own word list: `--lexicon-file` on the command line, upload on the web page, `Recognizer.load_lexicon()`.
- Command-line output as CSV, TSV, JSON or JSON Lines, written row by row; progress for large folders.
- `tools/benchmark.py` for speed measurements; `tools/evaluate.py --set I` and raw counts; `--json` output.
- `--seeds` option of the web app; JSON error messages; input validation.
- README: virtual-environment step, CPU-only PyTorch, the HTTP interface, `evaluate.py` paths, `benchmark.py`.
- Tests for the command line, the web app, the tools, batch independence, word lists, EXIF orientation and the
  readings of the example images; GitHub Actions on Linux and Windows.
- `CITATION.cff`, model card, licence of the weights (`weights/LICENSE.md`).

### Changed
- Python 3.10 or newer is required (Python 3.9 reached its end of life in October 2025).
- Source code moved to `src/sorani_hwr/`; the web page is part of the package; `LICENSE` renamed `LICENSE.txt`.
- `weights/config.json` moved to `src/sorani_hwr/data/config.json`; weights are also found in the user cache folder.
- Each image is processed at its own width, so its result no longer depends on the other images of a batch.
- "Only words from the list" now returns only list words; if none is within reach, the result is empty and marked
  `no_list_word`, with the best reading in `fallback` (before: a reading outside the list was returned unmarked).
- Words from a word list keep the spelling of the list; word lists are no longer altered when built
  (words ending in a consonant h could not be matched before); Arabic diacritics are removed when normalising.
- The command line takes any word list with `--lexicon-file FILE`; `--lexicon` still uses
  `lexicon/sorani_hword_words.txt`. `--csv` is now `--output` (the old name still works). Options can no longer be
  abbreviated. `python -m sorani_hwr.cli` is now `sorani-hwr` or `python -m sorani_hwr` (after installation).
- `tools/evaluate.py` stops if images are missing or the word list cannot be loaded.
- The example images now come only from adult writers, and their file names no longer contain form numbers.
- `needs_review` is also set when no model read the result on its own (a word chosen only from the word list).

### Fixed
- An empty or unreadable file no longer breaks a whole web request or command-line run.
- Sorani output no longer fails on Windows when the command-line output is redirected.
- JPEG photos are turned upright according to their EXIF orientation.
- Missing weight files are reported instead of crashing every start; launchers always check all three files.
- Float images and grey-plus-alpha images are converted correctly.

## 1.0.0 (2026-12-02)
First release.
