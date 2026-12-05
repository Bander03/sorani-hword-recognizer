# Model card: Sorani-HWord ConvNeXt-Tiny CRNN-CTC (trained weights, first released with v1.0.0; attached to release v1.1.0)

**Task.** Reading one handwritten Central Kurdish (Sorani) word from an image (offline handwriting, word level).
Output: a sequence of the 33 letters of the Sorani alphabet.

**Architecture.** ConvNeXt-Tiny feature extractor (1-channel 4×4 stem, downsampling only in height after the stem),
a convolution that collapses the height, a transposed convolution that doubles the time steps, a 2-layer
bidirectional LSTM (256 units per direction) and a linear layer with 34 outputs (33 letters + CTC blank).
32.4 million parameters per model. Input: grey image, height 96 px, width 16–320 px. Three models trained with
seeds 1, 2 and 3; the release stores them in 16-bit floating point.

**Training data.** Sorani-HWord (doi:10.17632/7g543z2yty.1): 46,347 word images from 951 forms (one writer per
form), written in 2026 in the Sulaymaniyah and Halabja governorates, scanned at 600 dpi. Forms were split 80/10/10
into training, validation and test writers; in addition 10% of the words were held out from training and validation.
Details: the authors' study (manuscript in preparation).

**Evaluation.** See README "Accuracy". Main figures: single model 9.00 ± 0.20% CER / 38.20 ± 0.62% WER on unseen
writers (Test-I); ensemble 8.05% CER / 33.92% WER on Test A, 4.22% / 13.90% with a word list containing about 90% of the test
words, 2.87% / 7.32% with all test words in the list (upper bound); a native reader reached 5.81% CER / 14.67% WER on
300 test images.

**Intended use.** Reading single handwritten Sorani words for research, teaching, digitisation and pre-annotation,
with a person checking uncertain results.

**Not intended for.** Decisions about individuals (for example grading or identification of writers), printed text,
text lines or pages without prior word segmentation, other languages or scripts.

**Known limitations.** Writers from two cities only; no digits or punctuation; about one word in three contains a
reading error without a word list; confidence values are not calibrated; a final consonant h is shown as ە
unless a word list gives the spelling.

**Licence.** CC BY-NC 4.0 (see `weights/LICENSE.md`); the writers agreed to release for non-commercial research.
