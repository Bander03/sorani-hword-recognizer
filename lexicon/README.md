# Word lists

A word list is a UTF-8 text file with one word per line (anything after the first space is ignored). Give it to the
recognizer with `--lexicon-file FILE` (command line and web page) or upload it on the web page. Words keep the
spelling of the list in the output; words with characters outside the 33 Sorani letters are skipped.

To use the words of the Sorani-HWord dataset (doi:10.17632/7g543z2yty.1), download the dataset and run:

```bash
python tools/build_lexicon.py --manifest "<Sorani-HWord>/manifest.csv" --column ground_truth --out lexicon/sorani_hword_words.txt
```

Use `--column` if the word column of your CSV file has another name. The tool reports how many words it kept and
skipped. Files in this folder ending in `.txt` are not tracked by git.
