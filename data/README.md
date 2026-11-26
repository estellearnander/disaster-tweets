# Data

The data is not included in this repository (Assignment 3 rules).

1. Open https://www.kaggle.com/competitions/nlp-getting-started
2. Click "Join Competition" and accept the rules.
3. Go to the Data tab and download `train.csv` and `test.csv`.
4. Put both files in this `data/` folder:

```
data/train.csv   7,613 labelled tweets (id, keyword, location, text, target)
data/test.csv    3,263 unlabelled tweets (id, keyword, location, text)
```

Permitted-data note: only these two Kaggle files are used. The publicly available
labels of the original "Disasters on social media" dataset and any other external
labelled tweets are not used. Pretrained models and embeddings used are listed in
the main README.

## Pretrained word vectors (GloVe, Twitter)

The sequence model starts from GloVe word vectors trained on 2 billion tweets
(Pennington, Socher and Manning, 2014, https://nlp.stanford.edu/projects/glove/).
Only the 100-dimensional file is used. From the project root:

```bash
cd data
curl -L -O https://huggingface.co/stanfordnlp/glove/resolve/main/glove.twitter.27B.zip
unzip glove.twitter.27B.zip glove.twitter.27B.100d.txt
rm glove.twitter.27B.zip
cd ..
```

The file is the official Stanford NLP copy on Hugging Face (`stanfordnlp/glove`); the
original link https://nlp.stanford.edu/data/glove.twitter.27B.zip serves the same file.

This leaves `data/glove.twitter.27B.100d.txt` (about 1 GB). It is not included in the zip.
