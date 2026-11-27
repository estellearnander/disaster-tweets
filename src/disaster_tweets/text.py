"""Text cleaning, tokenisation, vocabulary and padding.

Steps follow d2l 9.2 (Converting Raw Text into Sequence Data): preprocess the
raw text, split it into tokens, build a vocabulary that maps each token to an
index, and convert each text into a sequence of indices.
The vocabulary and padding code follows the course Twitter baseline notebook
(build_vocab and encode_text, with <PAD> = 0 and <OOV> = 1).
"""

import html
import re
from collections import Counter
from urllib.parse import unquote

import pandas as pd
import torch

PAD_TOKEN = "<PAD>"
OOV_TOKEN = "<OOV>"
PAD_INDEX = 0
OOV_INDEX = 1

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
MENTION_PATTERN = re.compile(r"@\w+")
NON_ALPHANUMERIC_PATTERN = re.compile(r"[^a-z0-9]+")
WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Full cleaning for the TF-IDF baseline and the sequence model.

    Example: "Fire @NYPD near #Brooklyn http://t.co/x &amp; more"
          -> "fire user near brooklyn url more"
    """
    text = html.unescape(text)                      # "&amp;" -> "&"
    text = URL_PATTERN.sub(" url ", text)            # links -> placeholder token
    text = MENTION_PATTERN.sub(" user ", text)       # @name -> placeholder token
    text = text.replace("#", " ")                   # "#earthquake" -> "earthquake"
    text = text.lower()
    text = NON_ALPHANUMERIC_PATTERN.sub(" ", text)  # punctuation and symbols -> space
    text = WHITESPACE_PATTERN.sub(" ", text).strip()
    return text


def clean_text_light(text: str) -> str:
    """Light cleaning for the transformer, whose own subword tokenizer handles the rest.

    Links and mentions become HTTPURL and @USER, the tokens BERTweet was pretrained with
    (BERTweet model card, vinai/bertweet-base); for RoBERTa they are ordinary tokens.

    Example: "Fire @NYPD near #Brooklyn http://t.co/x &amp; more"
          -> "Fire @USER near #Brooklyn HTTPURL & more"
    """
    text = html.unescape(text)
    text = URL_PATTERN.sub("HTTPURL", text)
    text = MENTION_PATTERN.sub("@USER", text)
    text = WHITESPACE_PATTERN.sub(" ", text).strip()
    return text


def decode_keyword(keyword) -> str:
    """Turn the URL-encoded keyword ("body%20bags") into plain text ("body bags").

    Missing keywords become an empty string.
    """
    if pd.isna(keyword):
        return ""
    return unquote(str(keyword))


def build_input_texts(df: pd.DataFrame, use_keyword: bool = False, light: bool = False) -> list[str]:
    """Clean the text column and, if asked, put the decoded keyword in front of it."""
    cleaner = clean_text_light if light else clean_text
    texts = []
    for keyword, text in zip(df["keyword"], df["text"]):
        cleaned = cleaner(text)
        if use_keyword:
            keyword_text = decode_keyword(keyword)
            if not light:
                keyword_text = clean_text(keyword_text)
            cleaned = f"{keyword_text} {cleaned}".strip()
        texts.append(cleaned)
    return texts


def tokenize(text: str) -> list[str]:
    """Word-level tokenisation on spaces (lecture 18, slide 3: word tokens)."""
    return text.split()


def build_vocab(token_lists: list[list[str]], min_freq: int = 2) -> dict[str, int]:
    """Map every token seen at least min_freq times to an index.

    Index 0 is <PAD> and index 1 is <OOV>, as in the course Twitter baseline notebook.
    Tokens are ordered by frequency, then alphabetically, so the result is reproducible.
    Build it from the training split only, so validation words do not leak in.
    """
    counter = Counter()
    for tokens in token_lists:
        counter.update(tokens)

    vocab = {PAD_TOKEN: PAD_INDEX, OOV_TOKEN: OOV_INDEX}
    frequent_tokens = sorted(
        (token for token, count in counter.items() if count >= min_freq),
        key=lambda token: (-counter[token], token),
    )
    for token in frequent_tokens:
        vocab[token] = len(vocab)
    return vocab


def encode_tokens(
    token_lists: list[list[str]], vocab: dict[str, int], max_length: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert token lists into a padded index tensor of shape [N, max_length].

    Unknown tokens become <OOV>. Shorter sequences are padded with <PAD> at the
    end and longer ones are cropped (lecture 17, slide 8).
    Also returns the true length of each sequence (at least 1), which the
    sequence model can use to ignore the padding.
    """
    sequences = []
    lengths = []
    for tokens in token_lists:
        indices = [vocab.get(token, OOV_INDEX) for token in tokens][:max_length]
        lengths.append(max(len(indices), 1))
        indices = indices + [PAD_INDEX] * (max_length - len(indices))
        sequences.append(indices)
    return torch.tensor(sequences, dtype=torch.long), torch.tensor(lengths, dtype=torch.long)
