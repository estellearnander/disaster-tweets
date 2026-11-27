from disaster_tweets import (
    OOV_INDEX,
    PAD_INDEX,
    build_vocab,
    clean_text,
    clean_text_light,
    decode_keyword,
    encode_tokens,
)


def test_clean_text_replaces_urls_mentions_html_and_hashtags():
    raw = "Fire @NYPD near #Brooklyn http://t.co/abc123 &amp; more!!"
    assert clean_text(raw) == "fire user near brooklyn url more"


def test_clean_text_light_keeps_case_and_symbols():
    raw = "Fire @NYPD near #Brooklyn http://t.co/abc123 &amp; more!!"
    assert clean_text_light(raw) == "Fire @USER near #Brooklyn HTTPURL & more!!"


def test_decode_keyword():
    assert decode_keyword("body%20bags") == "body bags"
    assert decode_keyword(float("nan")) == ""


def test_build_vocab_reserves_pad_and_oov_and_applies_min_freq():
    vocab = build_vocab([["fire", "fire", "flood"], ["fire"]], min_freq=2)
    assert vocab["<PAD>"] == PAD_INDEX == 0
    assert vocab["<OOV>"] == OOV_INDEX == 1
    assert "fire" in vocab
    assert "flood" not in vocab  # seen once, below min_freq


def test_encode_tokens_pads_to_max_length():
    vocab = {"<PAD>": 0, "<OOV>": 1, "fire": 2}
    sequences, lengths = encode_tokens([["fire", "unknown"]], vocab, max_length=5)
    assert sequences.shape == (1, 5)
    assert sequences[0].tolist() == [2, 1, 0, 0, 0]
    assert lengths.tolist() == [2]


def test_encode_tokens_crops_long_sequences():
    vocab = {"<PAD>": 0, "<OOV>": 1, "fire": 2}
    sequences, lengths = encode_tokens([["fire"] * 10], vocab, max_length=4)
    assert sequences.shape == (1, 4)
    assert lengths.tolist() == [4]
