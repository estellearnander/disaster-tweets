from disaster_tweets import classification_scores, make_baseline


def test_classification_scores_uses_class_1_as_positive():
    # 2 true positives, 1 false positive, 1 false negative
    scores = classification_scores([1, 1, 1, 0, 0], [1, 1, 0, 1, 0])
    assert round(scores["precision"], 3) == round(2 / 3, 3)
    assert round(scores["recall"], 3) == round(2 / 3, 3)
    assert round(scores["f1"], 3) == round(2 / 3, 3)


def test_baseline_fits_and_predicts_0_or_1():
    texts = ["forest fire near town", "fire evacuation now", "i love this song", "great song today"] * 3
    labels = [1, 1, 0, 0] * 3
    model = make_baseline(C=1.0).fit(texts, labels)
    predictions = model.predict(["fire near the town", "love this song"])
    assert set(predictions) <= {0, 1}
    assert len(predictions) == 2
