from src.preprocess import DEFAULT_STOPWORDS, clean_text


def test_clean_text_strips_html_urls_and_stopwords():
    raw = "<p>The president visited https://example.com today!</p>"
    cleaned = clean_text(raw, stop_words=DEFAULT_STOPWORDS | {"!"})
    assert "http" not in cleaned
    assert "<p>" not in cleaned
    assert "president" in cleaned
    assert "visited" in cleaned


def test_clean_text_handles_empty_or_non_string_input():
    assert clean_text("") == "placeholder"
    assert clean_text("   ") == "placeholder"
    assert clean_text(None) == "placeholder"  # type: ignore[arg-type]


def test_format_prediction_real_and_fake():
    from src.predict import format_prediction

    real_res = format_prediction(0.92)
    assert real_res["label"] == "Real"
    assert real_res["confidence"] == 0.92

    fake_res = format_prediction(0.15)
    assert fake_res["label"] == "Fake"
    assert fake_res["confidence"] == 0.85
