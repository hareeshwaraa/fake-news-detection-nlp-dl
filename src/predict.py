"""CLI inference helper for classifying news articles as Real or Fake."""

import argparse
import json


def format_prediction(probability: float, threshold: float = 0.5) -> dict[str, str | float]:
    """Convert raw sigmoid probability into a human-readable classification result."""
    is_real = probability >= threshold
    confidence = probability if is_real else 1.0 - probability
    return {
        "label": "Real" if is_real else "Fake",
        "confidence": round(float(confidence), 4),
        "raw_score": round(float(probability), 4),
    }


def predict_article(
    text: str,
    model_path: str,
    tokenizer_path: str,
    maxlen: int = 300,
) -> dict[str, str | float]:
    """Load saved artifacts and classify a single news article."""
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.preprocessing.text import tokenizer_from_json

    from .preprocess import clean_text

    with open(tokenizer_path, "r", encoding="utf-8") as f:
        tokenizer_json = json.load(f)
    tokenizer = tokenizer_from_json(tokenizer_json)
    model = load_model(model_path)

    cleaned = clean_text(text)
    seq = pad_sequences(tokenizer.texts_to_sequences([cleaned]), maxlen=maxlen)
    prob = float(model.predict(seq, verbose=0)[0][0])
    return format_prediction(prob)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict whether a news article is Real or Fake.")
    parser.add_argument("--text", required=True, help="News article text to classify")
    parser.add_argument("--model-path", default="artifacts/fake_news_weights.h5")
    parser.add_argument("--tokenizer-path", default="artifacts/tokenizer.json")
    args = parser.parse_args()

    result = predict_article(
        text=args.text,
        model_path=args.model_path,
        tokenizer_path=args.tokenizer_path,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
