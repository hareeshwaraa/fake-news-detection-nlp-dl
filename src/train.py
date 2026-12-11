"""CLI training and evaluation pipeline for Fake News Detection."""

import argparse
import json
import os

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import ReduceLROnPlateau
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

from .model import build_lstm_model, load_glove_embeddings
from .preprocess import clean_text, get_stopword_set


def train_pipeline(
    true_csv: str,
    fake_csv: str,
    glove_path: str | None = None,
    output_dir: str = "artifacts",
    max_features: int = 10000,
    maxlen: int = 300,
    batch_size: int = 256,
    epochs: int = 3,
    test_size: float = 0.25,
) -> None:
    """Load datasets, preprocess text, train the LSTM classifier, and save artifacts."""
    true_df = pd.read_csv(true_csv)
    fake_df = pd.read_csv(fake_csv)
    true_df["category"] = 1
    fake_df["category"] = 0

    df = pd.concat([true_df, fake_df], ignore_index=True)
    stop_words = get_stopword_set()
    df["clean_text"] = df["text"].fillna("").apply(lambda t: clean_text(t, stop_words))

    x_train_raw, x_test_raw, y_train, y_test = train_test_split(
        df["clean_text"], df["category"], test_size=test_size, random_state=0
    )

    tokenizer = Tokenizer(num_words=max_features)
    tokenizer.fit_on_texts(x_train_raw)
    x_train = pad_sequences(tokenizer.texts_to_sequences(x_train_raw), maxlen=maxlen)
    x_test = pad_sequences(tokenizer.texts_to_sequences(x_test_raw), maxlen=maxlen)

    embedding_matrix = None
    embed_size = 100
    if glove_path:
        embedding_matrix, embed_size = load_glove_embeddings(
            glove_path, tokenizer.word_index, max_features
        )

    model = build_lstm_model(
        max_features=max_features,
        maxlen=maxlen,
        embed_size=embed_size,
        embedding_matrix=embedding_matrix,
    )

    lr_scheduler = ReduceLROnPlateau(
        monitor="val_accuracy", factor=0.5, patience=2, verbose=1, min_lr=1e-5
    )
    model.fit(
        x_train,
        y_train,
        batch_size=batch_size,
        validation_data=(x_test, y_test),
        epochs=epochs,
        callbacks=[lr_scheduler],
    )

    train_acc = model.evaluate(x_train, y_train, verbose=0)[1] * 100
    test_acc = model.evaluate(x_test, y_test, verbose=0)[1] * 100
    print(f"Training Accuracy: {train_acc:.2f}%")
    print(f"Test Accuracy: {test_acc:.2f}%")

    preds = (model.predict(x_test) > 0.5).astype("int32").ravel()
    print(classification_report(y_test, preds, target_names=["Fake", "Not Fake"]))
    print("Confusion Matrix:\n", confusion_matrix(y_test, preds))

    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, "fake_news_weights.h5")
    tokenizer_path = os.path.join(output_dir, "tokenizer.json")
    model.save(model_path)
    with open(tokenizer_path, "w", encoding="utf-8") as f:
        json.dump(tokenizer.to_json(), f)
    print(f"Saved model to {model_path} and tokenizer to {tokenizer_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Fake News LSTM classifier.")
    parser.add_argument("--true-csv", required=True, help="Path to True.csv dataset")
    parser.add_argument("--fake-csv", required=True, help="Path to Fake.csv dataset")
    parser.add_argument("--glove-path", default=None, help="Optional path to GloVe embeddings")
    parser.add_argument("--output-dir", default="artifacts", help="Directory for saved weights")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=256, help="Training batch size")
    args = parser.parse_args()

    train_pipeline(
        true_csv=args.true_csv,
        fake_csv=args.fake_csv,
        glove_path=args.glove_path,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
