"""LSTM + GloVe model construction and embedding loader for fake news detection."""

import numpy as np
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Embedding, LSTM


def load_glove_embeddings(
    embedding_file: str,
    word_index: dict[str, int],
    max_features: int,
) -> tuple[np.ndarray, int]:
    """Build an embedding matrix initialized from a pre-trained GloVe text file."""
    embeddings_index: dict[str, np.ndarray] = {}
    with open(embedding_file, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip().rsplit(" ")
            word, coefs = parts[0], np.asarray(parts[1:], dtype="float32")
            embeddings_index[word] = coefs

    all_embs = np.stack(list(embeddings_index.values()))
    emb_mean, emb_std = all_embs.mean(), all_embs.std()
    embed_size = all_embs.shape[1]

    nb_words = min(max_features, len(word_index) + 1)
    embedding_matrix = np.random.normal(emb_mean, emb_std, (nb_words, embed_size))
    for word, idx in word_index.items():
        if idx >= nb_words:
            continue
        vec = embeddings_index.get(word)
        if vec is not None:
            embedding_matrix[idx] = vec

    return embedding_matrix, embed_size


def build_lstm_model(
    max_features: int = 10000,
    maxlen: int = 300,
    embed_size: int = 100,
    embedding_matrix: np.ndarray | None = None,
) -> Sequential:
    """Build the stacked LSTM binary classifier matching the notebook architecture."""
    model = Sequential()
    if embedding_matrix is not None:
        model.add(
            Embedding(
                input_dim=embedding_matrix.shape[0],
                output_dim=embed_size,
                weights=[embedding_matrix],
                input_length=maxlen,
                trainable=False,
            )
        )
    else:
        model.add(
            Embedding(
                input_dim=max_features,
                output_dim=embed_size,
                input_length=maxlen,
            )
        )

    model.add(LSTM(units=128, return_sequences=True, recurrent_dropout=0.25, dropout=0.25))
    model.add(LSTM(units=64, recurrent_dropout=0.25, dropout=0.25))
    model.add(Dense(units=32, activation="relu"))
    model.add(Dense(1, activation="sigmoid"))
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model
