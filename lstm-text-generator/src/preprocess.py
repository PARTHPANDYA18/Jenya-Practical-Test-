import string
import numpy as np

def load_text(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read().lower()
    return text


def clean_text(text):
    translator = str.maketrans('', '', string.punctuation)
    return text.translate(translator)


def create_sequences(text, seq_length=40):
    chars = sorted(list(set(text)))
    char_to_idx = {c: i for i, c in enumerate(chars)}
    idx_to_char = {i: c for i, c in enumerate(chars)}

    sequences = []
    next_chars = []

    for i in range(0, len(text) - seq_length):
        sequences.append([char_to_idx[c] for c in text[i:i + seq_length]])
        next_chars.append(char_to_idx[text[i + seq_length]])

    X = np.array(sequences)
    y = np.array(next_chars)

    return X, y, char_to_idx, idx_to_char, len(chars)
