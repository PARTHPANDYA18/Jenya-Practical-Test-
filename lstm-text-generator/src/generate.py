import numpy as np
from tensorflow.keras.models import load_model
from preprocess import load_text, clean_text, create_sequences

SEQ_LENGTH = 40
model = load_model("model.h5")

text = clean_text(load_text("data/shakespeare.txt"))
X, y, char_to_idx, idx_to_char, vocab_size = create_sequences(text, SEQ_LENGTH)

def generate_text(seed, length=300):
    result = seed.lower()

    for _ in range(length):
        sequence = [char_to_idx[c] for c in result[-SEQ_LENGTH:]]
        sequence = np.array(sequence).reshape(1, -1)

        prediction = model.predict(sequence, verbose=0)
        next_char = idx_to_char[np.argmax(prediction)]

        result += next_char

    return result
