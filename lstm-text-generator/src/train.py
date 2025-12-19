from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from preprocess import load_text, clean_text, create_sequences
from model import build_model

TEXT_PATH = "data/shakespeare.txt"
SEQ_LENGTH = 40

text = load_text(TEXT_PATH)
text = clean_text(text)

X, y, char_to_idx, idx_to_char, vocab_size = create_sequences(text, SEQ_LENGTH)

model = build_model(vocab_size, SEQ_LENGTH)

callbacks = [
    EarlyStopping(patience=3, restore_best_weights=True),
    ModelCheckpoint("model.h5", save_best_only=True)
]

model.fit(
    X, y,
    epochs=15,
    batch_size=128,
    validation_split=0.1,
    callbacks=callbacks
)
