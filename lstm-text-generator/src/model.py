from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense


def build_model(vocab_size, seq_length):
    model = Sequential()
    model.add(Embedding(vocab_size, 64, input_length=seq_length))
    model.add(LSTM(256, return_sequences=False))
    model.add(Dense(vocab_size, activation='softmax'))

    model.compile(
        loss='sparse_categorical_crossentropy',
        optimizer='adam'
    )

    return model
