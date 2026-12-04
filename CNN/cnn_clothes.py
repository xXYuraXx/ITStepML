from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers


def load_data():
    assets_dir = Path(__file__).resolve().parent.parent / "NN" / "assets"
    train_csv = assets_dir / "fashion-mnist_train.csv"
    test_csv = assets_dir / "fashion-mnist_test.csv"

    if train_csv.exists() and test_csv.exists():
        df_train = pd.read_csv(train_csv)
        df_test = pd.read_csv(test_csv)
        x_train = df_train.drop(columns=["label"]).values.astype("float32") / 255.0
        y_train = df_train["label"].values
        x_test = df_test.drop(columns=["label"]).values.astype("float32") / 255.0
        y_test = df_test["label"].values
        x_train = x_train.reshape(-1, 28, 28, 1)
        x_test = x_test.reshape(-1, 28, 28, 1)
    else:
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
        x_train = x_train.astype("float32")[..., None] / 255.0
        x_test = x_test.astype("float32")[..., None] / 255.0

    return x_train, y_train, x_test, y_test


def build_model():
    model = tf.keras.Sequential(
        [
            layers.Input(shape=(28, 28, 1)),
            layers.Conv2D(32, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(10, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_history(history, out_path: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history.history["accuracy"], label="Train accuracy")
    ax1.plot(history.history["val_accuracy"], label="Val accuracy")
    ax1.set_title("Accuracy over epochs")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()

    ax2.plot(history.history["loss"], label="Train loss")
    ax2.plot(history.history["val_loss"], label="Val loss")
    ax2.set_title("Loss over epochs")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.show()


def main():
    x_train, y_train, x_test, y_test = load_data()
    model = build_model()
    model.summary()

    history = model.fit(
        x_train,
        y_train,
        epochs=5,
        batch_size=64,
        validation_data=(x_test, y_test),
    )

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nTest accuracy: {test_acc:.4f}, Test loss: {test_loss:.4f}")

    plot_history(history, Path(__file__).resolve().parent / "history.png")


if __name__ == "__main__":
    main()
