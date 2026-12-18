import numpy as np
import matplotlib.pyplot as plt

from dataset import Dataset, Processor
from neural_network import NeuralNetwork

INPUT_SIZE = 784
NUM_CLASSES = 10
CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


def ask_int(prompt, min_value=1):
    while True:
        try:
            value = int(input(prompt))
            if value >= min_value:
                return value
            print(f"Please enter an integer >= {min_value}.")
        except ValueError:
            print("Invalid input. Please enter an integer.")


def ask_float(prompt):
    while True:
        try:
            value = float(input(prompt))
            if value > 0:
                return value
            print("Please enter a value greater than 0.")
        except ValueError:
            print("Invalid input. Please enter a number.")


def ask_activation():
    while True:
        value = input("Hidden-layer activation (sigmoid/relu): ").strip().lower()
        if value in ("sigmoid", "relu"):
            return value
        print("Please type 'sigmoid' or 'relu'.")


def get_user_config():
    hidden_layers = ask_int("Number of hidden layers: ")
    neurons_per_layer = [
        ask_int(f"Number of neurons in hidden layer {i + 1}: ")
        for i in range(hidden_layers)
    ]
    activation = ask_activation()
    learning_rate = ask_float("Learning rate (e.g. 0.1): ")
    epochs = ask_int("Number of epochs: ")
    batch_size = ask_int("Batch size (e.g. 64): ")
    return hidden_layers, neurons_per_layer, activation, learning_rate, epochs, batch_size


def check_data(X_train, y_train, X_val, y_val, X_test, y_test):
    for name, X in (("X_train", X_train), ("X_val", X_val), ("X_test", X_test)):
        if X.ndim != 2 or X.shape[1] != INPUT_SIZE:
            raise ValueError(f"{name} must have shape (n, {INPUT_SIZE}), got {X.shape}")
    for name, y in (("y_train", y_train), ("y_val", y_val), ("y_test", y_test)):
        if y.ndim != 2 or y.shape[1] != NUM_CLASSES:
            raise ValueError(f"{name} must be one-hot with {NUM_CLASSES} columns, got {y.shape}")
    print(f"Train: {X_train.shape} | Val: {X_val.shape} | Test: {X_test.shape}")


def show_predictions(model, X_test, y_test, num_samples=5):
    indices = np.random.choice(len(X_test), num_samples, replace=False)
    predicted_classes = model.predict(X_test[indices])
    actual_classes = np.argmax(y_test[indices], axis=1)

    fig, axes = plt.subplots(1, num_samples, figsize=(3 * num_samples, 4))
    axes = np.atleast_1d(axes)

    for ax, idx, predicted, actual in zip(axes, indices, predicted_classes, actual_classes):
        correct = predicted == actual
        label = "Correct" if correct else "Incorrect"

        ax.imshow(X_test[idx].reshape(28, 28), cmap="gray")
        ax.axis("off")
        ax.set_title(
            f"Actual: {CLASS_NAMES[actual]}\n"
            f"Predicted: {CLASS_NAMES[predicted]}\n"
            f"{label}",
            color="green" if correct else "red",
            fontsize=10,
        )
        print(f"Sample {idx}: actual={CLASS_NAMES[actual]}, "
              f"predicted={CLASS_NAMES[predicted]} -> {label}")

    plt.tight_layout()
    plt.show()


def main():
    print("Loading Fashion-MNIST...")
    dataset = Dataset()
    X_train, X_val, X_test, y_train, y_val, y_test = Processor.preprocessing(dataset)
    check_data(X_train, y_train, X_val, y_val, X_test, y_test)

    hidden_layers, neurons_per_layer, activation, learning_rate, epochs, batch_size = get_user_config()

    model = NeuralNetwork(INPUT_SIZE, hidden_layers, neurons_per_layer, activation)

    print("\nTraining...")
    model.fit(
        X_train, y_train, X_val, y_val,
        epochs=epochs, batch_size=batch_size, learning_rate=learning_rate,
    )

    print("\nFinal evaluation on the test set:")
    model.evaluate(X_test, y_test)  # prints test loss and accuracy

    print("\nPrediction demo on test samples:")
    show_predictions(model, X_test, y_test)


if __name__ == "__main__":
    main()
