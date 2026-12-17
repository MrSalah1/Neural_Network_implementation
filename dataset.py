from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt

"""Data is already splited 60k sample for training and 10k sample for testing """
class Dataset:
    def __init__(self):
        (self.X_train, self.y_train), (self.X_test, self.y_test) = mnist.load_data()

    def plot_sample(self, count):
        plt.figure(figsize=(10, 3))
        for i in range(count):
            plt.subplot(1, count, i + 1)
            plt.imshow(self.X_train[i], cmap="gray")
            plt.title(f"{self.y_train[i]}")
            plt.axis("off")
        plt.tight_layout()
        plt.show()


class Processor:
    @staticmethod
    def preprocessing(dataset, num_classes=10):
        """Ranging each pixel value from 0 to 1 and transforming y to a vector with 1 on the correct label"""
        X_train = dataset.X_train.reshape(-1, 784).astype("float32") / 255.0
        X_test = dataset.X_test.reshape(-1, 784).astype("float32") / 255.0
        y_train = to_categorical(dataset.y_train, num_classes)
        y_test = to_categorical(dataset.y_test, num_classes)
        return X_train, X_test, y_train, y_test

