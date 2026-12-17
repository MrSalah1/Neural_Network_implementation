from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

SEED = 42

"""The official 60k training set is split into 54k train and 6k validation; the 10k test set is kept separate"""
class Dataset:
    def __init__(self):
        (self.X_train, self.y_train), (self.X_test, self.y_test) = fashion_mnist.load_data()

        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            self.X_train,
            self.y_train,
            test_size=6000,
            random_state=SEED,
            stratify=self.y_train,
        )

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
        X_val = dataset.X_val.reshape(-1, 784).astype("float32") / 255.0
        X_test = dataset.X_test.reshape(-1, 784).astype("float32") / 255.0
        y_train = to_categorical(dataset.y_train, num_classes)
        y_val = to_categorical(dataset.y_val, num_classes)
        y_test = to_categorical(dataset.y_test, num_classes)
        return X_train, X_val, X_test, y_train, y_val, y_test

