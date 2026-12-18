import numpy as np


class ActivationFunction:
    def forward(self, z):
        raise NotImplementedError

    def backward(self, grad_output):
        raise NotImplementedError


class Sigmoid(ActivationFunction):
    def forward(self, z):
        self.out = 1 / (1 + np.exp(-np.clip(z, -500, 500)))
        return self.out

    def backward(self, grad_output):
        return grad_output * self.out * (1 - self.out)


class ReLU(ActivationFunction):
    def forward(self, z):
        self.z = z
        return np.maximum(0, z)

    def backward(self, grad_output):
        return grad_output * (self.z > 0)


class Softmax(ActivationFunction):
    def forward(self, z):
        z = z - np.max(z, axis=1, keepdims=True)
        e = np.exp(z)
        self.out = e / np.sum(e, axis=1, keepdims=True)
        return self.out

    def backward(self, grad_output):
        dot = np.sum(grad_output * self.out, axis=1, keepdims=True)
        return self.out * (grad_output - dot)


class CategoricalCrossEntropy:
    def forward(self, y_true, y_pred):
        y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
        return -np.mean(np.sum(y_true * np.log(y_pred), axis=1))


class HiddenLayer:
    def __init__(self, n_in, n_out, activation_function):
        self.n_in = n_in
        self.neurons = n_out
        self.activation_function = activation_function

        self.weights = np.random.randn(n_in, n_out)
        self.biases = np.zeros((1, n_out))

        self.inputs = None
        self.dW = None
        self.db = None

    def forward(self, inputs):
        self.inputs = inputs
        Z = inputs @ self.weights + self.biases
        return self.activation_function.forward(Z)

    def backward(self, grad_output):
        m = self.inputs.shape[0]
        dZ = self.activation_function.backward(grad_output)
        self.dW = self.inputs.T @ dZ / m
        self.db = np.sum(dZ, axis=0, keepdims=True) / m
        return dZ @ self.weights.T


class OutputLayer:
    def __init__(self, n_in, n_out=10):
        self.n_in = n_in
        self.neurons = n_out
        self.activation_function = Softmax()

        self.weights = np.random.randn(n_in, n_out)
        self.biases = np.zeros((1, n_out))

        self.inputs = None
        self.dW = None
        self.db = None

    def forward(self, inputs):
        self.inputs = inputs
        Z = inputs @ self.weights + self.biases
        return self.activation_function.forward(Z)

    def backward(self, y_true):
        m = self.inputs.shape[0]
        dZ = self.activation_function.out - y_true
        self.dW = self.inputs.T @ dZ / m
        self.db = np.sum(dZ, axis=0, keepdims=True) / m
        return dZ @ self.weights.T


class NeuralNetwork:
    def __init__(self, input_size, hidden_layers, neurons_per_layer, activation_function):
        if len(neurons_per_layer) != hidden_layers:
            raise ValueError("Number of entries in neurons_per_layer must match hidden_layers")

        if any(neurons <= 0 for neurons in neurons_per_layer):
            raise ValueError("Each hidden layer must have a positive number of neurons")

        if activation_function == "sigmoid":
            activation_class = Sigmoid
        elif activation_function == "relu":
            activation_class = ReLU
        else:
            raise ValueError("activation_function must be 'sigmoid' or 'relu'")

        self.hidden_layers = []
        previous_size = input_size

        for neurons in neurons_per_layer:
            activation = activation_class()
            layer = HiddenLayer(previous_size, neurons, activation)
            self.hidden_layers.append(layer)
            previous_size = neurons

        self.output_layer = OutputLayer(previous_size, 10)
        self.loss_function = CategoricalCrossEntropy()

    def forward(self, X):
        out = X
        for layer in self.hidden_layers:
            out = layer.forward(out)
        return self.output_layer.forward(out)

    def backward(self, y_true):
        grad = self.output_layer.backward(y_true)
        for layer in reversed(self.hidden_layers):
            grad = layer.backward(grad)

    def update_parameters(self, learning_rate):
        for layer in self.hidden_layers:
            layer.weights -= learning_rate * layer.dW
            layer.biases -= learning_rate * layer.db

        self.output_layer.weights -= learning_rate * self.output_layer.dW
        self.output_layer.biases -= learning_rate * self.output_layer.db
