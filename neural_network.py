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

    def backward(self, grad_output):
        m = self.inputs.shape[0]
        dZ = self.activation_function.backward(grad_output)
        self.dW = self.inputs.T @ dZ / m
        self.db = np.sum(dZ, axis=0, keepdims=True) / m
        return dZ @ self.weights.T
