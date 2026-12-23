import random
from graph_utils import Value

class Module:
    def parameters(self):
        return []
    
    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0.0

class Neuron(Module):
    def __init__(self, n_inputs, nonlin=True):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(n_inputs)]
        self.b = Value(0.0)
        self.nonlin = nonlin

    def __call__(self, x):
        assert len(x) == len(self.w), f"Expected {len(self.w)} inputs, received {len(x)}"
        out = self.b
        for wi, xi in zip(self.w, x):
            out = out + wi * xi
        return out.relu() if self.nonlin else out

    def parameters(self):
        return self.w + [self.b]


class Layer(Module):
    def __init__(self, n_inputs, n_outputs, nonlin=True):
        self.neurons = [Neuron(n_inputs, nonlin) for _ in range(n_outputs)]

    def __call__(self, x):
        return [n(x) for n in self.neurons]

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]


class MLP(Module):
    def __init__(self, n_inputs, layer_sizes):
        sizes = [n_inputs] + layer_sizes
        self.layers = []

        for i in range(len(layer_sizes)):
            is_last = i == len(layer_sizes) - 1 #relu on hidden layers not out
            self.layers.append(Layer(sizes[i], sizes[i + 1], nonlin=not is_last))

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)

        if len(x) == 1:
            return x[0]
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]