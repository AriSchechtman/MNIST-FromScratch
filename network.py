import numpy as np

class Network:
    def __init__(self, layers: list[int]):
        self.layers = layers # later add option to customize activation function on init. Need to change feed_through and _gradient
        self.weights = []
        self.bias = []
        self.rng = np.random.default_rng(0)

        last_layer_size = None
        for layer_size in layers:
            if last_layer_size:
                self.weights.append(self.rng.normal(size=(layer_size, last_layer_size), scale=np.sqrt(2 / last_layer_size)))
                self.bias.append(np.zeros((layer_size, 1)))

            last_layer_size = layer_size

    def run_gradient(self, data, labels, batch_size, eta0, epochs):
        for epoch in range(epochs):
            eta = eta0 / (epoch + 1)

            random_indices = self.rng.permutation(len(data))
            epoch_data = data[random_indices]
            epoch_labels = labels[random_indices]

            
            for batch_count in range(len(data) // batch_size):
                batch_data = epoch_data[batch_count*batch_size:(batch_count + 1)*batch_size]
                batch_labels = epoch_labels[batch_count*batch_size:(batch_count + 1)*batch_size]
                grad = self._gradient(batch_data, batch_labels)

                for i in range(len(self.layers) - 1):
                    self.weights[i] = self.weights[i] - (eta * grad[0][i])
                    self.bias[i] = self.bias[i] - (eta * grad[1][i])

            print(f"Epoch {epoch}")


    def feed_through(self, data): # Data is batch_size x 784
        data = np.transpose(data) # Now data is 784 x batch_size
        z = []
        a = [data] # first entry in a is just the input
        for layer in range(len(self.weights)):
            z_value = self.weights[layer] @ a[-1] + self.bias[layer]
            a_value = np.maximum(0, z_value)
            z.append(z_value)
            a.append(a_value)
        
        a[-1] = self._soft_max(z[-1]) # Overwrites last relu activation with softmax

        return (z, a) # z and a are lists of matrixes with batch_size colmns

    def predict(self, data):
        return self.feed_through(data)[1][-1] # len(output layer) x batch_size

    def accuracy(self, data, labels):
        predicted_labels = np.argmax(self.predict(data), axis=0)
        correct = 0
        for prediction, value in zip(predicted_labels, labels):
            if prediction == value:
                correct += 1
        return correct / len(labels)

    def _gradient(self, data, labels):
        z, a = self.feed_through(data)
        batch_size = a[-1].shape[1]

         # Output layer: softmax + cross-entropy gives dL/dz = (prediction - one_hot) / batch_size
        delta = a[-1].copy()
        delta[labels, np.arange(batch_size)] -= 1
        delta /= batch_size

        num_layers = len(self.weights)
        dL_dw = [None] * num_layers
        dL_db = [None] * num_layers

        # Go backwards from the last layer to the first
        for i in reversed(range(num_layers)):
            # a[i] is input to layer i
            # a[0] is input data
            dL_dw[i] = delta @ a[i].T                       # (out x batch) @ (batch x in). out x in
            dL_db[i] = np.sum(delta, axis=1, keepdims=True)  # sum over the batch. out x 1

            if i > 0:
                # Send delta back through W[i] then through ReLU of last layer
                delta = (self.weights[i].T @ delta) * (z[i - 1] > 0)

        return (dL_dw, dL_db)
    
    def _soft_max(self, x):
        shifted_x = x - np.max(x, axis=0, keepdims=True)
        exp_x = np.exp(shifted_x)
        return exp_x / np.sum(exp_x, axis=0, keepdims=True)

if __name__ == "__main__":
    network = Network([784, 128, 64, 10])
    print(f"Bias: {network.bias}")
    print(f"Weights: {network.weights}")