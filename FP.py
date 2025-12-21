
import numpy as np
import matplotlib.pyplot as plt 

# Load MNIST npz
data = np.load("mnist.npz")
x_train = data['x_train']     
y_train = data['y_train']
x_test = data['x_test']         
y_test = data['y_test']

# validation set from training data (10%)
val_ratio = 0.1
val_size = int(x_train.shape[0] * val_ratio)

x_val = x_train[:val_size]
y_val = y_train[:val_size]

x_train = x_train[val_size:]
y_train = y_train[val_size:]

# Flatten and normalize all sets
X_train = x_train.reshape(x_train.shape[0], -1) / 255.0
X_val   = x_val.reshape(x_val.shape[0], -1) / 255.0
X_test  = x_test.reshape(x_test.shape[0], -1) / 255.0

# One-hot encoding for labels
def one_hot(y, num_classes=10):
    m = y.shape[0]
    one_hot_y = np.zeros((m, num_classes))
    one_hot_y[np.arange(m), y] = 1
    return one_hot_y

Y_train = one_hot(y_train)
Y_val   = one_hot(y_val)
Y_test  = one_hot(y_test)

# Visualize a sample image from the training set
sample_index = np.random.randint(0, x_train.shape[0])
plt.imshow(x_train[sample_index], cmap='gray')
plt.title(f"Label: {y_train[sample_index]}")

plt.savefig("sample_image.png")
print("Image saved as sample_image.png")

# Print dataset shapes
print("Train set:", X_train.shape, Y_train.shape)
print("Validation set:", X_val.shape, Y_val.shape)
print("Test set:", X_test.shape, Y_test.shape)

# Activation functions and their derivatives
def sigmoid(Z):
    return 1 / (1 + np.exp(-Z))

def sigmoid_derivative(A):
    # FIX: sigmoid derivative must take ACTIVATION (A), not Z
    return A * (1 - A)

def relu(Z):
    return np.maximum(0, Z)

def relu_derivative(Z):
    # ReLU derivative is computed using Z
    return (Z > 0).astype(float)

def softmax(Z):
    expZ = np.exp(Z - np.max(Z, axis=1, keepdims=True))
    return expZ / np.sum(expZ, axis=1, keepdims=True)

def initialize_parameters(layer_sizes):
    parameters = {}
    L = len(layer_sizes)
    for l in range(1, L):
        fan_in = layer_sizes[l-1]
        parameters['W' + str(l)] = (
            np.random.randn(fan_in, layer_sizes[l]) * np.sqrt(2. / fan_in)
        )
        parameters['b' + str(l)] = np.zeros((1, layer_sizes[l]))
    return parameters

# Forward propagation for a single layer
def forward_single_layer(A_prev, W, b, activation):
    Z = np.dot(A_prev, W) + b
    if activation == "relu":
        A = relu(Z)
    elif activation == "sigmoid":
        A = sigmoid(Z)
    elif activation == "softmax":
        A = softmax(Z)
    return A, Z

# Forward propagation for the entire network
def forward_propagation(X, parameters, hidden_activations):
    caches = []
    A = X
    L = len(hidden_activations)
    
    # Hidden layers
    for l in range(1, L + 1):
        A_prev = A
        W = parameters['W' + str(l)]
        b = parameters['b' + str(l)]
        A, Z = forward_single_layer(A_prev, W, b, hidden_activations[l - 1])
        caches.append((A_prev, W, b, Z, A))
    
    # Output layer
    A_prev = A
    W = parameters['W' + str(L + 1)]
    b = parameters['b' + str(L + 1)]
    A, Z = forward_single_layer(A_prev, W, b, "softmax")
    caches.append((A_prev, W, b, Z, A))
    
    return A, caches

def extract_features(X, parameters, hidden_activations):
    A = X
    L = len(hidden_activations)

    # forward through hidden layers only
    for l in range(1, L + 1):
        W = parameters['W' + str(l)]
        b = parameters['b' + str(l)]
        A, _ = forward_single_layer(A, W, b, hidden_activations[l - 1])

    return A

# Compute cross-entropy loss
def compute_loss(Y, A):
    m = Y.shape[0]
    loss = -np.sum(Y * np.log(A + 1e-8)) / m
    return loss

# Backpropagation
def backPropagation(pred_output, caches, target_output, hidden_activation):
    gradients = {}
    m = target_output.shape[0]
    length = len(hidden_activation) + 1

    # Output layer gradients (Softmax + Cross-Entropy)
    dZ = pred_output - target_output
    A_prev, W, b, Z, A = caches[-1]

    gradients["dw" + str(length)] = np.dot(A_prev.T, dZ) / m
    gradients["db" + str(length)] = np.sum(dZ, axis=0, keepdims=True) / m

    prev_layer = np.dot(dZ, W.T)

    # Hidden layers backprop
    for l in reversed(range(length - 1)):
        A_prev, W, b, Z, A = caches[l]

        if hidden_activation[l] == "relu":
            dZ = prev_layer * relu_derivative(Z)
        else:
            dZ = prev_layer * sigmoid_derivative(A)

        gradients["dw" + str(l + 1)] = np.dot(A_prev.T, dZ) / m
        gradients["db" + str(l + 1)] = np.sum(dZ, axis=0, keepdims=True) / m

        prev_layer = np.dot(dZ, W.T)

    return gradients

# Update parameters
def update_parameters(gradients, parameters, learning_rate):
    length = len(parameters) // 2
    for l in range(1, length + 1):
        parameters["W" + str(l)] -= learning_rate * gradients["dw" + str(l)]
        parameters["b" + str(l)] -= learning_rate * gradients["db" + str(l)]
    return parameters

def train_neurals(x_train, y_train, x_val, y_val, parameters, hidden_activations):
    num_epochs = 100
    learning_rate = 0.001
    batch_size = 64

    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []

    for epoch in range(num_epochs):
        num_batches = x_train.shape[0] // batch_size
        epoch_loss = 0

        for batch in range(num_batches):
            start = batch * batch_size
            end = start + batch_size

            X_batch = x_train[start:end]
            Y_batch = y_train[start:end]

            pred_output, caches = forward_propagation(X_batch, parameters, hidden_activations)
            batch_loss = compute_loss(Y_batch, pred_output)
            epoch_loss += batch_loss

            gradients = backPropagation(pred_output, caches, Y_batch, hidden_activations)
            parameters = update_parameters(gradients, parameters, learning_rate)

        # Average training loss for epoch
        train_losses.append(epoch_loss / num_batches)

        # Validation loss
        val_pred_output, _ = forward_propagation(x_val, parameters, hidden_activations)
        val_loss = compute_loss(y_val, val_pred_output)
        val_losses.append(val_loss)

        # Training accuracy (once per epoch)
        train_preds = predict(x_train, parameters, hidden_activations)
        train_acc = np.mean(train_preds == np.argmax(y_train, axis=1))
        train_accuracies.append(train_acc)

        # Validation accuracy (once per epoch)
        val_preds = predict(x_val, parameters, hidden_activations)
        val_acc = np.mean(val_preds == np.argmax(y_val, axis=1))
        val_accuracies.append(val_acc)

        print(
            f"Epoch {epoch+1}/{num_epochs} | "
            f"Train Loss: {train_losses[-1]:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

    return parameters, train_losses, val_losses, train_accuracies, val_accuracies

# Predict function
def predict(X, parameters, hidden_activations):
    pred_output, _ = forward_propagation(X, parameters, hidden_activations)
    return np.argmax(pred_output, axis=1)


def plot_results(train_losses, val_losses, train_accuracies, val_accuracies):
    epochs = range(1, len(val_losses) + 1)

    # Loss plot
    plt.figure()
    plt.plot(epochs, train_losses[:len(epochs)], label="Training Loss")
    plt.plot(epochs, val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.grid()
    plt.show()

    # Accuracy plot
    plt.figure()
    plt.plot(epochs, train_accuracies, label="Training Accuracy")
    plt.plot(epochs, val_accuracies, label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.legend()
    plt.grid()
    plt.show()


# Main function
def main():
    num_hidden_layers = int(input("Enter number of hidden layers: "))

    hidden_layer_sizes = []
    hidden_activations = []

    for i in range(num_hidden_layers):
        neurons = int(input(f"Enter number of neurons in hidden layer {i+1}: "))
        hidden_layer_sizes.append(neurons)

        act = int(input(f"Enter activation for hidden layer {i+1} (1=sigmoid, 2=relu): "))
        hidden_activations.append("sigmoid" if act == 1 else "relu")

    layer_sizes = [784] + hidden_layer_sizes + [10]
    parameters = initialize_parameters(layer_sizes)

    trained_parameters, train_losses, val_losses, train_accs, val_accs = train_neurals(
        X_train, Y_train, X_val, Y_val, parameters, hidden_activations
    )

    plot_results(train_losses, val_losses, train_accs, val_accs)

    # choose random test image
    test_index = np.random.randint(0, X_test.shape[0])

# get the image
    test_image = X_test[test_index].reshape(1, -1)

# predict
    prediction = predict(test_image, trained_parameters, hidden_activations)[0]
    true_label = y_test[test_index]
    

# visualize the image
    plt.imshow(x_test[test_index], cmap='gray')
    plt.title(f"True: {true_label} | Predicted: {prediction}")
    plt.axis("off")
    plt.show()


    # Evaluate accuracy on the entire test set
    test_predictions = predict(X_test, trained_parameters, hidden_activations)
    test_accuracy = np.mean(test_predictions == y_test) * 100
    print(f"Test Set Accuracy: {test_accuracy:.2f}%")


if __name__ == "__main__":
    main()