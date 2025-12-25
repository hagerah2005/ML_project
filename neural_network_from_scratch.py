import torch
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np
import cv2
import matplotlib.pyplot as plt 
from sklearn.metrics import confusion_matrix, classification_report

resnet18 = models.resnet18(pretrained=True)
resnet18.eval()
feature_extractor = torch.nn.Sequential(
    *list(resnet18.children())[:-1]
)

import numpy as np
import cv2

transform = transforms.Compose([transforms.ToTensor(),transforms.Resize((224, 224)),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])
])

#feature extraction using ResNet
def extract_features(X):
    features = []

    with torch.no_grad():
        for img in X:
            img_rgb = np.stack([img]*3, axis=-1)
            img = transform(img_rgb).unsqueeze(0)
            feat = feature_extractor(img)
            feat = feat.view(-1).numpy()
            features.append(feat)

    return np.array(features)


# Load MNIST npz
data = np.load("mnist.npz")
x_train = data['x_train']
y_train = data['y_train']
x_test = data['x_test']
y_test = data['y_test']
# validation set from training data (10%)
val_ratio = 0.2
val_size = int(x_train.shape[0] * val_ratio)

x_val = x_train[:500]
y_val = y_train[:500]

x_train = x_train[500:10000]
y_train = y_train[500:10000]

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
    return A * (1 - A)

def relu(Z):
    return np.maximum(0, Z)

def relu_derivative(Z):
    return (Z > 0).astype(float)

def tanh(Z):
    return np.tanh(Z)

def tanh_derivative(A):
    return 1 - A**2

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
    elif activation == "tanh":
        A = tanh(Z)
    else:
        raise ValueError(f"Unsupported activation function: {activation}")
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
        current_activation = hidden_activation[l]

        if current_activation == "relu":
            dZ = prev_layer * relu_derivative(Z)
        elif current_activation == "sigmoid":
            dZ = prev_layer * sigmoid_derivative(A)
        elif current_activation == "tanh":
            dZ = prev_layer * tanh_derivative(A)
        else:
            raise ValueError(f"Unsupported activation function for backprop: {current_activation}")


        gradients["dw" + str(l + 1)] = np.dot(A_prev.T, dZ) / m
        gradients["db" + str(l + 1)] = np.sum(dZ, axis=0, keepdims=True) / m

        prev_layer = np.dot(dZ, W.T)

    return gradients

# # Update parameters
# def update_parameters(gradients, parameters, learning_rate):
#     length = len(parameters) // 2
#     for l in range(1, length + 1):
#         parameters["W" + str(l)] -= learning_rate * gradients["dw" + str(l)]
#         parameters["b" + str(l)] -= learning_rate * gradients["db" + str(l)]
#     return parameters




#  Optimizers 
def init_optimizer_state(parameters, optimizer):
    state = {}
    if optimizer in ["Adagrad", "RMSProp", "Adam"]:
        for k in parameters:
            state[k] = np.zeros_like(parameters[k])
    if optimizer == "Adam":
        state["v"] = {k: np.zeros_like(parameters[k]) for k in parameters}
        state["t"] = 0
    return state

def update_parameters(grads, parameters, lr, optimizer, state):
    L = len(parameters)//2
    for l in range(1, L+1):
        W, b = "W"+str(l), "b"+str(l)
        dW, db = grads["dw"+str(l)], grads["db"+str(l)]

        if optimizer == "SGD":
            parameters[W] -= lr * dW
            parameters[b] -= lr * db

        elif optimizer == "Adagrad":
            state[W] += dW**2
            state[b] += db**2
            parameters[W] -= lr * dW / (np.sqrt(state[W]) + 1e-8)
            parameters[b] -= lr * db / (np.sqrt(state[b]) + 1e-8)

        elif optimizer == "RMSProp":
            beta = 0.9
            state[W] = beta*state[W] + (1-beta)*dW**2
            state[b] = beta*state[b] + (1-beta)*db**2
            parameters[W] -= lr * dW / (np.sqrt(state[W]) + 1e-8)
            parameters[b] -= lr * db / (np.sqrt(state[b]) + 1e-8)

        elif optimizer == "Adam":
            beta1, beta2 = 0.9, 0.999
            state["t"] += 1
            state["v"][W] = beta1*state["v"][W] + (1-beta1)*dW
            state[W] = beta2*state[W] + (1-beta2)*(dW**2)
            v_corr = state["v"][W] / (1 - beta1**state["t"])
            s_corr = state[W] / (1 - beta2**state["t"])
            parameters[W] -= lr * v_corr / (np.sqrt(s_corr) + 1e-8)

    return parameters

# Training function
def train_neurals(x_train, y_train, x_val, y_val, parameters, hidden_activations, lr, batch_size,  epochs,optimizer):
    # Use passed parameters instead of hardcoded values
    learning_rate = lr
    num_epochs = epochs

    train_losses = []
    val_losses = []
    state = init_optimizer_state(parameters, optimizer)

    for epoch in range(num_epochs):
        num_batches = x_train.shape[0] // batch_size

        for batch in range(num_batches):
            start = batch * batch_size
            end = start + batch_size

            X_batch = x_train[start:end]
            Y_batch = y_train[start:end]

            pred_output, caches = forward_propagation(X_batch, parameters, hidden_activations)
            pred_loss = compute_loss(Y_batch, pred_output)

            gradients = backPropagation(pred_output, caches, Y_batch, hidden_activations)
            parameters = update_parameters(gradients, parameters, lr, optimizer, state)

            train_losses.append(pred_loss)

        val_pred_output, _ = forward_propagation(x_val, parameters, hidden_activations)
        val_loss = compute_loss(y_val, val_pred_output)
        val_losses.append(val_loss)

        # print(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {pred_loss:.4f}, Val Loss: {val_loss:.4f}")

    # Calculate validation accuracy at the end of training
    val_predictions = predict(x_val, parameters, hidden_activations)
    val_accuracy = np.mean(val_predictions == np.argmax(y_val, axis=1))
    return val_accuracy # Return accuracy for grid/random search


def train_neurals(x_train, y_train, x_val, y_val,
                  parameters, hidden_activations,
                  lr, batch_size, epochs, optimizer):

    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []

    state = init_optimizer_state(parameters, optimizer)

    for epoch in range(epochs):
        epoch_losses = []

        num_batches = x_train.shape[0] // batch_size

        for batch in range(num_batches):
            start = batch * batch_size
            end = start + batch_size

            X_batch = x_train[start:end]
            Y_batch = y_train[start:end]

            pred_output, caches = forward_propagation(X_batch, parameters, hidden_activations)
            loss = compute_loss(Y_batch, pred_output)

            gradients = backPropagation(pred_output, caches, Y_batch, hidden_activations)
            parameters = update_parameters(gradients, parameters, lr, optimizer, state)

            epoch_losses.append(loss)

        train_losses.append(np.mean(epoch_losses))
        # Accuracy
        train_pred = predict(x_train, parameters, hidden_activations)
        val_pred   = predict(x_val, parameters, hidden_activations)

        train_acc = np.mean(train_pred == np.argmax(y_train, axis=1))
        val_acc   = np.mean(val_pred == np.argmax(y_val, axis=1))

        train_accuracies.append(train_acc)
        val_accuracies.append(val_acc)

        # validation loss
        val_output, _ = forward_propagation(x_val, parameters, hidden_activations)
        val_loss = compute_loss(y_val, val_output)
        val_losses.append(val_loss)

        print(
            f"Epoch [{epoch+1}/{epochs}] | "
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


  #  Grid Search 
def grid_search():
    layers = [1, 2, 3, 4, 5]
    neurons = [32, 64, 128, 256, 512]
    activations = ["relu", "sigmoid", "tanh"]
    lrs = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]
    batches = [16, 32, 64, 128]
    optimizers = ["SGD", "Adam", "RMSProp", "Adagrad"]
    epochs = [3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20]
   
  
    best_acc = 0
    best_cfg = None

    for l in layers:
        for n in neurons:
            for act in activations:
                for lr in lrs:
                    for bs in batches:
                      for opt in optimizers:
                         for ep in epochs:
                            acts = [act] * l
                            sizes = [X_train_feat.shape[1]] + [n]*l + [10]
                            params = initialize_parameters(sizes)

                            acc = train_neurals(
                                X_train_feat, Y_train,
                                X_val_feat, Y_val,
                                params, acts, lr, bs, ep,opt
                            )

                            if acc > best_acc:
                                best_acc = acc
                                best_cfg = (l, n, act, lr, bs, ep, opt)

    return best_acc, best_cfg

# Random Search 
def random_search(iters=20):

    layers = [1, 2, 3, 4, 5]
    neurons = [32, 64, 128, 256, 512]
    activations = ["relu", "sigmoid", "tanh"]
    lrs = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]
    batches = [16, 32, 64, 128]
    optimizers = ["SGD", "Adam", "RMSProp", "Adagrad"]
    epochs = [3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20]
    best_acc = 0
    best_cfg = None

    for i in range(iters):
        l = np.random.choice(layers)
        n = np.random.choice(neurons)
        act = str(np.random.choice(activations)) # Explicitly convert to Python string
        lr = np.random.choice( lrs)
        bs = np.random.choice(batches)
        opt = np.random.choice(optimizers)
        ep = np.random.choice(epochs)
       

        acts = [act] * l
        sizes = [X_train_feat.shape[1]] + [n]*l + [10]
        params = initialize_parameters(sizes)

        acc = train_neurals(
            X_train_feat, Y_train,
            X_val_feat, Y_val,
            params, acts, lr, bs, ep,opt
        )

        if acc > best_acc:
            best_acc = acc
            best_cfg = (l, n, act, lr, bs,ep,opt)

    return best_acc, best_cfg

# Extract features globally
print("Extracting train features...")
X_train_feat = extract_features(x_train)

print("Extracting val features...")
X_val_feat = extract_features(x_val)

print("Extracting test features...")
X_test_feat = extract_features(x_test)

# Main function (modified to not extract features again)
# def main():
#     num_hidden_layers = int(input("Enter number of hidden layers: "))

#     hidden_layer_sizes = []
#     hidden_activations = []

#     for i in range(num_hidden_layers):
#         neurons = int(input(f"Enter number of neurons in hidden layer {i+1}: "))
#         hidden_layer_sizes.append(neurons)

#         act = int(input(f"Enter activation for hidden layer {i+1} (1=sigmoid, 2=relu, 3=tanh): "))
#         hidden_activations.append("sigmoid" if act == 1 else ("relu" if act == 2 else "tanh"))


#     layer_sizes = [X_train_feat.shape[1]] + hidden_layer_sizes + [10]
#     parameters = initialize_parameters(layer_sizes)

#     # Default values for lr, batch_size, epochs for main's training call.
#     val_accuracy = train_neurals(
#         X_train_feat, Y_train, X_val_feat, Y_val, parameters, hidden_activations, lr=0.01, batch_size=32, epochs=10, optimizer="SGD"
#     )

#     prediction = predict(X_test_feat, trained_parameters, hidden_activations)[0]
#     print("Prediction:", prediction)
#     print("True labels:", y_test)

#     test_predictions = predict(X_test_feat, trained_parameters, hidden_activations)
#     test_accuracy = np.mean(test_predictions == y_test) * 100
#     print(f"Test Set Accuracy: {test_accuracy:.2f}%")
#     print(classification_report(y_test,prediction))
#     print("Confusion Matrix:")
#     print(confusion_matrix(y_test,prediction))

# Plotting function
def plot_results(train_losses, val_losses, train_accuracies, val_accuracies):
    epochs_range = range(1, len(train_losses) + 1)

    # Create a single figure with 2 subplots
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))  # 1 row, 2 columns

    # --- Loss plot ---
    axes[0].plot(epochs_range, train_losses, label="Training Loss")
    axes[0].plot(epochs_range, val_losses, label="Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training vs Validation Loss")
    axes[0].legend()
    axes[0].grid(True)

    # --- Accuracy plot ---
    axes[1].plot(epochs_range, train_accuracies, label="Training Accuracy")
    axes[1].plot(epochs_range, val_accuracies, label="Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Training vs Validation Accuracy")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig("results_PrebuiltNN.png")  # Save figure before showing
    plt.show()




def main():
    num_hidden_layers = int(input("Enter number of hidden layers: "))

    hidden_layer_sizes = []
    hidden_activations = []

    for i in range(num_hidden_layers):
        neurons = int(input(f"Enter number of neurons in hidden layer {i+1}: "))
        hidden_layer_sizes.append(neurons)

        act = int(input(f"Enter activation (1=sigmoid, 2=relu, 3=tanh): "))
        hidden_activations.append(
            "sigmoid" if act == 1 else ("relu" if act == 2 else "tanh")
        )

    layer_sizes = [X_train_feat.shape[1]] + hidden_layer_sizes + [10]
    parameters = initialize_parameters(layer_sizes)

    parameters, train_losses, val_losses, train_accuracies, val_accuracies = train_neurals(
        X_train_feat, Y_train,
        X_val_feat, Y_val,
        parameters, hidden_activations,
        lr=0.01, batch_size=32, epochs=10, optimizer="SGD"
    )
    
    val_accuracy = val_accuracies[-1]
    plot_results(train_losses, val_losses, train_accuracies, val_accuracies)


    print("Validation Accuracy:", val_accuracy)

    test_predictions = predict(X_test_feat, parameters, hidden_activations)

    print("Test Accuracy:",
          np.mean(test_predictions == y_test) * 100)
    print("---------------------------------------------------------------------------")

    print("Classification Report:")
    print(classification_report(y_test, test_predictions))
    print("---------------------------------------------------------------------------")

    #Confusion Matrix:
    confusion = confusion_matrix(y_test, test_predictions)

    plt.figure(figsize=(7, 7))
    plt.imshow(confusion, cmap="Blues")
    plt.colorbar(fraction=0.046, pad=0.04)

    plt.title("Confusion Matrix", fontsize=14)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("True Label", fontsize=12)

    plt.xticks(np.arange(10))
    plt.yticks(np.arange(10))

    # Add grid
    plt.grid(False)

    # Write numbers inside cells
    thresh = confusion.max() / 2
    for i in range(confusion.shape[0]):
        for j in range(confusion.shape[1]):
            plt.text(
                j, i, confusion[i, j],
                ha="center", va="center",
                color="white" if confusion[i, j] > thresh else "black",
                fontsize=10
            )

    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    # gs_acc, gs_cfg = grid_search()
    # rs_acc, rs_cfg = random_search()

    # # print("Best Grid Search:", gs_acc, gs_cfg)
    # print("Best Random Search:", rs_acc, rs_cfg)
  
    # For now, commenting it out after random search to avoid interactive input.
  
    main()
