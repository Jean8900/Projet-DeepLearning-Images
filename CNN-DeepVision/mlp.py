import numpy as np
import matplotlib.pyplot as plt
import os
from read_cifar import read_cifar, split_dataset  


def sig(x):
    return 1 / (1 + np.exp(-x))

def softmax(x):
    e_x = np.exp(x - np.max(x, axis=1, keepdims=True))  
    return e_x / e_x.sum(axis=1, keepdims=True)

def compute_accuracy(pred, labels):
    pred_labels = np.argmax(pred, axis=1)
    accuracy = np.mean(pred_labels == labels)
    return accuracy

#11 Fonction "one_hot"

def one_hot(labels):

    labels = np.array(labels)
    num_classes = np.max(labels) + 1
    one_hot_matrix = np.zeros((labels.shape[0], num_classes))
    one_hot_matrix[np.arange(labels.shape[0]), labels] = 1
    return one_hot_matrix


#12 Fonction "learn_once_cross_entropy"

def learn_once_cross_entropy(w1, b1, w2, b2, data, labels_train, learning_rate):

    Z1 = np.dot(data, w1) + b1
    A1 = sig(Z1)
    Z2 = np.dot(A1, w2) + b2
    A2 = softmax(Z2)

    Y = one_hot(labels_train) # Convertir les labels en one-hot

    loss = -np.mean(np.sum(Y * np.log(A2 + 1e-9), axis=1)) # Calcul de perte

    # Backward pass
    delta2 = A2 - Y
    dL_dw2 = np.dot(A1.T, delta2) / data.shape[0]
    dL_db2 = np.sum(delta2, axis=0, keepdims=True) / data.shape[0]
    dA1 = np.dot(delta2, w2.T)
    dZ1 = dA1 * A1 * (1 - A1)
    dL_dw1 = np.dot(data.T, dZ1) / data.shape[0]
    dL_db1 = np.sum(dZ1, axis=0, keepdims=True) / data.shape[0]

    # Descente de gradient
    w1 -= learning_rate * dL_dw1
    b1 -= learning_rate * dL_db1
    w2 -= learning_rate * dL_dw2
    b2 -= learning_rate * dL_db2

    return w1, b1, w2, b2, loss


#13 Fonction "train_mlp"

def train_mlp(w1, b1, w2, b2, data, labels, learning_rate, num_epoch):

    train_accuracies = []
    for epoch in range(num_epoch):
        w1, b1, w2, b2, loss = learn_once_cross_entropy(w1, b1, w2, b2, data, labels, learning_rate)
        Z1 = np.dot(data, w1) + b1
        A1 = sig(Z1)
        Z2 = np.dot(A1, w2) + b2
        A2 = softmax(Z2)
        accuracy = compute_accuracy(A2, labels)
        train_accuracies.append(accuracy)
        print(f"Epoch {epoch+1}/{num_epoch}, Loss: {loss:.4f}, Training Accuracy: {accuracy:.4f}")
    return w1, b1, w2, b2, train_accuracies


#14 Fonction "test_mlp"

def test_mlp(w1, b1, w2, b2, data_test, labels_test):

    Z1 = np.dot(data_test, w1) + b1
    A1 = sig(Z1)
    Z2 = np.dot(A1, w2) + b2
    A2 = softmax(Z2)
    test_accuracy = compute_accuracy(A2, labels_test)
    return test_accuracy


#15 Fonction "run_mlp-training"

def run_mlp_training(data_train, labels_train, data_test, labels_test, d_h, learning_rate, num_epoch):

    d_in = data_train.shape[1]
    d_out = len(np.unique(labels_train)) 

    # Initialisation des poids et biais
    w1 = 2 * np.random.rand(d_in, d_h) - 1
    b1 = np.zeros((1, d_h))
    w2 = 2 * np.random.rand(d_h, d_out) - 1
    b2 = np.zeros((1, d_out))

    # Entraînement
    w1, b1, w2, b2, train_accuracies = train_mlp(w1, b1, w2, b2, data_train, labels_train, learning_rate, num_epoch)
    test_accuracy = test_mlp(w1, b1, w2, b2, data_test, labels_test)

    return train_accuracies, test_accuracy

#16 Plot  the evolution of learning accuracy across learning epochs

if __name__ == '__main__':
    
    data, labels = read_cifar("data/cifar-10-batches-py")# Lire les données CIFAR-10
    data = data / 255.0 # Normalisation des données
    data_train, labels_train, data_test, labels_test = split_dataset(data, labels, split=0.9) # Division des données en jeu d'entraînement et de test

    # Paramètres du modèle
    d_h = 64
    learning_rate = 0.1
    num_epoch = 100

    # Entraînement et test du modèle
    train_accuracies, test_accuracy = run_mlp_training(
        data_train, labels_train, data_test, labels_test, d_h, learning_rate, num_epoch
    )

    # Résultats finaux
    print(f"Final Test Accuracy: {test_accuracy:.4f}")

    # Affichage des courbes d'apprentissage
    os.makedirs("results", exist_ok=True)
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, num_epoch + 1), train_accuracies, label="Training Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.title("Training Accuracy Across Epochs")
    plt.legend()
    plt.grid(True)
    plt.savefig("results/mlp.png")
    plt.show()

