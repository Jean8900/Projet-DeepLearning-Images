# k-nearest neighbors

import numpy as np

def distance_matrix(matrix_A, matrix_B):
    d_matrix = np.zeros((matrix_B.shape[0], matrix_A.shape[0]))

    A_transpose = matrix_A.transpose()

    dot_product_B_A = np.dot(matrix_B, A_transpose)

    norms_A_squared = np.sum(A_transpose ** 2, axis=0).reshape(1, matrix_A.shape[0])
    A_tile = np.tile(norms_A_squared, (matrix_B.shape[0], 1))

    norms_B_squared = np.sum(matrix_B ** 2, axis=1).reshape(-1, 1)
    B_tile = np.tile(norms_B_squared, (1, matrix_A.shape[0]))

    d_matrix = B_tile + A_tile - 2 * dot_product_B_A # Calcul de la matrice de distances
    return d_matrix

#Function knn:

def knn_predict(dists,labels_train,k):
    predictions_labels=[]
    for i in range(dists.shape[0]):
        closest_index = np.argsort(dists[i,:])[:k]
        labels = labels_train[closest_index]
        predictions_labels.append(labels)
    predictions_labels = np.array(predictions_labels)
    return predictions_labels


from collections import Counter

def evaluate_knn(labels_train,labels_test,k,A,B):
    dists=distance_matrix(A,B)
    predictions_labels = knn_predict(dists,labels_train,k)
    count = np.sum([Counter(predictions_labels[i, :]).most_common(1)[0][0] == labels_test[i] for i in range(predictions_labels.shape[0])])
    accuracy = count / predictions_labels.shape[0]
    return accuracy


if __name__ == '__main__':
    from read_cifar import *
    import numpy as np
    import matplotlib.pyplot as plt

    path = "data/cifar-10-batches-py"
    data, labels = read_cifar(path)
    data_train, labels_train, data_test, labels_test = split_dataset(data, labels, 0.9)
    variation = [evaluate_knn(labels_train, labels_test,k,data_train,data_test) for k in range(1,21)]

    plt.plot([k for k in range(1,21)], variation)
    plt.xlabel("k")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.show()
    plt.savefig("knn.png") 

    




