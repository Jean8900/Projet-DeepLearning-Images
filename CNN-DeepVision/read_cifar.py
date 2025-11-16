import numpy as np
import pickle

# Prepare the CIFAR dataset

def read_cifar_batch(file):

    with open(file, 'rb') as fo:

        dict = pickle.load(fo, encoding='bytes')

    data = np.array(dict[b'data'], dtype=np.float32) 
    labels = np.array(dict[b'labels'], dtype=np.int64)

    return data, labels





def read_cifar(path):

    data = []
    labels = []

    for i in range(1, 6):

        file = path + '/data_batch_' + str(i)
        data_batch, labels_batch = read_cifar_batch(file)
        data.append(data_batch)
        labels.append(labels_batch)

    file = path + '/test_batch'
    data_batch, labels_batch = read_cifar_batch(file)

    data.append(data_batch)
    labels.append(labels_batch)

    return np.concatenate(data), np.concatenate(labels)





def split_dataset(data, labels, split): 

    n = len(data)

    indices = np.random.permutation(n)
    data = data[indices]
    labels = labels[indices]
    split = int(n * split) 

    return data[:split], labels[:split], data[split:], labels[split:]







if __name__ == '__main__':

    file = 'data/cifar-10-batches-py/data_batch_1'

    print(len(read_cifar_batch(file)[0]))
    print(read_cifar('data/cifar-10-batches-py')[0].shape)

