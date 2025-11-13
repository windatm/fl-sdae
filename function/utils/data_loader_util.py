import numpy
import os
import pickle
import random
from ..datasets import Dataset


def generate_data_loaders_from_distributed_dataset(distributed_dataset, batch_size):
    """
    Generate data loaders from a distributed dataset.

    :param distributed_dataset: Distributed dataset
    :type distributed_dataset: list(tuple)
    :param batch_size: batch size for data loader
    :type batch_size: int
    """
    data_loaders = []
    for worker_data in distributed_dataset:
        data_loaders.append(
            Dataset.get_data_loader_from_data(
                batch_size,
                worker_data[0],
                worker_data[1],
                shuffle=False,
            )
        )

    return data_loaders


def load_train_data_loader(logger, args):
    """
    Loads the training data DataLoader object from a file if available.

    :param logger: loguru.Logger
    :param args: Arguments
    """
    if os.path.exists(args.train_data_loader_pickle_path):
        return load_data_loader_from_file(logger, args.train_data_loader_pickle_path)
    else:
        logger.error("Couldn't find train data loader stored in file")

        raise FileNotFoundError(
            "Couldn't find train data loader stored in file")


def generate_train_loader(args, dataset):
    train_dataset = dataset.get_train_dataset()
    X, Y = shuffle_data(train_dataset)

    return dataset.get_data_loader_from_data(args.train_batch_size, X, Y)


def load_val_data_loader(logger, args):
    """
    Loads the validation data DataLoader object from a file if available.

    :param logger: loguru.Logger
    :param args: Arguments
    """
    if os.path.exists(args.val_data_loader_pickle_path):
        return load_data_loader_from_file(logger, args.val_data_loader_pickle_path)
    else:
        logger.error("Couldn't find val data loader stored in file")

        raise FileNotFoundError("Couldn't find val data loader stored in file")


def generate_val_loader(args, dataset):
    val_dataset = dataset.get_val_dataset()
    X, Y = shuffle_data(val_dataset)

    return dataset.get_data_loader_from_data(args.val_batch_size, X, Y)


def load_test_data_loader(logger, args):
    """
    Loads the test data DataLoader object from a file if available.

    :param logger: loguru.Logger
    :param args: Arguments
    """
    if os.path.exists(args.test_data_loader_pickle_path):
        return load_data_loader_from_file(logger, args.test_data_loader_pickle_path)
    else:
        logger.error("Couldn't find test data loader stored in file")

        raise FileNotFoundError(
            "Couldn't find test data loader stored in file")


def generate_test_loader(args, dataset):
    test_dataset = dataset.get_test_dataset()
    X, Y = shuffle_data(test_dataset)

    return dataset.get_data_loader_from_data(args.test_batch_size, X, Y)


def load_mal_data_loader(logger, args):
    """
    Loads the mal data DataLoader object from a file if available.

    :param logger: loguru.Logger
    :param args: Arguments
    """
    if os.path.exists(args.mal_data_loader_pickle_path):
        return load_data_loader_from_file(logger, args.mal_data_loader_pickle_path)
    else:
        logger.error("Couldn't find mal data loader stored in file")

        raise FileNotFoundError("Couldn't find mal data loader stored in file")


def generate_mal_loader(args, dataset):
    mal_dataset = dataset.get_mal_dataset()
    X, Y = shuffle_data(mal_dataset)

    return dataset.get_data_loader_from_data(args.mal_batch_size, X, Y)


def load_data_loader_from_file(logger, filename):
    """
    Loads DataLoader object from a file if available.

    :param logger: loguru.Logger
    :param filename: string
    """
    logger.info("Loading data loader from file: {}".format(filename))

    with open(filename, "rb") as f:
        return load_saved_data_loader(f)


def shuffle_data(dataset):
    data = list(zip(dataset[0], dataset[1]))
    random.shuffle(data)
    X, Y = zip(*data)
    X = numpy.asarray(X)
    Y = numpy.asarray(Y)

    return X, Y


def load_saved_data_loader(file_obj):
    return pickle.load(file_obj)


def save_data_loader_to_file(data_loader, file_obj):
    pickle.dump(data_loader, file_obj)
