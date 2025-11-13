from .nets import AE, VAE
import torch

# Setting the seed for Torch
SEED = 1
torch.manual_seed(SEED)


class Arguments:
    def __init__(self, logger, config):
        self.logger = logger
        # data config
        self.train_batch_size = config["train_batch_size"]
        self.mal_batch_size = config["mal_batch_size"]
        self.val_batch_size = config["val_batch_size"]
        self.test_batch_size = config["test_batch_size"]
        self.dimension = config["dimension"]
        self.dataset = config["dataset"]

        # experiment config
        self.num_workers = 200
        self.epochs = 10000
        self.es_offset = 200  # 100
        self.cuda = True
        self.shuffle = False

        # foolsgold arg
        self.fg_kappa = 1.0

        self.loss_function = torch.nn.MSELoss

        self.train_data_loader_pickle_path = (
            "data_loaders/{}/train_data_loader.pickle".format(self.dataset)
        )
        self.val_data_loader_pickle_path = (
            "data_loaders/{}/val_data_loader.pickle".format(self.dataset)
        )
        self.test_data_loader_pickle_path = (
            "data_loaders/{}/test_data_loader.pickle".format(self.dataset)
        )
        self.mal_data_loader_pickle_path = (
            "data_loaders/{}/mal_data_loader.pickle".format(self.dataset)
        )
        self.default_model_folder_path = "default_models/{}".format(
            self.dataset)

        # exp loop
        self.model_type = config["model_type"]
        self.noise_type = config["noise_type"]
        self.learning_rate = config["learning_rate"]

        self.std_noise = config["noise_std"]
        self.num_poisoned_workers = config["num_of_poisoned_workers"]
        self.attack_std_noise = config["attack_noise_std"]
        self.aggregation_type = config["aggregation_type"]
        self.coef_shrink_ae = config["coef_shrink_ae"]
        self.threshold_factor = config["threshold_factor"]

        if config["num_of_poisoned_workers"] == 0:
            self.replacement_ratio = 0
        else:
            self.replacement_ratio = config["poisoned_sample_ratio"]

    def get_net(self, model_type):
        if model_type == "VAE":
            return VAE
        else:
            return AE

    def set_train_log_df(self, train_log_df):
        self.train_log_df = train_log_df

    def get_train_log_df(self):
        return self.train_log_df

    def set_test_log_df(self, test_log_df):
        self.test_log_df = test_log_df

    def get_test_log_df(self):
        return self.test_log_df

    def log(self):
        """
        Log this arguments object to the logger.
        """
        self.logger.debug("Arguments: {}", str(self))

    def __str__(self):
        return (
            "\nExp Type: {}\n".format(self.model_type)
            + "Noise Type: {}\n".format(self.noise_type)
            + "Learning Rate: {}\n".format(self.learning_rate)
            + "Threshold Factor: {}\n".format(self.threshold_factor)
            + "Noise STD: {}\n".format(self.std_noise)
            + "Attack Noise STD: {}\n".format(self.attack_std_noise)
            + "Aggregation Type: {}\n".format(self.aggregation_type)
            + "Coefficient Shrink AE: {}\n".format(self.coef_shrink_ae)
            + "Number of Poisoned Clients: {}\n".format(self.num_poisoned_workers)
            + "Replacement Ratio: {}\n".format(self.replacement_ratio)
            + "\n"
            + "Train Batch Size: {}\n".format(self.train_batch_size)
            + "Val Batch Size: {}\n".format(self.val_batch_size)
            + "Test Batch Size: {}\n".format(self.test_batch_size)
            + "Mal Batch Size: {}\n".format(self.mal_batch_size)
            + "Dimension: {}\n".format(self.dimension)
            + "Epochs: {}\n".format(self.epochs)
            + "Offsets: {}\n".format(self.es_offset)
            + "Number of Workers: {}\n".format(self.num_workers)
            + "Dataset: {}\n".format(self.dataset)
            + "Loss Function: {}\n".format(self.loss_function)
        )
