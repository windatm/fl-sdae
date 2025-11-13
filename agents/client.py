import torch
import torch.optim as optim
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    confusion_matrix,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
import os
import numpy as np
import copy
from matplotlib import pyplot as plt


class Client:
    def __init__(
        self, args, client_idx, train_data_loader, val_data_loader, test_data_loader
    ):
        """
        :param args: experiment arguments
        :param client_idx: Client index
        :param train_data_loader: Training data loader
        :param val_data_loader: Val data loader
        :param test_data_loader: Test data loader
        """
        self.args = args
        self.client_idx = client_idx
        self.model_type = self.args.model_type
        self.is_training = True

        self.best_loss = 1e9
        self.best_epoch = -1
        self.threshold = 1e9
        self.best_weight_model = None

        # use for log, not for train/test
        self.recent_re = 0.0
        self.recent_latent_z = 0.0
        self.recent_train_loss = 0.0
        self.recent_val_loss = 0.0
        self.recent_train_time = 0.0
        self.recent_train_validate_time = 0.0
        self.recent_model_payload_bytes = 0
        self.recent_detected_mal = False
        self.recent_detection_correct = False

        self.device = self.initialize_device()
        self.set_net(self.load_default_model())

        self.loss_function = self.args.loss_function()
        self.optimizer = optim.Adam(self.net.parameters(), lr=self.args.learning_rate)

        self.train_data_loader = train_data_loader
        self.val_data_loader = val_data_loader
        self.test_data_loader = test_data_loader

    def initialize_device(self):
        """
        Creates appropriate torch device for client operation.
        """
        if torch.cuda.is_available() and self.args.cuda:
            try:
                # Find GPU with available memory
                best_gpu = self._find_available_gpu()
                if best_gpu is not None:
                    print(f"Device: GPU {best_gpu}")
                    return torch.device(f"cuda:{best_gpu}")
                else:
                    print("Device: CPU (No GPU with enough memory)")
                    return torch.device("cpu")
            except:
                print("Device: CPU (CUDA error)")
                return torch.device("cpu")
        else:
            print("Device: CPU")
            return torch.device("cpu")

    def _find_available_gpu(self):
        """
        Find GPU with available memory (less than 70GB used)
        """
        if not torch.cuda.is_available():
            return None
            
        for i in range(torch.cuda.device_count()):
            try:
                # Check memory usage
                memory_allocated = torch.cuda.memory_allocated(i) / (1024**3)  # GB
                memory_total = torch.cuda.get_device_properties(i).total_memory / (1024**3)  # GB
                memory_usage_percent = (memory_allocated / memory_total) * 100
                
                # Use GPU if less than 70% memory used
                if memory_usage_percent < 70:
                    print(f"GPU {i}: {memory_allocated:.1f}GB/{memory_total:.1f}GB ({memory_usage_percent:.1f}%) - Available")
                    return i
                else:
                    print(f"GPU {i}: {memory_allocated:.1f}GB/{memory_total:.1f}GB ({memory_usage_percent:.1f}%) - Full")
            except:
                continue
        return None

    def set_net(self, net):
        """
        Set the client's NN.
        """
        self.net = net
        self.net.to(self.device)
        
        # Clear cache after moving to device
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()

    def set_best_ckpt(self, best_loss, best_epoch, threshold, best_weight_model):
        """
        Set the best training point.
        """
        self.best_loss = best_loss
        self.best_epoch = best_epoch
        self.threshold = threshold
        self.best_weight_model = best_weight_model

    def set_training_status(self, training_status):
        """
        Set the training status.
        """
        self.is_training = training_status

    def set_recent_metric(
        self,
        recent_re,
        recent_latent_z,
        recent_train_loss,
        recent_val_loss,
        detected_mal=None,
        detection_correct=None,
    ):
        """
        Set the recent metrics for logging.
        """
        self.recent_re = recent_re
        self.recent_latent_z = recent_latent_z
        self.recent_train_loss = recent_train_loss
        self.recent_val_loss = recent_val_loss
        if detected_mal is not None:
            self.recent_detected_mal = bool(detected_mal)
        if detection_correct is not None:
            self.recent_detection_correct = bool(detection_correct)

    def load_default_model(self):
        """
        Load a model from default model file.

        This is used to ensure consistent default model behavior.
        """
        model_class = self.args.get_net(self.model_type)
        default_model_path = os.path.join(
            self.args.default_model_folder_path, model_class.__name__ + ".model"
        )

        return self.load_model_from_file(default_model_path)

    def load_model_from_file(self, model_file_path):
        """
        Load a model from a file.
        """
        model_class = self.args.get_net(self.model_type)
        model = model_class(self.args.dimension)

        if os.path.exists(model_file_path):
            try:
                model.load_state_dict(torch.load(model_file_path))
            except:
                self.args.logger.warning(
                    "Couldn't load model. Attempting to map CUDA tensors to CPU to solve error."
                )

                model.load_state_dict(
                    torch.load(model_file_path, map_location=torch.device("cpu"))
                )
        else:
            self.args.logger.warning("Could not find model: {}".format(model_file_path))

        return model

    def get_nn_parameters(self):
        """
        Return the NN's parameters.
        """
        return self.net.state_dict()

    def update_nn_parameters(self, new_params):
        """
        Update the NN's parameters.

        :param new_params: New weights for the neural network
        """
        self.net.load_state_dict(copy.deepcopy(new_params), strict=True)

    def calculate_loss(self, input):
        """
        Calculate the loss value.

        :param input: Training data sample
        """
        if self.model_type == "AE":
            _, decode = self.net(input)
            return self.loss_function(decode, input)

        if self.model_type == "DAE":
            corrupted_input = input + (
                (self.args.std_noise**0.5) * torch.randn(input.shape)
            ).to(self.device)
            _, decode = self.net(corrupted_input)
            return self.loss_function(decode, input)

        if self.model_type == "VAE":
            _, decode = self.net(input)
            loss1 = self.loss_function(decode, input)
            loss2 = self.net.enc.kl
            return loss1 + loss2

        if self.model_type == "SAE":
            encode, decode = self.net(input)
            loss1 = self.loss_function(decode, input)

            zero_m = torch.zeros(encode.shape).to(self.device)
            loss2 = self.loss_function(encode, zero_m)
            return loss1, loss2

        if self.model_type == "SDAE":
            corrupted_input = input + (
                (self.args.std_noise**0.5) * torch.randn(input.shape)
            ).to(self.device)
            encode, decode = self.net(corrupted_input)
            loss1 = self.loss_function(decode, input)

            zero_m = torch.zeros(encode.shape).to(self.device)
            loss2 = self.loss_function(encode, zero_m)
            return loss1, loss2

    def train(self, epoch):
        self.net.train()

        for input, _ in self.train_data_loader:
            input = input.to(self.device)
            self.optimizer.zero_grad()
            if self.model_type == "SAE" or self.model_type == "SDAE":
                re, latent_z = self.calculate_loss(input)
                loss = re + self.args.coef_shrink_ae * latent_z
                # self.args.logger.debug(
                #    "Traing latent z" + str(latent_z))
            else:
                re = self.calculate_loss(input)
                loss = re

            loss.backward()
            # if epoch % 5 == 0:
            #     reference = []
            #     max_size = 115
            #     for p in self.net.parameters():
            #         grad = p.grad.clone().detach().cpu().numpy()
            #         if grad.ndim == 1:
            #             padded_grad = np.pad(grad, (0, max_size - grad.shape[0]), 'constant')
            #         elif p.ndim == 2:
            #             padded_grad = np.pad(grad, ((0, max_size - grad.shape[0]), (0, 0)), 'constant')
            #         reference.append(padded_grad)
            #     matrices_2d = [matrix[:, np.newaxis] if matrix.ndim == 1 else matrix for matrix in reference]
            #     stacked_matrix = np.hstack(matrices_2d)
            #     print("SHAPE ===", stacked_matrix.shape)
            #     print(stacked_matrix)

            #     plt.imshow(np.array(stacked_matrix), interpolation='none')
            #     plt.savefig(f"client_{self.client_idx}_ep_{epoch}.png")

            self.optimizer.step()

        if self.model_type == "SAE" or self.model_type == "SDAE":
            return re, latent_z
        else:
            return re

    def validate(self):
        self.net.eval()
        with torch.no_grad():
            list_re = []
            list_latent_z = []
            list_loss = []
            for input, _ in self.val_data_loader:
                input = input.to(self.device)
                # print(input.shape)
                if self.model_type == "SAE" or self.model_type == "SDAE":
                    re, latent_z = self.calculate_loss(input)
                    loss = re + self.args.coef_shrink_ae * latent_z

                    list_latent_z.append(latent_z.cpu().numpy().tolist())
                    list_loss.append(loss.cpu().numpy().tolist())
                else:
                    re = self.calculate_loss(input)
                    loss = re

                    list_re.append(re.cpu().numpy().tolist())
                    list_loss.append(loss.cpu().numpy().tolist())

            if self.model_type == "SAE" or self.model_type == "SDAE":
                # self.args.logger.debug(
                #    "Validate latent z" + str(list_latent_z))
                avg_loss = np.mean(list_loss)
                threshold = np.mean(list_latent_z)
            else:
                avg_loss = np.mean(list_loss)
                threshold = np.mean(list_re)

            return avg_loss, threshold

    def test(self, is_check=False):
        self.net.eval()
        with torch.no_grad():
            list_cmp_factor = []
            labels = []
            for input, label in self.test_data_loader:
                input, label = input.to(self.device), label.to(self.device)
                if self.model_type == "SAE" or self.model_type == "SDAE":
                    _, latent_z = self.calculate_loss(input)
                    # latent_z for SAE and SDAE (latent**2).sum(1).sqrt()
                    cmp_factor = latent_z
                else:
                    re = self.calculate_loss(input)
                    # re for AE DAE and VAE ((decode - input) ** 2).mean(1)
                    cmp_factor = re

                list_cmp_factor.append(cmp_factor.cpu().numpy().tolist())
                labels += label.cpu().tolist()

            predictions = [
                int(cmp_factor > self.threshold) for cmp_factor in list_cmp_factor
            ]

            # self.args.logger.debug(
            #    "List cmp factor {}:\n".format(len(list_cmp_factor)) + str(list_cmp_factor))
            # self.args.logger.debug(
            #    "List labels {}:\n".format(len(labels)) + str(labels))

        acc = accuracy_score(labels, predictions)
        precision = precision_score(labels, predictions)
        recall = recall_score(labels, predictions)
        f1 = f1_score(labels, predictions)
        roc = roc_auc_score(labels, predictions)

        if not is_check:
            confusion_mat = confusion_matrix(labels, predictions)
            self.args.logger.debug(
                "Classification Report:\n" + classification_report(labels, predictions)
            )
            self.args.logger.debug("Confusion Matrix:\n" + str(confusion_mat))
            self.args.logger.debug("ROC AUC Score: {}".format(roc))

        return acc, precision, recall, f1, roc

    def visualize(self, epoch):
        self.net.eval()

        with torch.no_grad():
            benign_X = []
            benign_y = []
            mal_X = []
            mal_y = []

            for inputs, labels in self.test_data_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)

                encode, _ = self.net(inputs)

                list_label = labels.tolist()
                list_encode = encode.tolist()

                for i in range(len(list_label)):
                    if list_label[i] == 1:
                        mal_X.append(list_encode[i][0])
                        mal_y.append(list_encode[i][1])
                    else:
                        benign_X.append(list_encode[i][0])
                        benign_y.append(list_encode[i][1])

            plt.figure()
            plt.scatter(mal_X, mal_y, c="red", marker="x")
            plt.scatter(benign_X, benign_y, c="blue", marker="o")
            plt.savefig(
                "./visual/{}/epoch_{}_{}.pdf".format(
                    self.model_type, epoch, self.model_type
                )
            )
            plt.close()
