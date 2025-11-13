from loguru import logger
import torch
import torch.nn as nn
import copy
import pandas as pd
import time
from agents.client import Client
from function.arguments import Arguments
import numpy as np
from function.utils import (
    generate_data_loaders_from_distributed_dataset,
    distribute_batches_equally,
    average_nn_parameters,
    attention_average_nn_parameters,
    convert_distributed_data_into_numpy,
    poison_data,
    identify_random_elements,
    load_train_data_loader,
    load_val_data_loader,
    load_test_data_loader,
    load_mal_data_loader,
    generate_experiment_ids,
    kmeans_cluster_parameters_and_get_min_center,
    krum,
    multikrum,
    trimmedmean,
    foolsgold,
)
from function.utils.fl_trust_util import fltrust_aggregate
import math

def client_data_process(
    args, data_loader, poisoned_workers, mal_data_loader, batch_size, poison=True
):
    """
    Process the data loader of clients
    """
    distributed_dataset = distribute_batches_equally(data_loader, args.num_workers)

    distributed_dataset = convert_distributed_data_into_numpy(distributed_dataset)

    if poison:
        distributed_dataset = poison_data(
            logger,
            distributed_dataset,
            args.num_workers,
            poisoned_workers,
            args.noise_type,
            mal_data_loader,
            args.replacement_ratio,
            args.attack_std_noise,
        )

    data_loaders = generate_data_loaders_from_distributed_dataset(
        distributed_dataset, batch_size
    )

    return data_loaders


def create_clients(args, train_data_loaders, val_data_loaders, test_data_loaders):
    """
    Create a set of clients.
    """
    clients = []
    for idx in range(args.num_workers):
        clients.append(
            Client(
                args,
                idx,
                train_data_loaders[idx],
                val_data_loaders[idx],
                test_data_loaders[idx],
            )
        )
    return clients


def run_machine_learning(clients, poisoned_workers, args):
    """
    Complete machine learning over a series of clients.
    """
    args.global_params = copy.deepcopy(clients[0].get_nn_parameters())
    for epoch in range(1, args.epochs + 1):
        no_client_training = train_on_clients(epoch, poisoned_workers, args, clients)
        if no_client_training:  # check whether no client need to train more
            break
    test_on_clients(epoch, poisoned_workers, args, clients)


def train_on_clients(epoch, poisoned_workers, args, clients):
    """
    Train a subset of clients per round.
    """

    # random_workers = random.sample(list(range(args.num_workers)), args.num_workers)
    random_workers = list(range(args.num_workers))
    args.logger.info("Training {} model epoch #{}", args.model_type, str(epoch))

    list_loss = []
    list_client_training = []
    detection_predictions = {}

    # start training the clients that are not converged
    for client_idx in random_workers:
        client = clients[client_idx]
        if client.is_training:
            list_client_training.append(client_idx)

            start_overall = time.perf_counter()
            if args.model_type == "SAE" or args.model_type == "SDAE":
                start_train = time.perf_counter()
                train_re, train_latent_z = client.train(epoch)
                train_time = time.perf_counter() - start_train
                train_re, train_latent_z = train_re.item(), train_latent_z.item()
                train_loss = train_re + args.coef_shrink_ae * train_latent_z
            else:
                start_train = time.perf_counter()
                train_re = client.train(epoch)
                train_time = time.perf_counter() - start_train
                train_re = train_re.item()
                train_latent_z = None
                train_loss = train_re

            list_loss.append(train_loss)
            # only training client need to validate and check terminal
            model_payload_bytes = 0
            try:
                state_dict = client.get_nn_parameters()
                model_payload_bytes = sum(
                    tensor.numel() * tensor.element_size()
                    for tensor in state_dict.values()
                    if torch.is_tensor(tensor)
                )
            except Exception as ex:
                args.logger.warning(
                    "Failed to compute payload bytes for client {}: {}",
                    str(client_idx),
                    str(ex),
                )

            val_loss, threshold = client.validate()
            train_validate_time = time.perf_counter() - start_overall

            client.recent_train_time = float(train_time)
            client.recent_train_validate_time = float(train_validate_time)
            client.recent_model_payload_bytes = int(model_payload_bytes)
            # args.logger.info("Validating client {} in epoch #{}:\n new_val_loss {}, threshold {}", str(client_idx), str(epoch), str(val_loss), str(threshold))

            client.set_recent_metric(train_re, train_latent_z, train_loss, val_loss)

            # args.logger.info(
            #     "Client {} check terminal condition in epoch #{}: val_loss {}, best_loss {}, best_epoch {}, sum {}, early stop {}",
            #     str(client_idx),
            #     str(epoch),
            #     str(val_loss),
            #     str(client.best_loss),
            #     str(client.best_epoch),
            #     str(client.best_epoch + args.es_offset),
            #     str(client.best_epoch + args.es_offset <= epoch),
            # )

            if val_loss < client.best_loss:
                best_weight_model = client.get_nn_parameters()
                client.set_best_ckpt(val_loss, epoch, threshold, best_weight_model)
                args.logger.info(
                    "Client {} get the best loss in epoch #{}: {}",
                    str(client_idx),
                    str(epoch),
                    str(client.best_loss),
                )

            if (
                val_loss >= client.best_loss
                and client.best_epoch + args.es_offset <= epoch
            ):
                client.set_training_status(False)
                args.logger.info(
                    "Client {} terminated in epoch #{}: {}",
                    str(client_idx),
                    str(epoch),
                    str(not client.is_training),
                )
        else:
            client.recent_detected_mal = getattr(client, "recent_detected_mal", False)
            client.recent_detection_correct = getattr(
                client, "recent_detection_correct", False
            )
    # end training and updating clients

    args.logger.info(
        "{} clients training in epoch #{}", str(len(list_client_training)), str(epoch)
    )

    # if clients still training, only aggregate these clients
    if len(list_client_training) > 0:
        parameters = [
            clients[client_idx].get_nn_parameters()
            for client_idx in list_client_training
        ]
        c = sum(1 for i in list_client_training if i in poisoned_workers)
        parameters_map = {
            client_idx: param
            for client_idx, param in zip(list_client_training, parameters)
        }

        if args.aggregation_type == "average":
            new_nn_params = average_nn_parameters(parameters)
        elif args.aggregation_type == "attention":
            np_list_loss = np.asarray(list_loss, dtype=np.float32)
            loss_sum = np.sum(np_list_loss)
            list_weight_loss = np.log(loss_sum / np_list_loss)
            weight_loss_sum = np.sum(list_weight_loss)
            list_aggregation_coef = list_weight_loss / weight_loss_sum

            if len(list_client_training) == 1:
                list_aggregation_coef = [1]

            coef_mean = float(np.mean(list_aggregation_coef))
            for client_idx, coef in zip(list_client_training, list_aggregation_coef):
                predicted_mal = coef < (coef_mean + args.threshold_factor)
                detection_predictions[client_idx] = predicted_mal
                if predicted_mal:
                    clients[client_idx].set_training_status(False)

            selected_indices = [
                client_idx
                for client_idx in list_client_training
                if not detection_predictions.get(client_idx, False)
            ]
            if len(selected_indices) == 0:
                selected_indices = list_client_training.copy()

            selected_params = [parameters_map[idx] for idx in selected_indices]
            selected_coefs = [
                list_aggregation_coef[list_client_training.index(idx)]
                for idx in selected_indices
            ]

            new_nn_params = attention_average_nn_parameters(
                selected_params, selected_coefs
            )

        elif args.aggregation_type=="split": # cut of 20% highest loss
            k=0.2
            num_keep = math.ceil(len(list_loss) * (1 - k))
            sorted_list_losses, sorted_list_params = zip(*sorted(zip(list_loss, parameters), key=lambda x: x[0]))
            #selected_losses = sorted_list_losses[:num_keep]
            selected_list_params = sorted_list_params[:num_keep]
            new_nn_params = average_nn_parameters(selected_list_params)

        elif args.aggregation_type == "laa":
            np_list_loss = np.asarray(list_loss, dtype=np.float32)
            loss_mean = float(np_list_loss.mean()) if len(np_list_loss) > 0 else 0.0
            loss_threshold = loss_mean + args.threshold_factor

            selected_indices = []
            for client_idx, client_loss in zip(list_client_training, list_loss):
                predicted_mal = client_loss > loss_threshold
                detection_predictions[client_idx] = predicted_mal
                if not predicted_mal:
                    selected_indices.append(client_idx)
                else:
                    clients[client_idx].set_training_status(False)

            if len(selected_indices) == 0:
                selected_indices = list_client_training.copy()

            selected_list_params = [
                parameters_map[idx] for idx in selected_indices
            ]
            new_nn_params = average_nn_parameters(selected_list_params)

        elif args.aggregation_type == "krum":
            # trả về (state_dict, chosen_idx) -> lấy state_dict
            new_nn_params, _ = krum(parameters, c, args)

        elif args.aggregation_type == "multikrum":
            new_nn_params = multikrum(parameters, c, args)

        elif args.aggregation_type == "trimmedmean":
            new_nn_params = trimmedmean(parameters, c, args)

        elif args.aggregation_type == "foolsgold":
            new_nn_params = foolsgold(parameters, args, base_params=args.global_params)  
             
        elif args.aggregation_type == "fltrust":
            # 1) Lấy trọng số trung bình hiện tại làm mốc w
            parameters = [
                clients[client_idx].get_nn_parameters()
                for client_idx in list_client_training
            ]
            w_avg = average_nn_parameters(parameters)

            # ---- Helper: suy luận input_dim từ state_dict ----
            def _infer_input_dim_from_state_dict(state_dict):
                dims = []
                for k, v in state_dict.items():
                    if torch.is_tensor(v) and v.ndim == 2:
                        dims.append(v.shape[1])
                if not dims:
                    raise RuntimeError("[FL-Trust] Không suy luận được input_dim từ state_dict.")
                return max(dims)

            inferred_input_dim = _infer_input_dim_from_state_dict(w_avg)

            # 2) Dựng "server model" theo đúng kiến trúc và input_dim suy luận
            try:
                NetClass = args.get_net(args.model_type)  
                server_model = NetClass(inferred_input_dim)
            except Exception:
                from function.nets import AE, VAE
                mt = str(args.model_type).upper()
                NetClass = VAE if mt == "VAE" else AE     
                server_model = NetClass(inferred_input_dim)
            server_model.load_state_dict(w_avg, strict=True)

            # 3) Root loader: dùng validation loader sẵn có 
            root_loader = load_val_data_loader(logger, args)

            # 4) Loss & Device: ưu tiên loss gốc của repo
            try:
                loss_fn = args.loss_function()
            except Exception:
                loss_fn = nn.MSELoss()
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            # 5) Gọi FL-Trust để tính state_dict toàn cục mới
            new_nn_params = fltrust_aggregate(
                global_model=server_model,
                client_states=parameters,
                root_loader=root_loader,
                loss_fn=loss_fn,
                lr=args.learning_rate,
                device=device,
            )
        else: # "kmean" phân cụm loss kmean thành 2 cum
            clustered_params = kmeans_cluster_parameters_and_get_min_center(parameters, list_loss, 2)
            new_nn_params = average_nn_parameters(clustered_params)

        args.global_params = copy.deepcopy(new_nn_params)
        for client_idx in list_client_training:
            clients[client_idx].update_nn_parameters(new_nn_params)

            # check the time conduct the testing
            # acc, precision, recall, f1, auc = client.test(is_check=True)
            # args.logger.info(
            #     "Check time --- Testing client {} in epoch #{}:\n acc {}, precision {}, recall {}, f1 {}, auc {}",
            #     str(client_idx),
            #     str(epoch),
            #     str(acc),
            #     str(precision),
            #     str(recall),
            #     str(f1),
            #     str(auc),
            # )

    for client_idx in list_client_training:
        client = clients[client_idx]
        predicted_mal = detection_predictions.get(client_idx, False)
        is_mal = client_idx in poisoned_workers
        client.set_recent_metric(
            client.recent_re,
            client.recent_latent_z,
            client.recent_train_loss,
            client.recent_val_loss,
            detected_mal=predicted_mal,
            detection_correct=(predicted_mal == is_mal),
        )

    for client_idx in random_workers:
        log_train_progress(
            args, epoch, client_idx, clients[client_idx], client_idx in poisoned_workers
        )

    return len(list_client_training) == 0


def log_train_progress(args, epoch, client_idx, client, is_mal):
    args.set_train_log_df(
        pd.concat(
            [
                args.get_train_log_df(),
                pd.DataFrame(
                    [
                        {
                            "epoch": epoch,
                            "client_id": client_idx,
                            "is_mal": is_mal,
                            "train_re": client.recent_re,
                            "train_latent_z": client.recent_latent_z,
                            "train_loss": client.recent_train_loss,
                            "val_loss": client.recent_val_loss,
                            "threshold": client.threshold,
                            "best_val_loss": client.best_loss,
                            "best_epoch": client.best_epoch,
                            "train_time": client.recent_train_time,
                            "train_validate_time": client.recent_train_validate_time,
                            "model_payload_bytes": client.recent_model_payload_bytes,
                            "detected_mal": getattr(
                                client, "recent_detected_mal", False
                            ),
                            "detection_correct": getattr(
                                client, "recent_detection_correct", False
                            ),
                            "is_training": client.is_training,
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )
    )


def test_on_clients(epoch, poisoned_workers, args, clients):
    """
    Test on all clients per round.
    """

    args.logger.info("Testing {} model epoch #{}", args.model_type, str(epoch))

    rows = []

    for client_idx in range(len(clients)):
        client = clients[client_idx]
        args.logger.info(
            "Client {} test with params:\n threshold {}, test data bactches {}, best epoch {}".format(
                client_idx,
                client.threshold,
                len(client.test_data_loader),
                client.best_epoch,
            )
        )

        best_weight_model = client.best_weight_model
        client.update_nn_parameters(best_weight_model)

        acc, precision, recall, f1, auc = client.test()
        rows.append({
            "epoch": epoch,
            "client_id": client_idx,
            "is_mal": client_idx in poisoned_workers,
            "accuracy": acc,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "auc": auc,
        })
        args.set_test_log_df(
            pd.concat(
                [
                    args.get_test_log_df(),
                    pd.DataFrame(
                        [
                            {
                                "epoch": epoch,
                                "client_id": client_idx,
                                "is_mal": client_idx in poisoned_workers,
                                "accuracy": acc,
                                "precision": precision,
                                "recall": recall,
                                "f1": f1,
                                "auc": auc,
                            }
                        ]
                    ),
                ],
                ignore_index=True,
            )
        )
    try:
        df_epoch = pd.DataFrame(rows)
        metric_cols = ["accuracy", "precision", "recall", "f1", "auc"]

        # Trung bình TẤT CẢ client
        mean_all = df_epoch[metric_cols].mean(numeric_only=True)
        row_all = {
            "epoch": epoch,
            "client_id": "ALL",
            "is_mal": "ALL",
            **{m: mean_all[m] for m in metric_cols},
        }

        # Trung bình BENIGN (is_mal == False)
        benign_df = df_epoch[df_epoch["is_mal"] == False]
        if benign_df.empty:
            row_benign = {
                "epoch": epoch,
                "client_id": "BENIGN",
                "is_mal": False,
                **{m: float("nan") for m in metric_cols},
            }
        else:
            mean_benign = benign_df[metric_cols].mean(numeric_only=True)
            row_benign = {
                "epoch": epoch,
                "client_id": "BENIGN",
                "is_mal": False,
                **{m: mean_benign[m] for m in metric_cols},
            }

        args.set_test_log_df(
            pd.concat(
                [args.get_test_log_df(), pd.DataFrame([row_all, row_benign])],
                ignore_index=True,
            )
        )
    except Exception as e:
        args.logger.warning("Append summary rows failed: {}", str(e))


def run_exp(config):
    log_file = generate_experiment_ids(
        config["model_type"],
        config["poisoned_sample_ratio"],
        config["num_of_poisoned_workers"],
        config["attack_noise_std"],
        config["aggregation_type"],
    )

    print(log_file)

    # Initialize logger
    handler = logger.add(log_file, enqueue=True)
    args = Arguments(logger, config)
    args.log()

    train_data_loader = load_train_data_loader(logger, args)
    val_data_loader = load_val_data_loader(logger, args)
    test_data_loader = load_test_data_loader(logger, args)
    mal_data_loader = load_mal_data_loader(logger, args)

    poisoned_workers = identify_random_elements(
        args.num_workers, args.num_poisoned_workers
    )

    train_data_loaders = client_data_process(
        args,
        train_data_loader,
        poisoned_workers,
        mal_data_loader,
        args.train_batch_size,
    )
    val_data_loaders = client_data_process(
        args, val_data_loader, poisoned_workers, mal_data_loader, args.val_batch_size
    )
    test_data_loaders = client_data_process(
        args,
        test_data_loader,
        poisoned_workers,
        mal_data_loader,
        args.test_batch_size,
        poison=False,
    )

    clients = create_clients(
        args, train_data_loaders, val_data_loaders, test_data_loaders
    )

    args.set_train_log_df(
        pd.DataFrame(
            columns=[
                "epoch",
                "client_id",
                "is_mal",
                "train_re",
                "train_latent_z",
                "train_loss",
                "threshold",
                "best_val_loss",
                "best_epoch",
                "train_time",
                "train_validate_time",
                "model_payload_bytes",
                "detected_mal",
                "detection_correct",
                "is_training",
            ]
        )
    )
    args.set_test_log_df(
        pd.DataFrame(
            columns=[
                "epoch",
                "client_id",
                "is_mal",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "auc",
            ]
        )
    )

    run_machine_learning(clients, poisoned_workers, args)

    log_name = log_file.split(".log")[0]
    args.get_train_log_df().to_csv("{}_train.csv".format(log_name))
    args.get_test_log_df().to_csv("{}_test.csv".format(log_name))

    logger.remove(handler)
