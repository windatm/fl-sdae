from datetime import datetime


def generate_experiment_ids(
    model_type, replacement_ratio, num_poisoned_workers, attack_noise_std, aggregation_type
):
    """
    Generate the filename for experiment ID.

    :param model_type: index for experiments
    :param replacement_ratio: ratio
    :param num_poisoned_workers: number of poison client
    """
    if num_poisoned_workers == 0:
        log_file = "logs/{}_{}_{}_{}.log".format(
            model_type,
            str(num_poisoned_workers),
            str(aggregation_type),
            str(datetime.now().strftime("%d_%m_%Y_%H_%M_%S")),
        )
    else:
        log_file = "logs/{}_{}_{}_{}_{}_{}.log".format(
            model_type,
            str(num_poisoned_workers),
            str(aggregation_type),
            str(replacement_ratio),
            str(attack_noise_std),
            str(datetime.now().strftime("%d_%m_%Y_%H_%M_%S")),
        )

    return log_file
