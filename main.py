from agents.server import run_exp
import yaml
import argparse
from function.utils.common_util import get_exp_config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Config Environment")
    parser.add_argument("-data", type=str, default="nsl_kdd", help="Dataset to use")

    arg_parser = parser.parse_args()
    dataset = arg_parser.data
    # cic_ids, nb_iot, nsl_kdd, nsl_kdd_one_class, unsw, unsw_big, unsw_one_class, spambase, ctu13_08 09 10 13, internet_ad

    with open(f"./config/{dataset}.yaml", "r") as stream:
        data_loaded = yaml.safe_load(stream)
        list_configs = get_exp_config(data_loaded)
        for config in list_configs:
            print("================Run EXP=================")
            # print(config)
            run_exp(config)
