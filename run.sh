#!/bin/bash

# NB-IoT
{
    nohup python3 -u initialize_env.py -data nb_iot  > nb_iot_init.out 2>&1 &
    wait
    nohup python3 -u main.py -data nb_iot > nb_iot_log.out 2>&1 &
} &

# NSL-KDD
{
    nohup python3 -u initialize_env.py -data nsl_kdd  > nsl_kdd_init.out 2>&1 &
    wait
    nohup python3 -u main.py -data nsl_kdd > nsl_kdd_log.out 2>&1 &
} &

# UNSW
{
    nohup python3 -u initialize_env.py -data unsw  > unsw_init.out 2>&1 &
    wait
    nohup python3 -u main.py -data unsw > unsw_log.out 2>&1 &
} &