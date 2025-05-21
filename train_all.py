from future.moves import sys
from torch.multiprocessing import Pool
import subprocess
import shlex
import os
import argparse
import torch
import random
import numpy as np


def run_command(command):
    #print (command)
    process = subprocess.Popen(shlex.split(command), shell=False, stdout=subprocess.PIPE)
    while True:
        output = process.stdout.readline()
        if process.poll() is not None:
            break
        if output:
            print (output.strip())
    rc = process.poll()
    return rc

def hp_tuning(hp):

    # TODO REPLACE BY YOUR HYPERPARAMETERS

    command = ['python train.py',
                '--model', hp['model'],
                '--data_name', hp['data_name'],
                '--seed', hp['seed'],
                '--cross_channel_interaction_type', hp['cross_channel_interaction_type'],
                '--embeding_type', hp['embeding_type'],
                '--feature_extraction_type', hp['feature_extraction_type'],
                '--modality', hp['modality'],
                '--mix_type', hp['mix_type'],
                '--cls_type', hp['cls_type'],
                '--token_type', hp['token_type'],
                '--dim', hp['dim'],
                '--train_mode', hp['train_mode'],
                '--n_filter', hp['n_filter'],
                ]
    

    command = ' '.join(command)
    run_command(command)

    # log_path = os.path.join('logs', str(hp_sample) + '.json')
    # rs.write_params(log_path)


if __name__ == "__main__":

    # Reproducibility: Ensure subprocesses have the same seed
    
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--model', type=str, default='tinyhar',
                        help='model selection.')
    parser.add_argument('--seed', type=str, default="1",
                        help='seed selection.')
    parser.add_argument('--cross_channel_interaction_type', type=str, default='transformer',
                        help='cross_channel_interaction_type selection.')
    ## config the mlphar
    parser.add_argument('--embeding_type', type=str, default="linear",
                        help=' "kan", "efficientkan", "fastkan", "fourierkan", "wavkan", "larctankan", "linear"' )
    
    parser.add_argument('--mix_type', type=str, default="linear",
                        help=' "kan", "efficientkan", "fastkan", "fourierkan", "wavkan", "larctankan", "linear"' )
    
    parser.add_argument('--cls_type', type=str, default="linear",
                        help=' "kan", "efficientkan", "fastkan", "fourierkan", "wavkan", "larctankan", "linear"' )
    parser.add_argument('--token_type', type=str, default="identity",
                        help=' "identity", "rope", "fastkan", "fourierkan", "wavkan", "larctankan", "linear"' )
    parser.add_argument('--feature_extraction_type', type=str, default="conv",
                        help=' "kan", "efficientkan", "fastkan", "fourierkan", "wavkan", "larctankan", "linear"' )
    parser.add_argument('--modality', type=str, default="acc_mix", 
                        help=' "acc_mix", "imu_mix"')
    parser.add_argument('--train_mode', type=str, default="0",
                        help='train_mode selection. 0: normal, 1: contrastive learning, 2: ...')
    parser.add_argument('--dim', type=str, default="16", 
                        help='16' ),
    parser.add_argument('--n_filter', type=str, default="64", 
                        help='64' )
    args = parser.parse_args()
    
    
    hp = []

    data_name_list = ["pamap2","dsads","wisdm","motionsense", "hapt"]
    # data_name_list = ["dg", "uschad", "pamap2", "skodar", "dsads", "hapt", "oppo", "wisdm","motionsense", "mhealth"]

    # data_name_list = ["dsads", "mhealth"]
    # data_name_list =["wisdm", "oppo", "skodar", "rw","uschad"]
    # data_name_list = ["realworld_30hz_clean", "wisdm_30hz_clean","oppo_33hz_w10_o5","pamap_100hz_w10_o5"]
    
    JOBS_PER_GPU = len(data_name_list)
    
    for i in range(JOBS_PER_GPU):
        hp_dic1 = {
            'data_name': data_name_list[i],
            "seed": args.seed,
            "model": args.model,
            "cross_channel_interaction_type": args.cross_channel_interaction_type,
            "embeding_type": args.embeding_type,
            "mix_type": args.mix_type,
            "cls_type": args.cls_type,
            "token_type": args.token_type,
            "feature_extraction_type": args.feature_extraction_type,
            "modality": args.modality,
            "dim": args.dim,
            "train_mode": args.train_mode,
            "n_filter": args.n_filter,
        }
        hp.append(hp_dic1)
            
    pool = Pool(processes=JOBS_PER_GPU)
    pool.map(hp_tuning, hp, chunksize=1)
    pool.close()
    pool.join()

