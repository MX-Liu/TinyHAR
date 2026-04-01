import warnings
import argparse
warnings.filterwarnings("ignore")

import sys

from experiment import Exp

from dataloaders import data_set, data_dict
import torch
import yaml
import os

import torch
from ptflops import get_model_complexity_info
from fvcore.nn import FlopCountAnalysis, parameter_count_table
import typing
import torch.nn as nn
import pandas as pd
from statistics import stdev
import re

windowsize_dic = {
    "dg": 64,
    "dsads": 125,
    "hapt": 128,
    "oppo": 30,
    "pamap2": 99,
    "uschad": 100,
    "wisdm": 100,
    "skodar": 90,
    "motionsense": 128,
    "mhealth": 128,
    "rw": 300
}

def read_mlphar_results(model, dataset,dim):
    weighted_f1_scores = []
    macro_f1_scores = []
    for seed in [1,2,3,4,5]:
        if model == "linear":
            # file_path = f"runlogs_mlp_mix_acc/logs/mlphar_data_{dataset}_seed_{seed}_windowsize_{windowsize_dic[dataset]}_cvfilter_64_DE_kan_MX_linear_CLS_larctankan_PE_identity/score.txt"
            file_path = f"runlogs_mlp_mix/logs/acc_mix_mlphar_data_{dataset}_seed_{seed}_windowsize_{windowsize_dic[dataset]}_hidendim_{dim}_DE_linear_MX_linear_CLS_linear_PE_identity/score.txt"
        else:
        # Define the file path
            file_path = f"runlogs_mlp_mix/logs/acc_mix_mlphar_data_{dataset}_seed_{seed}_windowsize_{windowsize_dic[dataset]}_hidendim_{dim}_DE_{model}_MX_linear_CLS_larctankan_PE_identity/score.txt"
        # Check if the file exists
        if not os.path.exists(file_path):
            print(f"File not found: {file_path}")
        else:
            # Read the file and extract scores
            with open(file_path, 'r') as file:
                for line in file:
                    # Use regex to extract the scores
                    match = re.search(r"Test weighted F1: ([\d.]+)\s+Test macro F1 ([\d.]+)", line)
                    if match:
                        weighted_f1 = float(match.group(1))
                        macro_f1 = float(match.group(2))
                        weighted_f1_scores.append(weighted_f1)
                        macro_f1_scores.append(macro_f1)


    # Print the extracted scores
    # print("Weighted F1 Scores:", weighted_f1_scores)
    # print("Macro F1 Scores:", macro_f1_scores)

    # Example: Calculate the average of the scores
    average_weighted_f1 = sum(weighted_f1_scores) / len(weighted_f1_scores)
    average_macro_f1 = sum(macro_f1_scores) / len(macro_f1_scores)
    std_macro_f1 = stdev(macro_f1_scores)

    # print("Average Weighted F1:", average_weighted_f1)
    # print("Average Macro F1:", average_macro_f1)

    return std_macro_f1, average_macro_f1


def main(ds, m, seed,cross_channel_interaction_type,embeding_type,mix_type, cls_type,token_type,feature_extraction_type,modality,dim):
    
    
    class dotdict(dict):
        """dot.notation access to dictionary attributes"""
        __getattr__ = dict.get
        __setattr__ = dict.__setitem__
        __delattr__ = dict.__delitem__


    args = dotdict()
    args.to_save_path = "Run_logs"
    args.freq_save_path = "Freq_data"
    args.window_save_path = "Sliding_window"
    if 'SLURM_JOB_ID' in os.environ:
        args.root_path = '/ds/other/har/datasets/datasets'
    else:
        args.root_path = '/Users/liu/Library/CloudStorage/OneDrive-dfki.de/work/01_Project/37_KANinHAR/KAN-in-Human-Activity-Recognition/datasets'
    
    args.to_save_path = "Run_logs"    
    args.drop_transition = False
    args.datanorm_type = "standardization"  # None ,"standardization", "minmax"

    args.batch_size = 256
    args.shuffle = True
    args.drop_last = False
    args.train_vali_quote = 0.90

    # training setting
    args.train_epochs = 200

    args.learning_rate = 0.001
    args.learning_rate_patience = 7
    args.learning_rate_factor = 0.1

    args.early_stop_patience = 15

    args.use_gpu = True if torch.cuda.is_available() else False
    args.gpu = 0
    args.use_multi_gpu = False

    args.optimizer = "Adam"
    args.criterion = "CrossEntropy"
    args.data_name = ds
    args.model_type = m
    args.seed = seed
    args.wavelet_filtering = False
    args.wavelet_filtering_regularization = False
    args.wavelet_filtering_finetuning = False
    args.wavelet_filtering_finetuning_percent = 0.5
    args.wavelet_filtering_learnable = False
    args.wavelet_filtering_layernorm = False
    args.regulatization_tradeoff = 0
    args.number_wavelet_filtering = 12
    args.difference = False
    args.filtering = False
    args.magnitude = False
    args.weighted_sampler = False
    args.pos_select = None
    args.sensor_select = None
    args.representation_type = "time"
    args.exp_mode = "LOCV"
    if args.data_name == "skodar":
        args.exp_mode = "SOCV"

    args.modality = modality
    config_file = open(f'configs/data_{modality}.yaml', mode='r')
   

    
    data_config = yaml.load(config_file, Loader=yaml.FullLoader)
    config = data_config[args.data_name]
    if modality != "full_mix":
        args.sensor_select = config["sensor_select"]
        args.pos_select = config["pos_select"]
    elif modality == "full_mix" and args.data_name in ["motionsense","mhealth"]:
        args.sensor_select = config["sensor_select"]

    args.root_path = os.path.join(args.root_path, config["filename"])
    args.sampling_freq = config["sampling_freq"]
    args.num_classes = config["num_classes"]
    window_seconds = config["window_seconds"]
    args.windowsize = int(window_seconds * args.sampling_freq)
    args.input_length = args.windowsize
    # input information
    args.c_in = config["num_channels"]
    args.filter_scaling_factor=0.5
    if args.difference:
        args.c_in = args.c_in * 2

    if args.wavelet_filtering:

        if args.windowsize % 2 == 1:
            N_ds = int(torch.log2(torch.tensor(args.windowsize - 1)).floor()) - 2
        else:
            N_ds = int(torch.log2(torch.tensor(args.windowsize)).floor()) - 2

        args.f_in = args.number_wavelet_filtering * N_ds + 1
    else:
        args.f_in = 1

    if args.model_type in ['tinyhar','kanboost','kanboost_mcnn','kanboost_deepconvlstm']:
        args.cross_channel_interaction_type = cross_channel_interaction_type
        args.cross_channel_aggregation_type = "FC"
        args.temporal_info_interaction_type = "lstm"
        args.temporal_info_aggregation_type = "tnaive"
        args.feature_extraction_type = feature_extraction_type
        args.cls_type = cls_type

    if args.model_type == 'mlphar':
        args.embeding_type = embeding_type
        args.mix_type = mix_type
        args.cls_type = cls_type
        args.token_type = token_type
        args.dim = dim
        args.T = config["T"]
        args.tau = config["Tau"]
        args.num_channels = config["num_channels"]
        
    exp = Exp(args)

    # macs, params = get_model_complexity_info(exp.model, (1, args.input_length, args.c_in), as_strings=False,
    #                                             print_per_layer_stat=True, verbose=False)
    # print('{:<30}  {:<8}'.format('Computational complexity: ', macs))
    # print('{:<30}  {:<8}'.format('Number of parameters: ', params))

    inputs = torch.randn(1,args.input_length, args.c_in)
    flops = FlopCountAnalysis(exp.model, inputs)
    # print(f"FLOPs: {flops.total()}")  # total FLOPs

    count_embed = sum(p.numel() for p in exp.model.model.model_embeding.parameters())
    count_mix = sum(p.numel() for p in exp.model.model.model_mix.parameters())
    count_cls = sum(p.numel() for p in exp.model.model.cls.parameters())
    # print(f"Verification: [{count_embed}, {count_mix}, {count_cls}]")
    para_num = count_embed + count_mix + count_cls
    return para_num, count_embed, count_mix, count_cls, flops.total()


if __name__ == '__main__':
    # seeds = [1, 2, 3, 4, 5]
    # models = ["tinyhar", "sahar", "deepconvlstm_attn", "mcnn",  "deepconvlstm", "attend"]
    # datasets = ["dg", "uschad", "pamap2", "rw", "skodar", "dsads", "hapt", "oppo", "wisdm"]
    parser = argparse.ArgumentParser(description='Reproduce of multiple continual learning algorthms.')
    parser.add_argument('--data_name', type=str, default='mhealth',
                        help='Json file of settings.')
    parser.add_argument('--model', type=str, default='mlphar',
                        help='model selection.')
    parser.add_argument('--seed', type=int, default=1,
                        help='seed selection.')
    parser.add_argument('--cross_channel_interaction_type', type=str, default='transformer',
                        help='cross_channel_interaction_type selection.')
    parser.add_argument('--feature_extraction_type', type=str, default="conv",
                        help='kan.')

    ## config the mlphar
    parser.add_argument('--embeding_type', type=str, default="efficientkan",
                        help=' "kan", "efficientkan", "fastkan", "fourierkan", "wavkan", "larctankan", "linear"' )
    
    parser.add_argument('--mix_type', type=str, default="linear",
                        help=' "kan", "efficientkan", "fastkan", "fourierkan", "wavkan", "larctankan", "linear"' )
    
    parser.add_argument('--cls_type', type=str, default="linear",
                        help=' "kan", "efficientkan", "fastkan", "fourierkan", "wavkan", "larctankan", "linear"' )
    
    parser.add_argument('--token_type', type=str, default="identity",
                        help=' "identity", "rope"' )
    
    parser.add_argument('--modality', type=str, default="acc_mix", 
                        help=' "acc_mix", "imu_mix","full_mix"')
    parser.add_argument('--dim', type=int, default=16,
                        help='16' )

    args = parser.parse_args()

    data_name_list = ["dg", "pamap2", "skodar", "dsads", "hapt", "oppo", "motionsense", "mhealth"]
    count_embed_array = []
    count_mix_array = []
    count_cls_array = []
    dataset_array = []
    model_array = []
    dim_array = []
    flops_array = []
    para_num_array = []
    macro_f1_array = []
    
    for args.data_name in data_name_list:
        for args.embeding_type in ["kan","linear"]:
            if args.embeding_type == "linear":
                for dim in [8,16,24,32,40]:
                    para_num, count_embed, count_mix, count_cls,flops = main(args.data_name, args.model, args.seed,args.cross_channel_interaction_type, args.embeding_type, args.mix_type, args.cls_type, args.token_type,args.feature_extraction_type,args.modality,dim)
                    std_macro_f1, average_macro_f1 = read_mlphar_results(args.embeding_type,args.data_name,dim)
                    count_embed_array.append(count_embed)
                    count_mix_array.append(count_mix)
                    count_cls_array.append(count_cls)
                    dataset_array.append(args.data_name)
                    model_array.append(args.embeding_type)
                    dim_array.append(dim)
                    flops_array.append(flops)
                    para_num_array.append(para_num)
                    macro_f1_array.append(average_macro_f1)
            else:
                dim=16

                # for args.embeding_type in ["kan13","kan23","kan33","kan43","kan53","kan63","kan73","kan83","kan93","kan103","kan153","kan203","kan253"]:
                for args.embeding_type in ["kan13","kan23","kan33","kan43","kan53","kan63"]:
                    std_macro_f1, average_macro_f1 = read_mlphar_results(args.embeding_type,args.data_name,dim)
                    para_num, count_embed, count_mix, count_cls,flops = main(args.data_name, args.model, args.seed,args.cross_channel_interaction_type, args.embeding_type, args.mix_type, args.cls_type, args.token_type,args.feature_extraction_type,args.modality,dim)
                    count_embed_array.append(count_embed)
                    count_mix_array.append(count_mix)
                    count_cls_array.append(count_cls)
                    dataset_array.append(args.data_name)
                    model_array.append(args.embeding_type)
                    dim_array.append(dim)
                    flops_array.append(flops)
                    para_num_array.append(para_num)
                    macro_f1_array.append(average_macro_f1)

    

    para_result = pd.DataFrame({
        "dataset": dataset_array,
        "model": model_array,
        "dim": dim_array,
        "flops":flops_array,

        "DE": count_embed_array,
        "MIX": count_mix_array,
        "CLS": count_cls_array,
        "Param": para_num_array,
        "f1": macro_f1_array 
    })
    para_result.to_csv('result_visulization.csv', index=False)

    print(para_result)