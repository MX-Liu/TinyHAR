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





def main(train_mode, ds, m, seed,cross_channel_interaction_type,embeding_type,mix_type, cls_type,token_type,feature_extraction_type,modality,dim=16, n_filter=64):
       
    
    class dotdict(dict):
        """dot.notation access to dictionary attributes"""
        __getattr__ = dict.get
        __setattr__ = dict.__setitem__
        __delattr__ = dict.__delitem__


    args = dotdict()
    args.train_mode = train_mode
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
    args.filter_scaling_factor=1.0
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

    args.n_filter = n_filter
    if args.model_type in ['tinyhar','kanboost','kanboost_mcnn','kanboost_deepconvlstm','deepconvgru']:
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
    if train_mode == 0:
        exp.train()
    else:
        exp.train_contrastive()
   
if __name__ == '__main__':
    # seeds = [1, 2, 3, 4, 5]
    # models = ["tinyhar", "sahar", "deepconvlstm_attn", "mcnn",  "deepconvlstm", "attend"]
    # datasets = ["dg", "uschad", "pamap2", "rw", "skodar", "dsads", "hapt", "oppo", "wisdm"]
    parser = argparse.ArgumentParser(description='Reproduce of multiple continual learning algorthms.')
    parser.add_argument('--data_name', type=str, default='motionsense',
                        help='Json file of settings.')
    parser.add_argument('--model', type=str, default='deepconvlstm',
                        help='model selection.')
    
    parser.add_argument('--train_mode', type=int, default=0,
                        help='exp_mode selection. 0: normal, 1: contrastive learning, 2: ...')
    parser.add_argument('--seed', type=int, default=1,
                        help='seed selection.')
    parser.add_argument('--cross_channel_interaction_type', type=str, default='transformer',
                        help='cross_channel_interaction_type selection.')
    parser.add_argument('--feature_extraction_type', type=str, default="conv",
                        help='kan.')

    ## config the mlphar
    parser.add_argument('--embeding_type', type=str, default="linear",
                        help=' "kan", "efficientkan", "fastkan", "fourierkan", "wavkan", "larctankan", "linear"' )
    
    parser.add_argument('--mix_type', type=str, default="linear",
                        help=' "kan", "efficientkan", "fastkan", "fourierkan", "wavkan", "larctankan", "linear"' )
    
    parser.add_argument('--cls_type', type=str, default="linear",
                        help=' "kan", "efficientkan", "fastkan", "fourierkan", "wavkan", "larctankan", "linear"' )
    parser.add_argument('--dim', type=int, default=16,
                        help='16' )
    
    parser.add_argument('--token_type', type=str, default="identity",
                        help=' "identity", "rope"' )
    
    parser.add_argument('--modality', type=str, default="full_mix", 
                        help=' "acc_mix", "imu_mix","full_mix"'),
    
    parser.add_argument('--n_filter', type=int, default=128,
                        help='number of filter in deepconvlstm' )
    
    args = parser.parse_args()
    main(args.train_mode, args.data_name, args.model, args.seed,args.cross_channel_interaction_type, args.embeding_type, args.mix_type, args.cls_type, args.token_type,args.feature_extraction_type,args.modality,args.dim, args.n_filter)
    