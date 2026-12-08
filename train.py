import argparse
import os
import warnings

import torch
import yaml

from dataloaders import resolve_dataset_source
from experiment import Exp

warnings.filterwarnings("ignore")


def main(ds, m, seed,cross_channel_interaction_type,embeding_type,mix_type, cls_type,token_type,feature_extraction_type,modality,dim=None, *, wandb=False, wandb_project=None,
         dataset_source="auto", datasets_dir=None, whar_channels=None,
         manuscript_profile=None, profile_model=False, epochs=200):
    
    
    class dotdict(dict):
        """dot.notation access to dictionary attributes"""
        __getattr__ = dict.get
        __setattr__ = dict.__setitem__
        __delattr__ = dict.__delitem__


    args = dotdict()
    dataset_source = resolve_dataset_source(ds, dataset_source)
    args.dataset_source = dataset_source
    args.manuscript_profile = manuscript_profile
    if manuscript_profile is not None and (dataset_source != "whar" or whar_channels):
        raise ValueError("Manuscript profiles require the WHAR loader and its specified sensor channels.")
    args.wandb = wandb or wandb_project is not None
    args.wandb_project = wandb_project
    args.to_save_path = os.path.join("Run_logs", "disjoint_splits")
    args.freq_save_path = "Freq_data"
    args.window_save_path = "Sliding_window"
    args.drop_transition = False
    args.datanorm_type = "standardization"  # None ,"standardization", "minmax"

    args.batch_size = 256
    args.shuffle = True
    args.drop_last = False
    args.train_vali_quote = 0.90

    # training setting
    if epochs < 1:
        raise ValueError("Training requires at least one epoch.")
    args.train_epochs = epochs

    args.learning_rate = 0.001
    args.learning_rate_patience = 7
    args.learning_rate_factor = 0.1

    args.early_stop_patience = 30 if manuscript_profile is not None else 15

    args.use_gpu = True if torch.cuda.is_available() else False
    args.gpu = 0
    args.use_multi_gpu = False

    args.optimizer = "Adam"
    args.criterion = "CrossEntropy"
    args.class_weighting = "inverse_frequency" if manuscript_profile is not None else "none"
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

    dataset = None
    if dataset_source == "whar":
        from dataloaders.whar import WHARData

        cache_path = datasets_dir or os.environ.get("WHAR_DATASETS_DIR") or "datasets"
        args.to_save_path = os.path.join("Run_logs", "whar")
        dataset = WHARData(args, cache_path, channels=whar_channels, manuscript_profile=manuscript_profile)
    else:
        if whar_channels is not None or datasets_dir is not None:
            raise ValueError("--whar-channels and --datasets-dir require --dataset-source whar.")
        args.modality = modality
        with open(f"configs/data_{modality}.yaml") as config_file:
            config = yaml.load(config_file, Loader=yaml.FullLoader)[ds]
        if modality != "full_mix":
            args.sensor_select = config["sensor_select"]
            args.pos_select = config["pos_select"]
        elif ds in ("motionsense", "mhealth"):
            args.sensor_select = config["sensor_select"]
        if 'SLURM_JOB_ID' in os.environ:
            args.root_path = '/ds/other/har/datasets/datasets'
        else:
            args.root_path = '/Users/liu/Library/CloudStorage/OneDrive_backup/work/01_Project/37_KANinHAR/KAN-in-Human-Activity-Recognition/datasets'
        args.root_path = os.path.join(args.root_path, config["filename"])
        args.sampling_freq = config["sampling_freq"]
        args.num_classes = config["num_classes"]
        args.windowsize = int(config["window_seconds"] * args.sampling_freq)
        args.input_length = args.windowsize
        args.c_in = config["num_channels"]

    if run_dir := os.environ.get("TINYHAR_RUN_DIR"):
        args.to_save_path = run_dir
        if dataset is None:
            args.window_save_path = os.path.join(run_dir, "windows")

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

    if args.model_type in ['tinyhar','kanboost','kanboost_mcnn','kanboost_deepconvlstm','deepconvgru']:
        args.cross_channel_interaction_type = cross_channel_interaction_type
        args.cross_channel_aggregation_type = "FC"
        args.temporal_info_interaction_type = "lstm"
        args.temporal_info_aggregation_type = "tnaive"
        args.feature_extraction_type = feature_extraction_type
        args.cls_type = cls_type

    if args.model_type in ("mlphar", "mlphar_reference"):
        if args.model_type == "mlphar_reference" and token_type != "identity":
            raise ValueError("Reference MLP-HAR uses its original segment extractor without a token transform.")
        args.embeding_type = embeding_type
        args.mix_type = mix_type
        args.cls_type = cls_type
        args.token_type = token_type
        args.dim = dim if dim is not None else (6 if args.model_type == "mlphar_reference" else 16)

    if args.model_type == "mlphar":
        if dataset is None:
            args.T, args.tau = config["T"], config["Tau"]
            args.num_channels = config["num_channels"]
        else:
            from dataloaders.whar import mlphar_token_shape

            args.T, args.tau = (
                dataset.token_shape if manuscript_profile is not None else mlphar_token_shape(args.windowsize)
            )
            args.num_channels = args.c_in
        if args.windowsize != args.T * args.tau:
            raise ValueError(
                f"{ds}: MLPHAR requires T × Tau = {args.T * args.tau} samples, "
                f"but the configured window has {args.windowsize}"
            )

    exp = Exp(args) if dataset is None else Exp(args, dataset=dataset)

    if profile_model:
        import json
        from pathlib import Path
        from fvcore.nn import FlopCountAnalysis

        exp.model.eval()
        sample = torch.zeros(1, args.f_in, args.windowsize, args.c_in, device=exp.device)
        analysis = FlopCountAnalysis(exp.model, sample).unsupported_ops_warnings(False)
        flops = analysis.total()
        unsupported = dict(analysis.unsupported_ops())
        result = {
            "parameters": int(exp.model_size),
            "fvcore_flops": int(flops),
            "unsupported_ops": unsupported,
            "flops_are_partial": bool(unsupported),
            "input_shape": list(sample.shape),
        }
        if args.model_type == "mlphar":
            result["module_parameters"] = {
                name: sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)
                for name, module in exp.model.model.named_children()
            }
        elif args.model_type == "mlphar_reference":
            reference = exp.model.model.model
            result["module_parameters"] = {
                "embedding": sum(p.numel() for p in reference.fft_embedding_block.parameters()),
                "mixer": sum(p.numel() for p in reference.mixer_layer.parameters()),
                "classifier": sum(p.numel() for layer in (reference.merge, reference.norm, reference.predict)
                                  for p in layer.parameters()),
            }
        output = Path(args.to_save_path) / "profile.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")

    exp.train()


if __name__ == '__main__':
    # seeds = [1, 2, 3, 4, 5]
    # models = ["tinyhar", "sahar", "deepconvlstm_attn", "mcnn",  "deepconvlstm", "attend"]
    # datasets = ["dg", "uschad", "pamap2", "rw", "skodar", "dsads", "hapt", "oppo", "wisdm"]
    parser = argparse.ArgumentParser(description='Reproduce of multiple continual learning algorthms.')
    parser.add_argument('--data_name', type=str, default='pamap2',
                        help='Json file of settings.')
    parser.add_argument('--model', type=str, default='mlphar',
                        help='model selection.')
    parser.add_argument('--seed', type=int, default=3,
                        help='seed selection.')
    parser.add_argument('--cross_channel_interaction_type', type=str, default='transformer',
                        help='cross_channel_interaction_type selection.')
    parser.add_argument('--feature_extraction_type', type=str, default="efficientkan",
                        help='kan.')

    ## config the mlphar
    parser.add_argument('--embeding_type', type=str,
                        help=' "kan", "efficientkan", "fastkan", "fourierkan", "wavkan", "larctankan", "linear"' )
    
    parser.add_argument('--mix_type', type=str, default="linear",
                        help=' "kan", "efficientkan", "fastkan", "fourierkan", "wavkan", "larctankan", "linear"' )
    
    parser.add_argument('--cls_type', type=str,
                        help=' "kan", "efficientkan", "fastkan", "fourierkan", "wavkan", "larctankan", "linear"' )
    parser.add_argument('--dim', type=int, help="Embedding width (default: 6 for reference MLP-HAR, 16 for MLPHAR).")
    
    parser.add_argument('--token_type', type=str, default="identity",
                        help=' "identity", "rope"' )
    
    parser.add_argument('--modality', type=str, default="acc_mix", 
                        help=' "acc_mix", "imu_mix","full_mix"')

    parser.add_argument("--wandb", action="store_true", help="Log experiments to Weights & Biases.")
    parser.add_argument("--wandb-project", help="Enable W&B and override WANDB_PROJECT (default: tinyhar).")
    parser.add_argument("--dataset-source", choices=("auto", "whar", "legacy"), default="auto",
                        help="Use WHAR by default for migrated datasets and legacy for the remaining loaders.")
    parser.add_argument("--datasets-dir", help="WHAR download and cache directory (default: ./datasets).")
    parser.add_argument("--whar-channels", nargs="+", help="Override the upstream WHAR sensor channel selection.")
    parser.add_argument("--manuscript-profile", choices=("acc", "imu", "multi", "imu5", "imu10"))
    parser.add_argument("--epochs", type=int, default=200, help="Maximum training epochs per fold.")
    parser.add_argument("--profile-model", action="store_true", help="Save parameter and FLOP estimates.")
    args = parser.parse_args()
    if args.embeding_type is None:
        args.embeding_type = "linear" if args.model == "mlphar_reference" else "efficientkan"
    if args.cls_type is None:
        args.cls_type = "linear" if args.model == "mlphar_reference" else "larctankan"
    main(args.data_name, args.model, args.seed,args.cross_channel_interaction_type, args.embeding_type, args.mix_type, args.cls_type, args.token_type,args.feature_extraction_type,args.modality,args.dim, wandb=args.wandb, wandb_project=args.wandb_project,
         dataset_source=args.dataset_source, datasets_dir=args.datasets_dir, whar_channels=args.whar_channels,
         manuscript_profile=args.manuscript_profile, profile_model=args.profile_model, epochs=args.epochs)
