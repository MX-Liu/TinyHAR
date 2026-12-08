from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch import optim
import os
import numpy as np
import time
from dataloaders import data_dict,data_set
from manuscript import BASELINE, HYBRID
from sklearn.metrics import confusion_matrix
from models.model_builder import load_model_config, model_builder

from torch.utils.data.sampler import WeightedRandomSampler
from sklearn.metrics import accuracy_score
from sklearn.metrics import f1_score
from utils import EarlyStopping, adjust_learning_rate_class, mixup_data, MixUpLoss
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

import random


_METRICS = ("loss", "accuracy", "f1_weighted", "f1_macro", "f1_micro")
_DATASET_NAMES = {
    "dg": "Daphnet", "dsads": "DSADS", "pamap2": "PAMAP2", "oppo": "Opportunity",
    "skodar": "SkodaR", "hapt": "HAPT", "motionsense": "MotionSense", "mhealth": "MHEALTH",
}
_MODEL_NAMES = {
    "mlphar_reference": "Reference MLP-HAR",
    "mlphar": "MLPHAR", "tinyhar": "TinyHAR", "mcnn": "MCNN", "deepconvlstm": "DeepConvLSTM",
    "kanboost": "KANboost TinyHAR", "kanboost_mcnn": "KANboost MCNN",
    "kanboost_deepconvlstm": "KANboost DeepConvLSTM", "deepconvgru": "DeepConvGRU",
    "deepconvlstm_attn": "DeepConvLSTM Attention", "attend": "Attend", "sahar": "SA-HAR",
}
_PROFILE_NAMES = {"acc": "ACC", "imu": "IMU", "multi": "Multi-sensor", "imu5": "IMU 5s", "imu10": "IMU 10s"}
_MODULE_NAMES = {
    "conv": "Conv", "linear": "Linear", "kan": "KAN", "efficientkan": "EfficientKAN",
    "fastkan": "FastKAN", "wavkan": "WavKAN",
    "fourierkan": "FourierKAN", "larctankan": "LarctanKAN", "fan": "FAN",
}


def _wandb_module_name(module):
    if module.startswith("efficientkan_grid"):
        return f"EfficientKAN (grid {module.removeprefix('efficientkan_grid')})"
    return _MODULE_NAMES.get(module, module.replace("_", " "))


def wandb_run_name(config):
    """Format the display name independently of the checkpoint directory name."""
    dataset = config.get("data_name") or "Dataset"
    model = config.get("model_type") or "Model"
    variant = _MODEL_NAMES.get(model, model.replace("_", " "))
    if model in ("mlphar", "mlphar_reference"):
        stages = tuple(config.get(key) or "linear" for key in ("embeding_type", "mix_type", "cls_type"))
        if stages == BASELINE:
            variant += " baseline"
        elif stages == HYBRID:
            variant = "KAN-MLP-Mixer"
        elif stages[0].startswith("efficientkan_grid") and stages[1:] == HYBRID[1:]:
            variant = f"KAN-MLP-Mixer (grid {stages[0].removeprefix('efficientkan_grid')})"
        elif len(set(stages)) == 1:
            variant += f" full {_wandb_module_name(stages[0])}"
        else:
            modules = [f"{name} {_wandb_module_name(module)}"
                       for name, module in zip(("Embed", "Mixer", "Classifier"), stages) if module != "linear"]
            variant += " · " + " + ".join(modules)
    elif model.startswith("kanboost") or model == "deepconvgru":
        features = config.get("feature_extraction_type") or "conv"
        classifier = config.get("cls_type") or "linear"
        variant += f" · Features {_wandb_module_name(features)} + Classifier {_wandb_module_name(classifier)}"
    else:
        variant += " baseline"

    parts = [_DATASET_NAMES.get(dataset, dataset), variant]
    profile, modality = config.get("manuscript_profile"), config.get("modality")
    if profile:
        parts.append(_PROFILE_NAMES.get(profile, profile))
    elif modality:
        parts.append("WHAR" if modality.startswith("whar_") else modality.replace("_", " "))
        if window := config.get("windowsize"):
            parts.append(f"{window} samples")
    if model in ("mlphar", "mlphar_reference"):
        if (width := config.get("dim")) is not None:
            parts.append(f"d={width}")
        if (tokens := config.get("token_type")) and tokens != "identity":
            parts.append(f"Tokens {_wandb_module_name(tokens)}")
    if (seed := config.get("seed")) is not None:
        parts.append(f"seed {seed}")
    if (epochs := config.get("train_epochs")) is not None and epochs != 200:
        parts.append(f"max {epochs} {'epoch' if epochs == 1 else 'epochs'}")
    return " · ".join(parts)


def _fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _write_json(path, value):
    path = Path(path)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


class Exp(object):
    def __init__(self, args, dataset=None):
        self.args = args
        self.dataset = dataset

        # set the device
        self.device = self.acquire_device()

        self.optimizer_dict = {"Adam":optim.Adam}
        self.criterion_dict = {"MSE":nn.MSELoss,"CrossEntropy":nn.CrossEntropyLoss}

        self.model  = self.build_model().to(self.device)
        print("Done!")
        self.model_size = np.sum([para.numel() for para in self.model.parameters() if para.requires_grad])
        print("Parameter :", self.model_size)


        print("Set the seed as : ", self.args.seed)

    def acquire_device(self):
        if self.args.use_gpu:
            device = torch.device('cuda:{}'.format(self.args.gpu))
            print('Use GPU: cuda:{}'.format(self.args.gpu))
        else:
            device = torch.device('cpu')
            print('Use CPU')
        # device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        return device

    def build_model(self):
        model = model_builder(self.args)
        return model

    def _select_optimizer(self):
        if self.args.optimizer not in self.optimizer_dict.keys():
            raise NotImplementedError
        model_optim = self.optimizer_dict[self.args.optimizer](self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        if self.args.criterion not in self.criterion_dict.keys():
            raise NotImplementedError
        criterion = self.criterion_dict[self.args.criterion]()
        return criterion

    def _fold_cross_entropy(self, train_loader):
        weights = None
        if getattr(self.args, "class_weighting", None) == "inverse_frequency":
            counts = train_loader.dataset.class_counts
            average_count = sum(counts.values()) / len(counts)
            # Keep evaluation loss defined for classes absent from this training fold.
            weights = torch.ones(self.args.num_classes, device=self.device)
            for label, count in counts.items():
                weights[label] = average_count / count
        return nn.CrossEntropyLoss(weight=weights).to(self.device)

    def _get_data(self, data, flag="train", weighted_sampler = False):
        dataset = data.torch_dataset(flag) if self.dataset is not None else data_set(self.args, data, flag)
        is_training = flag == "train"
        sampler = None
        if weighted_sampler and is_training:
            sampler = WeightedRandomSampler(dataset.act_weights, len(dataset.act_weights))
        return DataLoader(
            dataset, batch_size=self.args.batch_size, shuffle=is_training and sampler is None,
            sampler=sampler, num_workers=0, drop_last=False,
        )

    def get_setting_name(self):
        args = self.args
        model_type = args.model_type
        prefix = f"{args.modality}_{model_type}_data_{args.data_name}_seed_{args.seed}_windowsize_{args.windowsize}"
        if model_type in ("mlphar", "mlphar_reference"):
            return (
                f"{prefix}_hidendim_{args.dim}_DE_{args.embeding_type}"
                f"_MX_{args.mix_type}_CLS_{args.cls_type}_PE_{args.token_type}"
            )

        if model_type in ("tinyhar", "kanboost"):
            config = load_model_config(model_type)
            prefix += f"_cvfilter_{config['filter_num']}"
            if model_type == "kanboost":
                prefix += f"_DE_{args.feature_extraction_type}"
            setting = (
                f"{prefix}_CI_{args.cross_channel_interaction_type}_CA_{args.cross_channel_aggregation_type}"
                f"_TI_{args.temporal_info_interaction_type}_TA_{args.temporal_info_aggregation_type}"
            )
            return f"{setting}_CLS_{args.cls_type}" if model_type == "kanboost" else setting

        recurrent_filters = {
            "deepconvlstm": ("lstmfilter", "nb_units_lstm"),
            "kanboost_deepconvlstm": ("lstmfilter", "nb_units_lstm"),
            "deepconvlstm_attn": ("lstmfilter", "nb_units_lstm"),
            "deepconvgru": ("lstmfilter", "nb_units_gru"),
            "attend": ("grufilter", "hidden_dim"),
            "sahar": ("grufilter", None),
        }
        if model_type not in recurrent_filters and model_type not in ("mcnn", "kanboost_mcnn"):
            raise NotImplementedError
        config = load_model_config(model_type)
        if model_type in ("kanboost_mcnn", "kanboost_deepconvlstm", "deepconvgru"):
            prefix += f"_DE_{args.feature_extraction_type}_CLS_{args.cls_type}"
        filters = config["filter_num" if model_type == "attend" else "nb_filters"]
        setting = f"{prefix}_waveFilter_{args.wavelet_filtering}_Fscaling_{args.filter_scaling_factor}_cvfilter_{filters}"
        if model_type in recurrent_filters:
            label, key = recurrent_filters[model_type]
            value = config[key] if key is not None else None
            setting += f"_{label}_{value}"
        return f"{setting}_Regu_{args.wavelet_filtering_regularization}_wavelearnble_{args.wavelet_filtering_learnable}"

    def update_gamma(self ):
        for n, parameter in self.model.named_parameters():
            if "gamma" in n:
                parameter.grad.data.add_(self.args.regulatization_tradeoff*torch.sign(parameter.data))  # L1


    def _fit(self, model, train_loader, val_loader, criterion, optimizer, cv_path,
             epoch_log, patience, *, regularize=False, prefix="", run=None, scope=""):
        early_stopping = EarlyStopping(patience=patience, verbose=True)
        adapt_learning_rate = adjust_learning_rate_class(self.args, True)
        train_steps = len(train_loader)
        (Path(cv_path) / "best_vali.pth").unlink(missing_ok=True)
        if run is not None:
            run.define_metric(f"{scope}/*", step_metric=f"{scope}/epoch")

        for epoch in range(1, self.args.train_epochs + 1):
            losses = []
            model.train()
            epoch_start = time.time()
            for inputs, _, targets in train_loader:
                inputs = inputs.to(self.device)
                targets = targets.long().to(self.device)
                loss = criterion(model(inputs), targets)
                if regularize:
                    penalty = sum(parameter.abs().sum() for name, parameter in model.named_parameters()
                                  if "gamma" in name)
                    loss = loss + self.args.regulatization_tradeoff * penalty
                if isinstance(criterion, nn.CrossEntropyLoss) and criterion.weight is not None:
                    batch_loss, loss_weight = torch.stack((loss.detach(), criterion.weight[targets].sum())).tolist()
                else:
                    batch_loss, loss_weight = loss.item(), targets.numel()
                if not isfinite(batch_loss):
                    raise FloatingPointError(f"Non-finite training loss in {cv_path}, epoch {epoch}")
                losses.append((batch_loss, loss_weight))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            timing = f"{prefix}Epoch: {epoch} cost time: {time.time() - epoch_start}"
            print(timing)
            epoch_log.write(timing + "\n")
            train_loss = sum(loss * count for loss, count in losses) / sum(count for _, count in losses)
            val_loss, val_acc, weighted_f1, macro_f1, micro_f1 = self.validation(model, val_loader, criterion)
            metrics = (
                f"{prefix}VALI: Epoch: {epoch}, Steps: {train_steps} | "
                f"Train Loss: {train_loss:.7f}  Vali Loss: {val_loss:.7f} "
                f"Vali Accuracy: {val_acc:.7f}  Vali weighted F1: {weighted_f1:.7f}  "
                f"Vali macro F1 {macro_f1:.7f} "
            )
            print(metrics)
            epoch_log.write(metrics + "\n")
            if run is not None:
                run.log({
                    f"{scope}/epoch": epoch,
                    f"{scope}/training/loss": float(train_loss),
                    f"{scope}/training/learning_rate": optimizer.param_groups[0]["lr"],
                    f"{scope}/validation/loss": float(val_loss),
                    f"{scope}/validation/accuracy": float(val_acc),
                    f"{scope}/validation/f1_weighted": float(weighted_f1),
                    f"{scope}/validation/f1_macro": float(macro_f1),
                    f"{scope}/validation/f1_micro": float(micro_f1),
                })
            early_stopping(val_loss, model, cv_path, macro_f1, weighted_f1, epoch_log)
            if early_stopping.early_stop:
                print("Early stopping")
                break
            epoch_log.write("-" * 88 + "\n")
            epoch_log.flush()
            if isfinite(val_loss):
                adapt_learning_rate(optimizer, val_loss)
        if early_stopping.best_score is None:
            raise FloatingPointError(f"No finite validation loss in {cv_path}")

    def train(self):
        setting = self.get_setting_name()
        if not getattr(self.args, "wandb", False):
            return self._train(setting)

        # Load the local credential inside the training process, including on Slurm.
        if not os.getenv("WANDB_API_KEY") and os.getenv("WANDB_MODE") not in {
            "offline", "dryrun", "disabled",
        }:
            key_file = Path(__file__).with_name("wandbkey.txt")
            try:
                key = key_file.read_bytes().strip()
            except FileNotFoundError:
                pass  # W&B can use credentials saved by wandb login.
            else:
                if not key or any(not 33 <= byte <= 126 for byte in key):
                    raise ValueError("wandbkey.txt must contain a single W&B API key.")
                os.environ["WANDB_API_KEY"] = key.decode("ascii")

        try:
            import wandb
        except ModuleNotFoundError as error:
            if error.name != "wandb":
                raise
            raise RuntimeError("W&B logging requires the wandb package. Install it with pip install wandb.") from error

        args = self.args if isinstance(self.args, dict) else vars(self.args)
        config = {
            key: value for key, value in args.items()
            if key not in {"wandb", "wandb_project"} and not key.endswith("_path")
        }
        config["parameters"] = int(self.model_size)
        project = getattr(self.args, "wandb_project", None) or os.getenv("WANDB_PROJECT") or "tinyhar"
        os.makedirs(self.args.to_save_path, exist_ok=True)
        with wandb.init(
            project=project,
            name=wandb_run_name(config),
            job_type="train",
            config=config,
            dir=self.args.to_save_path,
            save_code=False,
            settings=wandb.Settings(console="off", disable_git=True),
        ) as run:
            return self._train(setting, run)

    @staticmethod
    def _log_test_results(run, fold, phase, results, checkpoint):
        scope = f"cv_{fold}/{phase}/test"
        run.log({f"{scope}/{name}": float(value) for name, value in zip(_METRICS, results)})
        run.log_model(checkpoint, name=f"model-{run.id}-cv_{fold}-{phase}")

    def _train(self, setting, run=None):
        print("Setting name is : ", setting)
        path = os.path.join(self.args.to_save_path,'logs/'+setting)
        self.path = path
        if not os.path.exists(path):
            os.makedirs(path)

        score_log_file_name = os.path.join(self.path, "score.txt")

        torch.manual_seed(self.args.seed)
        torch.cuda.manual_seed(self.args.seed)
        torch.cuda.manual_seed_all(self.args.seed)
        torch.backends.cudnn.deterministic = True 
        random.seed(self.args.seed)
        np.random.seed(self.args.seed)

        # load the data
        dataset = self.dataset if self.dataset is not None else data_dict[self.args.data_name](self.args)


        print("================ {} Mode ====================".format(dataset.exp_mode))
        print("================ {} CV ======================".format(dataset.num_of_cv))


        num_of_cv = dataset.num_of_cv
        test_results = {"fit": [], "finetune": []}


        manuscript = bool(getattr(self.args, "manuscript_profile", None))
        protocol = None
        if manuscript:
            protocol = {
                "channels": self.args.whar_channels,
                "classes": self.args.whar_activity_names,
                "sampling_hz": self.args.sampling_freq,
                "window_samples": self.args.windowsize,
                "window_overlap": self.args.whar_window_overlap,
                "normalization": self.args.whar_normalization,
                "evaluation": dataset.exp_mode,
                "metric_version": 2,
                "early_stop_patience": self.args.early_stop_patience,
                "class_weighting": getattr(self.args, "class_weighting", None) or "none",
                "split_fingerprints": {
                    split.identifier: _fingerprint(vars(split)) for split in dataset.splits
                },
            }
            config = self.args if isinstance(self.args, dict) else vars(self.args)
            resume_key = _fingerprint({
                "protocol": protocol,
                "config": {key: value for key, value in config.items()
                           if key not in {"wandb", "wandb_project", "to_save_path"}},
                "windows": dataset.pre.windowing_step._load_hash(),
            })

        for iter in range(num_of_cv):

            torch.manual_seed(self.args.seed)
            torch.cuda.manual_seed(self.args.seed)
            torch.cuda.manual_seed_all(self.args.seed)
            torch.backends.cudnn.deterministic = True 
            random.seed(self.args.seed)
            np.random.seed(self.args.seed)
            torch.backends.cudnn.benchmark = False
            # os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
 

            print("================ the {} th CV Experiment ================ ".format(iter))
	
            cv_path = os.path.join(self.path, f"cv_{iter}")
            checkpoint = os.path.join(cv_path, "final_best_vali.pth")
            fold_record = Path(cv_path) / "fold_result.json"
            if manuscript and not self.args.wavelet_filtering_finetuning:
                if fold_record.is_file():
                    completed = json.loads(fold_record.read_text())
                    if completed["resume_key"] != resume_key:
                        raise ValueError(f"{fold_record}: completed fold belongs to a different configuration")
                    if Path(checkpoint).is_file():
                        print(f"Reusing completed fold {iter}")
                        results = tuple(completed["metrics"][name] for name in _METRICS)
                        test_results["fit"].append(results)
                        if run is not None:
                            self._log_test_results(run, iter, "fit", results, checkpoint)
                        continue
                dataset.index_of_cv = iter
            dataset.update_train_val_test_keys()

            # get the loader of train val test
            print(cv_path)
            train_loader = self._get_data(dataset, flag = 'train', weighted_sampler = self.args.weighted_sampler )
            val_loader = self._get_data(dataset, flag = 'vali', weighted_sampler = self.args.weighted_sampler)
            test_loader   = self._get_data(dataset, flag = 'test', weighted_sampler = self.args.weighted_sampler)
            criterion = self._fold_cross_entropy(train_loader)

            os.makedirs(cv_path,exist_ok=True)
            skip_train = False
            skip_finetuning = False
            epoch_log_file_name = os.path.join(cv_path, "epoch_log.txt")

            if skip_train:
                print("================Skip the {} CV Experiment================".format(iter))
            else:

                if os.path.exists(epoch_log_file_name):
                    os.remove(epoch_log_file_name)


                epoch_log = open(epoch_log_file_name, "a")
                score_log = open(score_log_file_name, "a")


                print("================ Build the model ================ ")	
                if self.args.mixup:
                     print(" Using Mixup Training")				
                self.model  = self.build_model().to(self.device)





                model_optim = self._select_optimizer()
                self._fit(
                    self.model, train_loader, val_loader, criterion, model_optim,
                    cv_path, epoch_log, self.args.early_stop_patience,
                    regularize=self.args.wavelet_filtering and self.args.wavelet_filtering_regularization,
                    run=run, scope=f"cv_{iter}/fit",
                )

                # rename the best_vali to final_best_vali
                checkpoint = os.path.join(cv_path, "final_best_vali.pth")
                os.rename(os.path.join(cv_path, "best_vali.pth"), checkpoint)

                print("Loading the best validation model!")
                self.model.load_state_dict(torch.load(checkpoint))
                results = self.validation(self.model, test_loader, criterion, iter + 1)
                _, test_acc, test_f_w, test_f_macro, _ = results
                test_results["fit"].append(results)
                if manuscript and not self.args.wavelet_filtering_finetuning:
                    _write_json(fold_record, {
                        "resume_key": resume_key,
                        "metrics": dict(zip(_METRICS, map(float, results))),
                    })
                if run is not None:
                    self._log_test_results(run, iter, "fit", results, checkpoint)
                print("Final Test Performance : Test Accuracy: {0:.7f}  Test weighted F1: {1:.7f}  Test macro F1 {2:.7f} ".format (test_acc, test_f_w, test_f_macro))
                epoch_log.write("Final Test Performance : Test weighted F1: {0:.7f}  Test macro F1 {1:.7f}\n\n\n\n\n\n\n\n".format(test_f_w, test_f_macro))
                epoch_log.flush()

                score_log.write("Test weighted F1: {0:.7f}  Test macro F1 {1:.7f}\n".format(test_f_w, test_f_macro))
                score_log.flush()

                epoch_log.close()
                score_log.close()

            # ------------------------------ code for  regularization and fine tuning -----------------------------------------------------------------

            if self.args.wavelet_filtering_finetuning:
                finetuned_score_log_file_name = os.path.join(self.path, "finetuned_score.txt")
                if skip_finetuning:
                    print("================Skip the {} CV Experiment Fine Tuning================".format(iter))
                else:
                    # thre_index : selected number
                    epoch_log = open(epoch_log_file_name, "a")
                    epoch_log.write("----------------------------------------------------------------------------------------\n")
                    epoch_log.write("--------------------------------------Fine Tuning-----------------------------------------\n")
                    epoch_log.write("----------------------------------------------------------------------------------------\n")

                    self.model  = self.build_model().to(self.device)
                    self.model.load_state_dict(torch.load(cv_path+'/'+'final_best_vali.pth'))

                    finetuned_score_log = open(finetuned_score_log_file_name, "a")

                    thre_index             = int(self.args.f_in * self.args.wavelet_filtering_finetuning_percent)-1
                    gamma_weight           = self.model.gamma.squeeze().abs().clone()
                    sorted_gamma_weight, i = torch.sort(gamma_weight,descending=True)
                    threshold              = sorted_gamma_weight[thre_index]
                    mask                   = gamma_weight.data.gt(threshold).float().to(self.device)
                    idx0                   = np.squeeze(np.argwhere(np.asarray(mask.cpu().numpy())))
                    # build the new model
                    new_model              = model_builder(self.args, input_f_channel = thre_index).to(self.device)

                    print("------------Fine Tuning  : ", self.args.f_in-thre_index,"  will be pruned   -----------------------------------------")
                    print("old model Parameter :", self.model_size)
                    print("pruned model Parameter :", np.sum([para.numel() for para in new_model.parameters()]))
                    print("----------------------------------------------------------------------------------------")
                    # copy the weights
                    flag_channel_selection = False
                    for n,p in new_model.named_parameters():
                        if "wavelet_conv" in n:
                            p.data = self.model.state_dict()[n].data[idx0.tolist(), :,:,:].clone()
                        elif n == "gamma":
                            flag_channel_selection = True
                            p.data = self.model.state_dict()[n].data[:, idx0.tolist(),:,:].clone()
                        elif flag_channel_selection and "conv" in n:
                            p.data = self.model.state_dict()[n].data[:, idx0.tolist(),:,:].clone()
                            flag_channel_selection = False
                        else:
                            p.data = self.model.state_dict()[n].data.clone()

                    model_optim = optim.Adam(new_model.parameters(), lr=0.0001)
                    self._fit(
                        new_model, train_loader, val_loader, criterion, model_optim,
                        cv_path, epoch_log, patience=15, prefix="Fine Tuning ",
                        run=run, scope=f"cv_{iter}/finetune",
                    )
                    # rename the best_vali to final_best_vali
                    checkpoint = os.path.join(cv_path, "final_finetuned_best_vali.pth")
                    os.rename(os.path.join(cv_path, "best_vali.pth"), checkpoint)

                    print("Loading the best finetuned validation model!")
                    new_model.load_state_dict(torch.load(checkpoint))
                    results = self.validation(new_model, test_loader, criterion)
                    _, test_acc, test_f_w, test_f_macro, _ = results
                    test_results["finetune"].append(results)
                    if run is not None:
                        self._log_test_results(run, iter, "finetune", results, checkpoint)
                    print("Fine Tuning Final Test Performance : Test Accuracy: {0:.7f}  Test weighted F1: {1:.7f}  Test macro F1 {2:.7f} ".format (test_acc, test_f_w, test_f_macro))
                    epoch_log.write("Final Test Performance : Test weighted F1: {0:.7f}  Test macro F1 {1:.7f}\n\n\n\n\n\n\n\n".format(test_f_w, test_f_macro))
                    epoch_log.flush()

                    finetuned_score_log.write("Test weighted F1: {0:.7f}  Test macro F1 {1:.7f}\n".format(test_f_w, test_f_macro))
                    finetuned_score_log.flush()

                    epoch_log.close()
                    finetuned_score_log.close()

        if manuscript:
            scores = [
                {"split": split.identifier, **dict(zip(_METRICS, map(float, metrics)))}
                for split, metrics in zip(dataset.splits, test_results["fit"], strict=True)
            ]
            _write_json(Path(self.args.to_save_path) / "replication_metrics.json", {
                **protocol, "folds": scores,
            })
            if not self.args.wavelet_filtering_finetuning:
                # Rewrite from ordered fold records so resuming cannot duplicate scores.
                with open(score_log_file_name, "w") as log:
                    for _, _, weighted, macro, _ in test_results["fit"]:
                        log.write(f"Test weighted F1: {weighted:.7f}  Test macro F1 {macro:.7f}\n")

        if run is not None:
            for phase, results in test_results.items():
                if results:
                    run.summary[f"{phase}/folds"] = len(results)
                    for name, values in zip(
                        ("loss", "accuracy", "f1_weighted", "f1_macro", "f1_micro"), zip(*results)
                    ):
                        run.summary[f"{phase}/test/{name}_mean"] = float(np.mean(values))
                        run.summary[f"{phase}/test/{name}_std"] = float(np.std(values))

    def _prediction_logits(self, model, inputs, auxiliary, selected_index=None):
        if "cross" in self.args.model_type:
            output = model(inputs.to(self.device), auxiliary.to(self.device))
        else:
            if selected_index is not None:
                inputs = inputs[:, selected_index.tolist(), :, :]
            output = model(inputs.to(self.device))
        return output[0] if self.args.output_attention else output

    @torch.no_grad()
    def prediction_test(self, fold=0):
        """Evaluate the selected fold's saved checkpoint on its held-out test data."""
        self.path = os.path.join(self.args.to_save_path, "logs", self.get_setting_name())
        dataset = self.dataset if self.dataset is not None else data_dict[self.args.data_name](self.args)
        if not 0 <= fold < dataset.num_of_cv:
            raise ValueError(f"Fold must be between 0 and {dataset.num_of_cv - 1}")
        if hasattr(dataset, "index_of_cv"):
            dataset.index_of_cv = fold
        dataset.update_train_val_test_keys()

        cv_path = Path(self.path) / f"cv_{fold}"
        model = self.build_model().to(self.device).eval()
        model.load_state_dict(torch.load(cv_path / "final_best_vali.pth", map_location=self.device))
        predictions, labels, embeddings = [], [], []
        if self.args.model_type == "mlphar_reference":
            layer = model.model.model.fft_embedding_block
        else:
            layer = getattr(model.model, "model_embeding", None)
        hook = None
        if layer is not None:
            hook = layer.register_forward_hook(lambda _, inputs, output: embeddings.append(output.cpu()))
        try:
            for inputs, auxiliary, targets in self._get_data(dataset, flag="test"):
                logits = self._prediction_logits(model, inputs, auxiliary)
                predictions.append(logits.argmax(dim=1).cpu())
                labels.append(targets.cpu())
        finally:
            if hook is not None:
                hook.remove()

        predictions, labels = torch.cat(predictions), torch.cat(labels)
        torch.save(predictions, cv_path / "predicts.pt")
        torch.save(labels, cv_path / "trues.pt")
        if embeddings:
            torch.save(torch.cat(embeddings), cv_path / "latents.pt")
        return predictions, labels

    @torch.no_grad()
    def validation(self, model, data_loader, criterion, index_of_cv=None, selected_index=None):
        was_training = model.training
        model.eval()
        loss_sum, loss_weight = 0.0, 0
        predictions, labels = [], []
        try:
            for inputs, auxiliary, targets in data_loader:
                targets = targets.long().to(self.device)
                logits = self._prediction_logits(model, inputs, auxiliary, selected_index)
                loss = criterion(logits, targets)
                predicted = logits.argmax(dim=1)
                count = targets.numel()
                if isinstance(criterion, nn.CrossEntropyLoss):
                    valid = targets != criterion.ignore_index
                    targets, predicted = targets[valid], predicted[valid]
                    count = targets.numel()
                    if criterion.weight is not None and count:
                        count = criterion.weight[targets].sum().item()
                if count:
                    reduction = getattr(criterion, "reduction", "mean")
                    contribution = loss.sum().item() if loss.ndim or reduction == "sum" else loss.item() * count
                    loss_sum += contribution
                    loss_weight += count
                predictions.append(predicted.cpu())
                labels.append(targets.cpu())
        finally:
            model.train(was_training)

        if not loss_weight:
            raise ValueError("Evaluation loader has no samples contributing to the loss")
        predictions, labels = torch.cat(predictions).numpy(), torch.cat(labels).numpy()
        classes = range(self.args.num_classes) if getattr(self.args, "manuscript_profile", None) else None
        scores = [f1_score(labels, predictions, labels=classes, average=average, zero_division=0)
                  for average in ("weighted", "macro", "micro")]
        if index_of_cv:
            matrix = confusion_matrix(labels, predictions, labels=classes)
            fig, ax = plt.subplots()
            try:
                sns.heatmap(matrix, annot=True, ax=ax)
                fig.savefig(Path(self.path) / f"cv_{index_of_cv - 1}" / "confusion_matrix.png")
            finally:
                plt.close(fig)
        return loss_sum / loss_weight, accuracy_score(labels, predictions), *scores
