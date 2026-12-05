import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch import optim
import os
import numpy as np
import time
from dataloaders import data_dict,data_set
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
import os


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
        if model_type == "mlphar":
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
                losses.append(loss.item())
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            timing = f"{prefix}Epoch: {epoch} cost time: {time.time() - epoch_start}"
            print(timing)
            epoch_log.write(timing + "\n")
            train_loss = np.average(losses)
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
            adapt_learning_rate(optimizer, val_loss)

    def train(self):
        setting = self.get_setting_name()
        if not getattr(self.args, "wandb", False):
            return self._train(setting)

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
            name=setting,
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
        names = ("loss", "accuracy", "f1_weighted", "f1_macro", "f1_micro")
        run.log({f"{scope}/{name}": float(value) for name, value in zip(names, results)})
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
	
            dataset.update_train_val_test_keys()

            cv_path = os.path.join(self.path,"cv_{}".format(iter))
            # get the loader of train val test
            print(cv_path)
            train_loader = self._get_data(dataset, flag = 'train', weighted_sampler = self.args.weighted_sampler )
            val_loader = self._get_data(dataset, flag = 'vali', weighted_sampler = self.args.weighted_sampler)
            test_loader   = self._get_data(dataset, flag = 'test', weighted_sampler = self.args.weighted_sampler)
            #class_weights=torch.tensor(dataset.act_weights,dtype=torch.double).to(self.device)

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
                criterion = nn.CrossEntropyLoss().to(self.device)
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
                    criterion = nn.CrossEntropyLoss().to(self.device)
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

        if getattr(self.args, "manuscript_profile", None):
            import json

            names = ("loss", "accuracy", "f1_weighted", "f1_macro", "f1_micro")
            scores = [
                {"split": split.identifier, **dict(zip(names, map(float, metrics)))}
                for split, metrics in zip(dataset.splits, test_results["fit"])
            ]
            protocol = {
                "channels": self.args.whar_channels,
                "classes": self.args.whar_activity_names,
                "sampling_hz": self.args.sampling_freq,
                "window_samples": self.args.windowsize,
                "evaluation": dataset.exp_mode,
                "folds": scores,
            }
            with open(os.path.join(self.args.to_save_path, "replication_metrics.json"), "w") as file:
                json.dump(protocol, file, indent=2)
                file.write("\n")

        if run is not None:
            for phase, results in test_results.items():
                if results:
                    run.summary[f"{phase}/folds"] = len(results)
                    for name, values in zip(
                        ("loss", "accuracy", "f1_weighted", "f1_macro", "f1_micro"), zip(*results)
                    ):
                        run.summary[f"{phase}/test/{name}_mean"] = float(np.mean(values))
                        run.summary[f"{phase}/test/{name}_std"] = float(np.std(values))

    def prediction_test(self):
        # assert self.args.exp_mode == "Given"
        model = self.build_model().to(self.device)
        setting = self.get_setting_name()
        print("Setting name is : ", setting)
        path = os.path.join(self.args.to_save_path,'logs/'+setting)
        self.path = path
        # model.load_state_dict(torch.load(os.path.join(self.path,'cv_0/final_best_vali.pth')))
        model.load_state_dict(
        torch.load(
            os.path.join(self.path, 'cv_7/final_best_vali.pth'),
            map_location=torch.device('cpu')
        )
        )
        model.eval()
        dataset = self.dataset if self.dataset is not None else data_dict[self.args.data_name](self.args)
        dataset.update_train_val_test_keys()
        test_loader   = self._get_data(dataset, flag = 'vali')
        preds = []
        trues = []
        # List to collect latents
        latents = []
        

        # Define a hook on the embedding (or whichever) layer:
        # Adjust 'model.model.model_embeding' to point at your actual embedding layer.
        

        for i, (batch_x1,batch_x2,batch_y) in enumerate(test_loader):
            if "cross" in self.args.model_type:
                batch_x1 = batch_x1.to(self.device)
                batch_x2 = batch_x2.to(self.device)
                batch_y = batch_y.long().to(self.device)
                # model prediction
                if self.args.output_attention:
                    outputs = self.model(batch_x1,batch_x2)[0]
                else:
                    outputs = self.model(batch_x1,batch_x2)
            else:
                batch_x1 = batch_x1.to(self.device)
                batch_y = batch_y.long().to(self.device)

                # model prediction
                if self.args.output_attention:
                    outputs = self.model(batch_x1)[0]
                else:
                    # print(self.model.model.model_embeding(batch_x1).size())
                    # exit()
                    outputs = self.model(batch_x1)

                    latents.append(self.model.model.model_embeding(batch_x1).detach().cpu())
                    trues.append(batch_y.detach().cpu())

            # preds.extend(list(np.argmax(outputs.detach().cpu().numpy(),axis=1)))
            preds.append(torch.from_numpy(np.argmax(outputs.detach().cpu().numpy(),axis=1)))
        # trues.extend(list(batch_y.detach().cpu().numpy())) 
        # trues.extend(list(batch_y.detach().cpu())) 

            # Concatenate & save latents
        print(batch_y)
        latents_tensor = torch.cat(latents, dim=0)  # shape: [N, latent_dim]
        trues_tensor = torch.cat(trues, dim=0)
        predicts_tensor = torch.cat(preds, dim=0)
        print(path)
        torch.save(latents_tensor, os.path.join(path, 'cv_1', 'latents.pt'))
        torch.save(trues_tensor, os.path.join(path, 'cv_1', 'trues.pt'))
        torch.save(predicts_tensor, os.path.join(path, 'cv_1', 'predicts.pt'))
        print(f"Saved latent representations to {os.path.join(path, 'cv_5', 'latents.pt')}")
        print("================= Prediction Finished ===================")
        print("accuracy_score: ", accuracy_score(predicts_tensor, trues_tensor))
        exit()
            
		
        acc = accuracy_score(preds,trues)
        f_w = f1_score(trues, preds, average='weighted')
        f_macro = f1_score(trues, preds, average='macro')
        f_micro = f1_score(trues, preds, average='micro')
        print("Test Performance : Test Accuracy: {0:.3f}  Test weighted F1: {1:.3f}  Test macro F1 {2:.3f} ".format (acc, f_w, f_macro))
        return preds,trues



    def validation(self, model, data_loader, criterion, index_of_cv=None, selected_index = None):
        model.eval()
        total_loss = []
        preds = []
        trues = []
        with torch.no_grad():
            for i, (batch_x1,batch_x2,batch_y) in enumerate(data_loader):

                if "cross" in self.args.model_type:
                    batch_x1 = batch_x1.to(self.device)
                    batch_x2 = batch_x2.to(self.device)
                    batch_y = batch_y.long().to(self.device)
                    # model prediction
                    if self.args.output_attention:
                        outputs = model(batch_x1,batch_x2)[0]
                    else:
                        outputs = model(batch_x1,batch_x2)
                else:
                    if selected_index is None:
                        batch_x1 = batch_x1.to(self.device)
                    else:
                        batch_x1 = batch_x1[:, selected_index.tolist(),:,:].to(self.device)
                    batch_y = batch_y.long().to(self.device)

                    # model prediction
                    if self.args.output_attention:
                        outputs = model(batch_x1)[0]
                    else:
                        outputs = model(batch_x1)


                pred = outputs.detach()#.cpu()
                true = batch_y.detach()#.cpu()

                loss = criterion(pred, true) 
                total_loss.append(loss.cpu())
				
                preds.extend(list(np.argmax(outputs.detach().cpu().numpy(),axis=1)))
                trues.extend(list(batch_y.detach().cpu().numpy()))   
				
        total_loss = np.average(total_loss)
        acc = accuracy_score(preds,trues)
        #f_1 = f1_score(trues, preds)
        f_w = f1_score(trues, preds, average='weighted')
        f_macro = f1_score(trues, preds, average='macro')
        f_micro = f1_score(trues, preds, average='micro')
        if index_of_cv:
            cf_matrix = confusion_matrix(trues, preds)
            #with open("{}.npy".format(index_of_cv), 'wb') as f:
            #    np.save(f, cf_matrix)
            plt.figure()
            sns.heatmap(cf_matrix, annot=True)
            #plt.savefig("{}.png".format(index_of_cv))
        model.train()

        return total_loss,  acc, f_w,  f_macro, f_micro#, f_1


