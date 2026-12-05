import os
import pickle

import numpy as np
import torch
from torch.utils.data import Dataset

from .dataloader_RECGYM_har import RECGYM_HAR_DATA
from .dataloader_RW_har import REAL_WORLD_HAR_DATA
from .dataloader_emg_har import emg_DATA
from .dataloader_imp_har import imp_DATA
from .dataloader_mitbih_har import MITBIH_HAR_DATA


data_dict = {
    "rw": REAL_WORLD_HAR_DATA,
    "recgym": RECGYM_HAR_DATA,
    "emg": emg_DATA,
    "mitbih": MITBIH_HAR_DATA,
    "imp": imp_DATA,
}


def resolve_dataset_source(name, source="auto"):
    if source == "auto":
        return "legacy" if name in data_dict else "whar"
    if source == "legacy" and name not in data_dict:
        raise ValueError(f"{name!r} has no legacy loader. Use --dataset-source whar or auto.")
    return source


class data_set(Dataset):
    def __init__(self, args, dataset, flag):
        """
        args : a dict , In addition to the parameters for building the model, the parameters for reading the data are also in here
        dataset : It should be implmented dataset object, it contarins train_x, train_y, vali_x,vali_y,test_x,test_y
        flag : (str) "train","test","vali"
        """
        self.args = args
        self.flag = flag
        self.load_all = args.load_all
        self.data_x = dataset.normalized_data_x
        self.data_y = dataset.data_y
        if flag in ["train","vali"] or self.args.exp_mode in ["SOCV","FOCV"]:
            #print("get train_slidingwindows ")
            self.slidingwindows = dataset.train_slidingwindows
        else:
            #print("get test_slidingwindows ")
            self.slidingwindows = dataset.test_slidingwindows
        self.act_weights = dataset.act_weights

        if self.args.representation_type in ["freq","time_freq"]:
            if flag in  ["train","vali"]:
                self.freq_path      = dataset.train_freq_path
                self.freq_file_name = dataset.train_freq_file_name
                if self.load_all :
                    self.data_freq   = dataset.data_freq
            else:
                self.freq_path      = dataset.test_freq_path
                self.freq_file_name = dataset.test_freq_file_name
                self.load_all = False

        if self.flag == "train":
            # load train
            self.window_index =  dataset.train_window_index
            print("Train data number : ", len(self.window_index))


        elif self.flag == "vali":
            # load vali

            self.window_index =  dataset.vali_window_index
            print("Validation data number : ",  len(self.window_index))  


        else:
            # load test
            self.window_index = dataset.test_window_index
            print("Test data number : ", len(self.window_index))  
            
            
        all_labels = list(np.unique(dataset.data_y))
        to_drop = list(dataset.drop_activities)
        label = [item for item in all_labels if item not in to_drop]
        self.nb_classes = len(label)
        assert self.nb_classes==len(dataset.no_drop_activites)

        classes = dataset.no_drop_activites
        self.class_transform = {x: i for i, x in enumerate(classes)}
        self.class_back_transform = {i: x for i, x in enumerate(classes)}
        self.input_length = self.slidingwindows[0][2]-self.slidingwindows[0][1]
        self.channel_in = self.data_x.shape[1]-2


        #if self.args.wavelet_filtering:
        #    SelectedWavelet = PrepareWavelets(K=self.args.number_wavelet_filtering, length=self.args.windowsize)
        #    self.ScaledFilter = FiltersExtention(SelectedWavelet)
        #    if self.args.windowsize%2==1:
        #        self.Filter_ReplicationPad1d = torch.nn.ReplicationPad1d(int((self.args.windowsize-1)/2))
        #    else:
        #        self.Filter_ReplicationPad1d = torch.nn.ReplicationPad1d(int(self.args.windowsize/2))

        if self.flag == "train":
            print("The number of classes is : ", self.nb_classes)
            print("The input_length  is : ", self.input_length)
            print("The channel_in is : ", self.channel_in)


    def __getitem__(self, index):
        index = self.window_index[index]
        _, start, end = self.slidingwindows[index]
        label = self.class_transform[self.data_y.iloc[start:end].mode().loc[0]]
        representation = self.args.representation_type

        if representation != "freq":
            sensor_data = self.data_x.iloc[start:end, 1:-1]
            if self.args.sample_wise == True:
                sensor_data = sensor_data.apply(
                    lambda x: (x - np.mean(x)) / (np.max(x) - np.min(x))
                )
            sample_time = sensor_data.to_numpy()
            if representation == "time":
                return torch.from_numpy(sample_time[None, ...]).to(torch.float32), label, label

        filename = self.freq_file_name[index]
        if self.load_all:
            sample_freq = self.data_freq[filename]
        else:
            with open(os.path.join(self.freq_path, f"{filename}.pickle"), "rb") as handle:
                sample_freq = pickle.load(handle)

        if representation == "freq":
            return sample_freq, label, label
        return sample_time, sample_freq, label

    def __len__(self):
        return len(self.window_index)

