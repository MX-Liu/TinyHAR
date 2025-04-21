import torch
import torch.nn as nn
import torch.nn.functional as F

from models.convkan import feature_extractor
from models.MLPHAR import linearkan

class KanBoostDeepConvLSTM(nn.Module):
    def __init__(self, 
                input_shape ,
                number_class , 
                filter_num,
                feature_extraction_type  = "conv",
                classifier_type          = "linear"
                 ):

        """
        DeepConvLSTM model based on architecture suggested by Ordonez and Roggen (https://www.mdpi.com/1424-8220/16/1/115)
        
        """
        super(KanBoostDeepConvLSTM, self).__init__()


        self.nb_channels = input_shape[3]
        self.nb_classes = number_class
        self.nb_filters = filter_num
        self.nb_units_lstm = 128
        self.drop_prob = 0.5
        self.nb_layers_lstm = 1
        self.sensor_num = self.nb_channels // 3
        self.feature_layer = feature_extractor(filter_num//2,kan_type=feature_extraction_type,n_sensor=self.sensor_num)
        
        # define lstm layers
        self.lstm_layers = []
        for i in range(self.nb_layers_lstm):
            if i == 0:
                self.lstm_layers.append(nn.LSTM(self.nb_channels * self.nb_filters, self.nb_units_lstm, batch_first =True))
            else:
                self.lstm_layers.append(nn.LSTM(self.nb_units_lstm, self.nb_units_lstm, batch_first =True))
        self.lstm_layers = nn.ModuleList(self.lstm_layers)
        
        # define dropout layer
        self.dropout = nn.Dropout(self.drop_prob)
        # define classifier
        self.fc = nn.Linear(self.nb_units_lstm, self.nb_classes)

        if classifier_type == "linear":
            self.fc = nn.Linear(self.nb_units_lstm, self.nb_classes)
        else:
            self.fc = linearkan(self.nb_units_lstm, self.nb_classes,kan_type=classifier_type)


    def forward(self, x):
        # reshape data for convolutions
        # B,L,C = x.shape
        # x = x.view(B, 1, L, C)
        x = self.feature_layer(x)


        final_seq_len = x.shape[2]

        # permute dimensions and reshape for LSTM
        x = x.permute(0, 2, 1, 3)
        x = x.reshape(-1, final_seq_len, self.nb_filters * self.nb_channels)

        x = self.dropout(x)
        

        for lstm_layer in self.lstm_layers:
            x, _ = lstm_layer(x)
            

        x = x[:, -1, :]
    
        x = self.fc(x)


        return x

    def number_of_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)