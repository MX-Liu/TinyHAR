import torch
import torch.nn as nn
import torch.nn.functional as F
from models.convkan import feature_extractor
from models.MLPHAR import linearkan


class KanBoostMCNN(nn.Module):
    def __init__(self, 
                input_shape ,
                number_class , 
                filter_num,
                feature_extraction_type  = "conv",
                classifier_type          = "linear"
                 ):
        
        super(KanBoostMCNN, self).__init__()

        self.nb_channels = input_shape[3]
        self.nb_classes = number_class
        self.nb_filters = filter_num
        # self.feature_layer = feature_extractor(filter_num//2,kan_type=feature_extraction_type)
        self.sensor_num = self.nb_channels // 3
        self.feature_layer = feature_extractor(filter_num//2,kan_type=feature_extraction_type,n_sensor=self.sensor_num)

        
        shape = self.get_the_shape(input_shape)
        final_length  = shape[2]
        # B F L* C
        self.drop_prob = 0.25

        # define dropout layer
        self.dropout = nn.Dropout(self.drop_prob)
        
        # Sensor Fusion
        self.activation = nn.ReLU() 
        self.fc_sensor_fusion = nn.Linear(self.nb_filters*self.nb_channels ,2*self.nb_filters)
        
        # Temporal Fusion   
        self.flatten = nn.Flatten()
        self.fc_temporal_fusion = nn.Linear(2*self.nb_filters*final_length ,self.nb_filters*2)
        
        # define classifier
        self.fc_prediction = nn.Linear(self.nb_filters*2, self.nb_classes)

        if classifier_type == "linear":
            self.prediction = nn.Linear(self.nb_filters*2, self.nb_classes)
        else:
            self.prediction = linearkan(self.nb_filters*2, self.nb_classes,kan_type=classifier_type)



    def get_the_shape(self, input_shape):
        x = torch.rand(input_shape)
        x = self.feature_layer(x)
        return x.shape

    def forward(self, x):

        x = self.feature_layer(x)    
        x = x.permute(0, 2, 1, 3)
        # B L*  F C

        x = x.reshape(x.shape[0], x.shape[1], self.nb_filters * self.nb_channels)
        x = self.dropout(x)
        # B L*  F*C

        x = self.activation(self.fc_sensor_fusion(x)) 
        # B L*  2*C

        x = self.flatten(x)
        x = self.activation(self.fc_temporal_fusion(x)) # B L C
        out = self.fc_prediction(x)    
        return out

    def number_of_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
        