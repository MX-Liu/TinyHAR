import torch
import torch.nn as nn
import torch.nn.functional as F

from einops import rearrange, repeat
from einops.layers.torch import Rearrange
import numpy as np
from models.convkan import ConvKAN,feature_extractor
from models.MLPHAR import linearkan
from models.TinyHAR import (
    SelfAttention_interaction,
    PreNorm,
    FeedForward,
    Attention,
    Transformer_interaction,
    seperate_FC_interaction,
    FilterWeighted_Aggregation,
    NaiveWeighted_Aggregation,
    Weighted_Aggregation,
    FC,
    seperate_FC_channel_first,
    seperate_FC_filter_first,
    seperate_FC_filter_first_v2,
    FC_Weighted_Aggregation,
    temporal_GRU,
    temporal_LSTM,
    temporal_conv_1d,
    Temporal_Weighted_Aggregation,
)


class Identity(nn.Module):
    def __init__(self, sensor_channel=0, filter_num=0):
        super(Identity, self).__init__()

    def forward(self, x):
        return x


crosschannel_interaction = {"attn":SelfAttention_interaction,
                            "transformer": Transformer_interaction,
                            "identity": Identity,
                            "FCinter" : seperate_FC_interaction}


crosschannel_aggregation = {"filter": FilterWeighted_Aggregation,
                            "naive" : NaiveWeighted_Aggregation,
                            "FCnaive":FC_Weighted_Aggregation,
                            "naive2": Weighted_Aggregation,
                            "FC" : FC,
                            "SFCF" : seperate_FC_filter_first,
                            "SFCF2": seperate_FC_filter_first_v2,
                            "SFCC" : seperate_FC_channel_first}


temporal_interaction = {"gru": temporal_GRU,
                        "lstm": temporal_LSTM,
                        "attn"   :SelfAttention_interaction,
                        "transformer": Transformer_interaction,
                        "identity" : Identity,
                        "conv"      : temporal_conv_1d}


temmporal_aggregation = {"filter": FilterWeighted_Aggregation,
                         "naive" : NaiveWeighted_Aggregation,
                         "tnaive" : Temporal_Weighted_Aggregation,
                         "FC" : FC,
                         "identiry":Identity}


class KanBoost_Model(nn.Module):
    def __init__(
        self,
        input_shape ,
        number_class , 

        filter_num,

        feature_extraction_type        = "conv",
        torken_type                    = "identity",
        grid                           = 3,
        cross_channel_interaction_type = "attn",    # attn  transformer  identity
        cross_channel_aggregation_type = "filter",  # filter  naive  FC
        temporal_info_interaction_type = "gru",     # gru  lstm  attn  transformer  identity
        temporal_info_aggregation_type = "FC",      # naive  filter  FC 
        classifier_type              = "linear",      # naive  filter  FC
        dropout = 0.1,

        activation = "ReLU",

    ):
        super(KanBoost_Model, self).__init__()
        
        self.cross_channel_interaction_type = cross_channel_interaction_type
        self.cross_channel_aggregation_type = cross_channel_aggregation_type
        self.temporal_info_interaction_type = temporal_info_interaction_type
        self.temporal_info_aggregation_type = temporal_info_aggregation_type


        """
        PART 1 , ============= Channel wise Feature Extraction =============================        
        输入的格式为  Batch, filter_num, length, Sensor_channel        
        输出格式为为  Batch, filter_num, downsampling_length, Sensor_channel
        """

        # self.feature_layer = feature_extractor(filter_num//2,kan_type=feature_extraction_type)
        self.nb_channels = input_shape[3]
        self.sensor_num = self.nb_channels // 3
        self.feature_layer = feature_extractor(filter_num//2,kan_type=feature_extraction_type,n_sensor=self.sensor_num)
        
        
        # 这是给最后时间维度 vectorize的时候用的
        downsampling_length = self.get_the_shape(input_shape)        
        

        """
        PART2 , ================ Cross Channel interaction  =================================
        这里可供选择的  attn   transformer  itentity
        输出格式为  Batch, filter_num, downsampling_length, Sensor_channel
        
        """

        self.channel_interaction = crosschannel_interaction[cross_channel_interaction_type](input_shape[3], filter_num)
        # 这里还是 B F C L  需要permute++++++++++++++


        """
        PART3 , =============== Cross Channel Fusion  ====================================
        这里可供选择的  filter   naive  FC

        输出格式为  Batch, downsampling_length, filter_num
        """
        if cross_channel_aggregation_type == "FC":
            # 这里需要reshape为 B L C*F++++++++++++++
            self.channel_fusion = crosschannel_aggregation[cross_channel_aggregation_type](input_shape[3]*filter_num,2*filter_num)
        elif cross_channel_aggregation_type in ["SFCC", "SFCF"]:
            self.channel_fusion = crosschannel_aggregation[cross_channel_aggregation_type](input_shape[3],           2*filter_num)
        else:
            # 这里需要沿着时间轴走
            self.channel_fusion = crosschannel_aggregation[cross_channel_aggregation_type](input_shape[3],           2*filter_num)
            # --> B F L
            # 需要reshape++++++++++++++++++++++++++++++

            
        # BLF
        self.activation = nn.ReLU() 


        """
        PART4  , ============= Temporal information Extraction =========================
        这里可供选择的  gru lstm attn transformer   identity

        输出格式为  Batch, downsampling_length, filter_num
        """
        
        # ++++++++++++ 这里需要讨论
        self.temporal_interaction = temporal_interaction[temporal_info_interaction_type](input_shape[3],           2*filter_num)
        
        
        """
        PART 5 , =================== Temporal information Aggregation ================


        输出格式为  Batch, downsampling_length, filter_num
        """        

        self.dropout = nn.Dropout(dropout)
        
        if temporal_info_aggregation_type == "FC":
            self.flatten = nn.Flatten()
            self.temporal_fusion = temmporal_aggregation[temporal_info_aggregation_type](downsampling_length*2*filter_num,2*filter_num)
        else:
            self.temporal_fusion = temmporal_aggregation[temporal_info_aggregation_type](input_shape[3],           2*filter_num)
            
        #--> B F

        # PART 6 , ==================== Prediction ==============================
        if classifier_type == "linear":
            self.prediction = nn.Linear(2*filter_num ,number_class)
        else:
            self.prediction = linearkan(2*filter_num ,number_class,kan_type=classifier_type)

    def get_the_shape(self, input_shape):
        x = torch.rand(input_shape)

        x = self.feature_layer(x)    
  
        return x.shape[2]


    def forward(self, x):
        # B F L C   
        

        x = self.feature_layer(x)
        x = x.permute(0,3,2,1) 
        # ------->  B x C x L* x F*       


        """ =============== cross channel interaction ==============="""
        x = torch.cat(
            [self.channel_interaction(x[:, :, t, :]).unsqueeze(3) for t in range(x.shape[2])],
            dim=-1,
        )
        # ------->  B x C x F* x L* 
        
        x = self.dropout(x)

        """=============== cross channel fusion ==============="""
        
        if self.cross_channel_aggregation_type == "FC":

            x = x.permute(0, 3, 1, 2)
            x = x.reshape(x.shape[0], x.shape[1], -1)
            x = self.activation(self.channel_fusion(x))
        elif self.cross_channel_aggregation_type in ["SFCC","SFCF","SFCF2"]:
            x = x.permute(0,3,1,2)
            x = self.activation(self.channel_fusion(x)) 
        else:
            x = torch.cat(
                [self.channel_fusion(x[:, :, :, t]).unsqueeze(2) for t in range(x.shape[3])],
                dim=-1,
            )
            x = x.permute(0,2,1)
            x = self.activation(x)
        # ------->  B x L* x F*
            
        
        """cross temporal interaction """
        x = self.temporal_interaction(x)


        """cross temporal fusion """
        if self.temporal_info_aggregation_type == "FC":
            x = self.flatten(x)
            x = self.activation(self.temporal_fusion(x)) # B L C
        else:
            x = self.temporal_fusion(x)
        
        
        y = self.prediction(x)
        return y

    def number_of_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


