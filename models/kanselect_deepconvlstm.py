import torch
import torch.nn as nn
import torch.nn.functional as F

from models.convkan import KANConv2D




class feature_layer(nn.Module):

    def __init__(self,n_filter,filter_size=5,kan_type="kan",n_sensor=1):
        super(feature_layer,self).__init__()


        self.feature_layer = nn.Sequential(
            
            nn.Conv2d(n_filter,n_filter,(filter_size,1),(2,1)),
            nn.ReLU(),
            nn.BatchNorm2d(n_filter),

            nn.Conv2d(n_filter,n_filter,(filter_size,1),(1,1)),
            nn.ReLU(),
            nn.BatchNorm2d(n_filter),

            nn.Conv2d(n_filter,n_filter,(filter_size,1),(2,1)),
            nn.ReLU(),
            nn.BatchNorm2d(n_filter)

        )

        self.kanfeature_layer = []

        if kan_type == "conv":
            for _ in range(n_sensor):
                self.kanfeature_layer.append(
                    nn.Sequential(
                    nn.Conv2d(1,n_filter,kernel_size=(filter_size,1),stride=(1,1)), ## channelwise
                    nn.ReLU(),
                    nn.BatchNorm2d(n_filter),
                    )
                )
        else:
            for _ in range(n_sensor):
                self.kanfeature_layer.append(
                    nn.Sequential(
                    KANConv2D(1,n_filter,kernel_size=(filter_size,1),stride=(1,1),kan_type=kan_type), 
                    nn.BatchNorm2d(n_filter),
                    
                    )
                )

        self.kanfeature_layer = nn.ModuleList(self.kanfeature_layer)

    def forward(self, x):

        out_list = []

        for i, layer in enumerate(self.kanfeature_layer):
            out_list.append(layer(x[:,:,:,3*i:3*(i+1)]))
        x_kan = torch.cat(out_list, dim=3)
        x = self.feature_layer(x_kan)
        return x
    




class WeightedConcatenation(nn.Module):
    def __init__(self, num_branches, feature_dim):
        super(WeightedConcatenation, self).__init__()
        self.weights = nn.Parameter(torch.ones(num_branches))
        self.feature_dim = feature_dim

    def forward(self, branch_outputs):
        # Normalize weights to sum to 1
        weights = F.softmax(self.weights, dim=0)
        # Apply weights to each branch output
        weighted_outputs = [weights[i] * branch_outputs[i] for i in range(len(branch_outputs))]
        # Concatenate along the feature dimension
        concatenated = torch.cat(weighted_outputs, dim=self.feature_dim)
        return concatenated



class KanSelectDeepConvLSTM(nn.Module):
    def __init__(self, 
                input_shape ,
                number_class , 
                filter_num,
                feature_extraction_type  = "conv",
                 ):

        """
        DeepConvLSTM model based on architecture suggested by Ordonez and Roggen (https://www.mdpi.com/1424-8220/16/1/115)
        
        """
        super(KanSelectDeepConvLSTM, self).__init__()


        self.nb_channels = input_shape[3]
        self.nb_classes = number_class
        self.nb_filters = filter_num*7
        self.nb_units_lstm = 128
        self.drop_prob = 0.5
        self.nb_layers_lstm = 1
        self.sensor_num = self.nb_channels // 3


        if feature_extraction_type  == "conv":
            self.feature_layer1 = feature_layer(filter_num,kan_type="conv",n_sensor=self.sensor_num)
            self.feature_layer2 = feature_layer(filter_num,kan_type="conv",n_sensor=self.sensor_num)
            self.feature_layer3 = feature_layer(filter_num,kan_type="conv",n_sensor=self.sensor_num)
            self.feature_layer4 = feature_layer(filter_num,kan_type="conv",n_sensor=self.sensor_num)
            self.feature_layer5 = feature_layer(filter_num,kan_type="conv",n_sensor=self.sensor_num)
            self.feature_layer6 = feature_layer(filter_num,kan_type="conv",n_sensor=self.sensor_num)
            self.feature_layer7 = feature_layer(filter_num,kan_type="conv",n_sensor=self.sensor_num)
        else:
            self.feature_layer1 = feature_layer(filter_num,kan_type="conv",n_sensor=self.sensor_num)
            self.feature_layer2 = feature_layer(filter_num,kan_type="kan",n_sensor=self.sensor_num)
            self.feature_layer3 = feature_layer(filter_num,kan_type="efficientkan",n_sensor=self.sensor_num)
            self.feature_layer4 = feature_layer(filter_num,kan_type="fastkan",n_sensor=self.sensor_num)
            self.feature_layer5 = feature_layer(filter_num,kan_type="fourierkan",n_sensor=self.sensor_num)
            self.feature_layer6 = feature_layer(filter_num,kan_type="wavkan",n_sensor=self.sensor_num)
            self.feature_layer7 = feature_layer(filter_num,kan_type="larctankan",n_sensor=self.sensor_num)
        self.weighted_concat = WeightedConcatenation(num_branches=7, feature_dim=1)
        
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

    def forward(self, x):
        # reshape data for convolutions
        # B,L,C = x.shape
        # x = x.view(B, 1, L, C)
        x1 = self.feature_layer1(x) 
        x2 = self.feature_layer2(x) 
        x3 = self.feature_layer3(x) 
        x4 = self.feature_layer4(x) 
        x5 = self.feature_layer5(x) 
        x6 = self.feature_layer6(x) 
        x7 = self.feature_layer7(x) 
        x = self.weighted_concat([x1, x2, x3, x4,x5,x6,x7])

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