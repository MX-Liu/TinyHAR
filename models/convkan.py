
from models.kan import EfficientKANLinear,NaiveFourierKANLayer,KANLinear
import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings
from models.kan import *


class ConvKAN(nn.Module):
    
    def __init__(self, 
                in_channels, 
                out_channels, 
                kernel_size= (5,5), 
                stride=1, 
                padding=(0,2), 
                grid_size=7,
                spline_order=5,
                scale_noise=0.1,
                scale_base=1.0,
                scale_spline=1.0,
                enable_standalone_scale_spline=True,
                base_activation=torch.nn.SiLU(),
                grid_eps=0.02,
                grid_range=[-1, 1],
                version= "efficientkan",
                ):
        super(ConvKAN, self).__init__()

        self.version = version
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        
        self.unfold = nn.Unfold(kernel_size, padding=padding, stride=stride)

        self.linear = None
        if self.version == "kan":
            print("linear kan is selected!")
            self.linear = KANLinear(
                in_features = in_channels * kernel_size[0] * kernel_size[1],
                out_features = out_channels,
                grid_size=grid_size,
                spline_order=spline_order,
                scale_noise=scale_noise,
                scale_base=scale_base,
                scale_spline=scale_spline,
                enable_standalone_scale_spline=enable_standalone_scale_spline,
                base_activation=base_activation,
                grid_eps=grid_eps,
                grid_range=grid_range,
                ) 


        elif self.version == "efficientkan":
            print("efficientkan kan is selected!")
            self.linear = EfficientKANLinear(
                in_features = in_channels * kernel_size[0] * kernel_size[1],
                out_features = out_channels,
                grid_size=grid_size,
                spline_order=spline_order,
                scale_noise=scale_noise,
                scale_base=scale_base,
                scale_spline=scale_spline,
                enable_standalone_scale_spline=enable_standalone_scale_spline,
                base_activation=base_activation,
                grid_eps=grid_eps,
                grid_range=grid_range,
                ) 
            warnings.warn('Warning: Efficient KAN implementation does not support the following parameters: [sp_trainable, sb_trainable, device]') 
        
        elif self.version == "linear":
            print("linear token is selected!")
            self.linear = nn.Linear(in_channels * kernel_size[0] * kernel_size[1],out_channels) 
           
        elif self.version == 'fourierkan':
            self.linear = NaiveFourierKANLayer(
                inputdim = in_channels * kernel_size[0] * kernel_size[1],
                outdim = out_channels,
                gridsize=grid_size,
                )

        

    def forward(self, x):  

        batch_size, in_channels, height, width = x.size()
        assert x.dim() == 4
        assert in_channels == self.in_channels
        
        patches = self.unfold(x)
        patches = patches.transpose(1, 2) 
        patches = patches.reshape(-1, in_channels * self.kernel_size[0] * self.kernel_size[1]) 
 
        out = self.linear(patches)
        out = out.view(batch_size, -1, out.size(-1))  

        # Calculate the height and width of the output.
        out_height = (height + 2*self.padding[0] - self.kernel_size[0]) // self.stride + 1
        out_width = (width + 2*self.padding[1] - self.kernel_size[1]) // self.stride + 1
        

        out = out.transpose(1, 2)
        out = out.view(batch_size, self.out_channels, out_height, out_width) 
        
        return out


class linearkan(torch.nn.Module):
    def __init__(self, ch_in, ch_out, kan_type):
        super(linearkan,self).__init__()

        self.ch_out = ch_out
        emb_dim = ch_out
        if kan_type == "kan":
            self.linear = KANLinear(ch_in,ch_out)
        
        elif kan_type == "lskan":
            self.linear = nn.Sequential(
                nn.Sigmoid(),
                KANLinear(in_features=ch_in,out_features=emb_dim,grid_size=10,spline_order=3),
                nn.Sigmoid(),
                KANLinear(in_features=emb_dim,out_features=emb_dim,grid_size=5,spline_order=2),
                nn.Sigmoid(),
                KANLinear(in_features=emb_dim,out_features=ch_out,grid_size=1,spline_order=1)
            )
        
        elif kan_type == "olskan":
            self.linear = nn.Sequential(
                nn.Sigmoid(),
                KANLinear(in_features=ch_in,out_features=emb_dim,grid_size=5,spline_order=3),
                nn.Sigmoid(),
                KANLinear(in_features=emb_dim,out_features=emb_dim,grid_size=5,spline_order=2),
                nn.Sigmoid(),
                KANLinear(in_features=emb_dim,out_features=ch_out,grid_size=5,spline_order=1)
            )
        elif kan_type == "oslkan":
            self.linear = nn.Sequential(
                nn.Sigmoid(),
                KANLinear(in_features=ch_in,out_features=emb_dim,grid_size=5,spline_order=1),
                nn.Sigmoid(),
                KANLinear(in_features=emb_dim,out_features=emb_dim,grid_size=5,spline_order=2),
                nn.Sigmoid(),
                KANLinear(in_features=emb_dim,out_features=ch_out,grid_size=5,spline_order=3)
            )

        elif kan_type == "slkan":
            self.linear = nn.Sequential(
                nn.Sigmoid(),
                KANLinear(in_features=ch_in,out_features=emb_dim,grid_size=1,spline_order=1),
                nn.Sigmoid(),
                KANLinear(in_features=emb_dim,out_features=emb_dim,grid_size=5,spline_order=2),
                nn.Sigmoid(),
                KANLinear(in_features=emb_dim,out_features=ch_out,grid_size=10,spline_order=3)
            )
        elif kan_type == "lkan":
            self.linear = nn.Sequential(
                nn.Sigmoid(),
                KANLinear(in_features=ch_in,out_features=emb_dim,grid_size=10,spline_order=3),
                nn.Sigmoid(),
                KANLinear(in_features=emb_dim,out_features=emb_dim,grid_size=10,spline_order=3),
                nn.Sigmoid(),
                KANLinear(in_features=emb_dim,out_features=ch_out,grid_size=10,spline_order=3)
            )
        
        elif kan_type == "mkan":
            self.linear = nn.Sequential(
                nn.Sigmoid(),
                KANLinear(in_features=ch_in,out_features=emb_dim,grid_size=5,spline_order=3),
                nn.Sigmoid(),
                KANLinear(in_features=emb_dim,out_features=emb_dim,grid_size=5,spline_order=3),
                nn.Sigmoid(),
                KANLinear(in_features=emb_dim,out_features=ch_out,grid_size=5,spline_order=3)
            )
        
        elif kan_type == "skan":
            self.linear = nn.Sequential(
                nn.Sigmoid(),
                KANLinear(in_features=ch_in,out_features=emb_dim,grid_size=1,spline_order=1),
                nn.Sigmoid(),
                KANLinear(in_features=emb_dim,out_features=emb_dim,grid_size=1,spline_order=1),
                nn.Sigmoid(),
                KANLinear(in_features=emb_dim,out_features=ch_out,grid_size=1,spline_order=1)
            )
        elif kan_type == "mlp":
            self.linear = nn.Sequential(
                nn.Linear(in_features=ch_in,out_features=emb_dim),
                nn.ReLU(),
                nn.Linear(in_features=emb_dim,out_features=emb_dim),
                nn.ReLU(),
                nn.Linear(in_features=emb_dim,out_features=ch_out)
            )
            
        elif kan_type == "efficientkan":
            self.linear = EfficientKANLinear(ch_in,ch_out,grid_size=10,spline_order=2)
        elif kan_type == "fastkan":
            self.linear = FastKANLayer(ch_in,ch_out)
        elif kan_type == "fourierkan":
            self.linear = NaiveFourierKANLayer(ch_in,ch_out,gridsize=5)
        elif kan_type == "wavkan":
            self.linear = WavKANLinear(ch_in,ch_out)
        elif kan_type == "larctankan":
            self.linear = SKANLinear(ch_in,ch_out,base_function=larctan)
        elif kan_type == "identity":
            self.linear = nn.Identity()
        else:
            assert False, "please select the right kan type"

    def forward(self, x):

        if x.dim() == 2:
            out = self.linear(x)

        elif x.dim() == 3:
            b,e,_ = x.shape
            out = torch.empty(b,e,self.ch_out).to(x.device)
            for i in range(e):
                out[:,i,:] = self.linear(x[:,i,:])
        elif x.dim() == 4:
            b,e1,e2,_ = x.shape
            out = torch.empty(b,e1,e2,self.ch_out).to(x.device)
            for i in range(e1):
                for j in range(e2):
                    out[:,i,j,:] = self.linear(x[:,i,j,:])
        else:
            assert False, "the imput dimension is not correct!!!"

        return out


class KANFeatureModel(nn.Module):
    
    def __init__(self, 
                ks = 10,
                ch = 3,
                ws = 100,
                kan_type= "efficientkan",
                ):
        super(KANFeatureModel, self).__init__()
        self.unfold = nn.Unfold(kernel_size=(1, ks),stride=(1,ks//2))
        self.fold = nn.Fold((ch,ws),kernel_size=(1,ks),stride=(1,ks//2))
        self.kan_model = linearkan(ks,ks,kan_type)
    
    def forward(self,x):

        x = x.permute(0,1,3,2)  # b,1,ch,ws
        x = self.unfold(x)
        x = x.permute(0,2,1)
        x = self.kan_model(x)
        x = x.permute(0,2,1)
        x = self.fold(x)
        x = x.permute(0,1,3,2) 
        return x 
    

class KANConv2D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,kan_type="identity"):
        super(KANConv2D, self).__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding)

        # Define a Linear layer to simulate convolution
        # The input size is kernel_size[0] * kernel_size[1] * in_channels
        # The output size is out_channels
        patch_size = self.kernel_size[0] * self.kernel_size[1] * self.in_channels

        emb_dim = patch_size//2
        if kan_type == "kan":
            self.linear = KANLinear(patch_size,out_channels,base_activation=torch.nn.Identity,spline_order=2)
        elif kan_type == "cankan":
            self.linear = CANKANLinear(patch_size,out_channels)
        elif kan_type == "canskan":
            self.linear = CANSKANLinear(patch_size,out_channels)
        elif kan_type == "lskan":

            print("kan_type")
            print(kan_type)

            self.linear = nn.Sequential(
                nn.Sigmoid(),
                KANLinear(in_features=patch_size,out_features=emb_dim,grid_size=10,spline_order=3),
                nn.Sigmoid(),
                KANLinear(in_features=emb_dim,out_features=emb_dim,grid_size=5,spline_order=2),
                nn.Sigmoid(),
                KANLinear(in_features=emb_dim,out_features=out_channels,grid_size=1,spline_order=1)

            )
        
        elif kan_type == "olskan":
            self.linear = nn.Sequential(
                nn.Sigmoid(),
                KANLinear(in_features=patch_size,out_features=emb_dim,grid_size=5,spline_order=3),
                nn.Sigmoid(),
                KANLinear(in_features=emb_dim,out_features=emb_dim,grid_size=5,spline_order=2),
                nn.Sigmoid(),
                KANLinear(in_features=emb_dim,out_features=out_channels,grid_size=5,spline_order=1)
            )
        elif kan_type == "oslkan":
            self.linear = nn.Sequential(
                nn.Sigmoid(),
                KANLinear(in_features=patch_size,out_features=emb_dim,grid_size=5,spline_order=1),
                nn.Sigmoid(),
                KANLinear(in_features=emb_dim,out_features=emb_dim,grid_size=5,spline_order=2),
                nn.Sigmoid(),
                KANLinear(in_features=emb_dim,out_features=out_channels,grid_size=5,spline_order=3)
            )

        elif kan_type == "slkan":
            self.linear = nn.Sequential(
                nn.Sigmoid(),
                KANLinear(in_features=patch_size,out_features=emb_dim,grid_size=1,spline_order=1),
                nn.Sigmoid(),
                KANLinear(in_features=emb_dim,out_features=emb_dim,grid_size=5,spline_order=2),
                nn.Sigmoid(),
                KANLinear(in_features=emb_dim,out_features=out_channels,grid_size=10,spline_order=3)
            )
        elif kan_type == "lkan":
            self.linear = nn.Sequential(
                nn.Sigmoid(),
                KANLinear(in_features=patch_size,out_features=emb_dim,grid_size=10,spline_order=3),
                nn.Sigmoid(),
                KANLinear(in_features=emb_dim,out_features=emb_dim,grid_size=10,spline_order=3),
                nn.Sigmoid(),
                KANLinear(in_features=emb_dim,out_features=out_channels,grid_size=10,spline_order=3)
            )
        
        elif kan_type == "mkan":
            self.linear = nn.Sequential(
                nn.Sigmoid(),
                KANLinear(in_features=patch_size,out_features=emb_dim,grid_size=5,spline_order=3),
                nn.Sigmoid(),
                KANLinear(in_features=emb_dim,out_features=emb_dim,grid_size=5,spline_order=3),
                nn.Sigmoid(),
                KANLinear(in_features=emb_dim,out_features=out_channels,grid_size=5,spline_order=3)
            )
        
        elif kan_type == "skan":
            self.linear = nn.Sequential(
                nn.Sigmoid(),
                KANLinear(in_features=patch_size,out_features=emb_dim,grid_size=1,spline_order=1),
                nn.Sigmoid(),
                KANLinear(in_features=emb_dim,out_features=emb_dim,grid_size=1,spline_order=1),
                nn.Sigmoid(),
                KANLinear(in_features=emb_dim,out_features=out_channels,grid_size=1,spline_order=1)
            )
        elif kan_type == "mlp":
            self.linear = nn.Sequential(
                nn.Linear(in_features=patch_size,out_features=emb_dim),
                nn.ReLU(),
                nn.Linear(in_features=emb_dim,out_features=emb_dim),
                nn.ReLU(),
                nn.Linear(in_features=emb_dim,out_features=out_channels)
            )
        
        elif kan_type == "mlps":
            self.linear = nn.Sequential(
                nn.Sigmoid(),
                nn.Linear(in_features=patch_size,out_features=emb_dim),
                nn.Sigmoid(),
                nn.Linear(in_features=emb_dim,out_features=emb_dim),
                nn.Sigmoid(),
                nn.Linear(in_features=emb_dim,out_features=out_channels)
            )
            
        elif kan_type == "efficientkan":
            self.linear = EfficientKANLinear(patch_size,out_channels)
        elif kan_type == "fastkan":
            self.linear = FastKANLayer(patch_size,out_channels)
        elif kan_type == "fourierkan":
            self.linear = NaiveFourierKANLayer(patch_size,out_channels,gridsize=5)
        elif kan_type == "wavkan":
            self.linear = WavKANLinear(patch_size,out_channels)
        elif kan_type == "larctankan":
            self.linear = SKANLinear(patch_size,out_channels,base_function=larctan)
        elif kan_type == "identity":
            self.linear = nn.Identity()
        else:
            assert False, "please select the right kan type"


        # self.linear = nn.Linear(patch_size, out_channels, bias=True)

    def forward(self, x):
        # Step 1: Extract patches using nn.Unfold
        unfold = nn.Unfold(kernel_size=self.kernel_size, stride=self.stride, padding=self.padding)
        patches = unfold(x)  # Shape: (batch_size, patch_size, num_patches)

        # Step 2: Flatten patches and apply Linear layer
        # Reshape to (batch_size * num_patches, patch_size) for Linear
        batch_size, patch_size, num_patches = patches.size()
        patches = patches.permute(0, 2, 1).reshape(-1, patch_size)  # Shape: (batch_size * num_patches, patch_size)
        output = self.linear(patches)  # Shape: (batch_size * num_patches, out_channels)

        # Step 3: Reshape the output back to (batch_size, out_channels, height, width)
        output_height = (x.size(2) + 2 * self.padding[0] - self.kernel_size[0]) // self.stride[0] + 1
        output_width = (x.size(3) + 2 * self.padding[1] - self.kernel_size[1]) // self.stride[1] + 1
        output = output.reshape(batch_size, num_patches, self.out_channels).permute(0, 2, 1)
        output = output.reshape(batch_size, self.out_channels, output_height, output_width)

        return output
    
    def number_of_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

# class feature_extractor(nn.Module):

#     def __init__(self,n_filter,filter_size=5,kan_type="kan"):
#         super(feature_extractor,self).__init__()

#         self.feature_layer1 = nn.Sequential(
#             nn.Conv2d(1,n_filter,(filter_size,1),(1,1)),
#             nn.ReLU(),
#             nn.BatchNorm2d(n_filter),

#             nn.Conv2d(n_filter,n_filter,(filter_size,1),(2,1)),
#             nn.ReLU(),
#             nn.BatchNorm2d(n_filter),

#             nn.Conv2d(n_filter,n_filter,(filter_size,1),(1,1)),
#             nn.ReLU(),
#             nn.BatchNorm2d(n_filter),

#             nn.Conv2d(n_filter,n_filter,(filter_size,1),(1,1)),
#             nn.ReLU(),
#             nn.BatchNorm2d(n_filter)
#         )
#         if kan_type == "conv":
#             self.feature_layer2 = self.feature_layer1
#         else:
#             self.feature_layer2 = nn.Sequential(
#                 KANConv2D(1,n_filter,kernel_size=(filter_size,1),stride=(1,1),kan_type=kan_type), ## channelwise
#                 # nn.ReLU(),
#                 nn.BatchNorm2d(n_filter),

#                 nn.Conv2d(n_filter,n_filter,(filter_size,1),(2,1)),
#                 nn.ReLU(),
#                 nn.BatchNorm2d(n_filter),

#                 nn.Conv2d(n_filter,n_filter,(filter_size,1),(1,1)),
#                 nn.ReLU(),
#                 nn.BatchNorm2d(n_filter),

#                 nn.Conv2d(n_filter,n_filter,(filter_size,1),(1,1)),
#                 nn.ReLU(),
#                 nn.BatchNorm2d(n_filter)
#             )

#     def forward(self, x):

#         x1 = self.feature_layer1(x)
#         x2 = self.feature_layer2(x)

#         x = torch.cat((x1,x2),dim=1)

#         return x

class feature_extractor(nn.Module):

    def __init__(self,n_filter,filter_size=5,kan_type="kan",n_sensor=1,sensor_wise=True):
        super(feature_extractor,self).__init__()
        self.sensor_wise = sensor_wise
        self.feature_layer1 = nn.Sequential(
            nn.Conv2d(1,n_filter,(filter_size,1),(1,1)),
            nn.ReLU(),
            nn.BatchNorm2d(n_filter),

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
        
        self.feature_layer2 = nn.Sequential(
            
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

            if sensor_wise:
                for _ in range(n_sensor):
                    self.kanfeature_layer.append(
                        nn.Sequential(
                        nn.Conv2d(1,n_filter,kernel_size=(filter_size,1),stride=(1,1)), ## channelwise
                        nn.ReLU(),
                        nn.BatchNorm2d(n_filter),
                        )
                    )
            else:
                for _ in range(n_sensor*3): # channel wise
                    self.kanfeature_layer.append(
                        nn.Sequential(
                        nn.Conv2d(1,n_filter,kernel_size=(filter_size,1),stride=(1,1)), ## channelwise
                        nn.ReLU(),
                        nn.BatchNorm2d(n_filter),
                        )
                    )
        else:
            if sensor_wise:
                for _ in range(n_sensor):
                    self.kanfeature_layer.append(
                        nn.Sequential(
                        KANConv2D(1,n_filter,kernel_size=(filter_size,1),stride=(1,1),kan_type=kan_type), 
                        nn.ReLU(),
                        nn.BatchNorm2d(n_filter),
                        
                        )
                    )
            else:
                for _ in range(n_sensor*3):
                    self.kanfeature_layer.append(
                        nn.Sequential(
                        KANConv2D(1,n_filter,kernel_size=(filter_size,1),stride=(1,1),kan_type=kan_type), 
                        nn.ReLU(),
                        nn.BatchNorm2d(n_filter),
                        )
                    )
        self.kanfeature_layer = nn.ModuleList(self.kanfeature_layer)

    def forward(self, x):

        out_list = []

        for i, layer in enumerate(self.kanfeature_layer):
            if self.sensor_wise:
                out_list.append(layer(x[:,:,:,3*i:3*(i+1)]))
            else:
                out_list.append(layer(x[:,:,:,i:(i+1)]))
        x_kan = torch.cat(out_list, dim=3)
        x1 = self.feature_layer1(x)
        x2 = self.feature_layer2(x_kan)

        x = torch.cat((x1,x2),dim=1)

        return x