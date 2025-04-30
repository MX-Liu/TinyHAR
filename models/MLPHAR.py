import torch
import torch.nn as nn
from models.kan import *
from models.convkan import KANFeatureModel


class ParallelExperts(nn.Module):
    def __init__(self, ch_in,ch_out, experts=9):
        super().__init__()
        self.experts = nn.ModuleList([nn.Linear(ch_in, ch_out) for _ in range(experts)])

    def forward(self, x):
        return sum(e(x) for e in self.experts) / len(self.experts)    # same shape, 9× params

class linearkan(torch.nn.Module):
    def __init__(self, ch_in, ch_out, kan_type):
        super(linearkan,self).__init__()
        self.ch_out = ch_out
        emb_dim = ch_out
        if kan_type == "kan":
            self.linear = KANLinear(ch_in,ch_out)
        
        elif kan_type == "kan13":
            self.linear = KANLinear(ch_in,ch_out,grid_size=1)
        elif kan_type == "kan23":
            self.linear = KANLinear(ch_in,ch_out,grid_size=2)
        elif kan_type == "kan33":
            self.linear = KANLinear(ch_in,ch_out,grid_size=3)
        elif kan_type == "kan43":
            self.linear = KANLinear(ch_in,ch_out,grid_size=4)
        elif kan_type == "kan53":
            self.linear = KANLinear(ch_in,ch_out,grid_size=5)
        elif kan_type == "kan63":
            self.linear = KANLinear(ch_in,ch_out,grid_size=6)
        elif kan_type == "kan73":
            self.linear = KANLinear(ch_in,ch_out,grid_size=7)
        elif kan_type == "kan83":
            self.linear = KANLinear(ch_in,ch_out,grid_size=8)
        elif kan_type == "kan93":
            self.linear = KANLinear(ch_in,ch_out,grid_size=9)
        elif kan_type == "kan103":
            self.linear = KANLinear(ch_in,ch_out,grid_size=10)
        elif kan_type == "kan153":
            self.linear = KANLinear(ch_in,ch_out,grid_size=15)
        elif kan_type == "kan203":
            self.linear = KANLinear(ch_in,ch_out,grid_size=20)
        elif kan_type == "kan253":
            self.linear = KANLinear(ch_in,ch_out,grid_size=25)


        elif kan_type == "kan12":
            self.linear = KANLinear(ch_in,ch_out,grid_size=1,spline_order=2)
        elif kan_type == "kan11":
            self.linear = KANLinear(ch_in,ch_out,grid_size=1,spline_order=1)

        elif kan_type == "kan32":
            self.linear = KANLinear(ch_in,ch_out,grid_size=3,spline_order=2)
        elif kan_type == "kan31":
            self.linear = KANLinear(ch_in,ch_out,grid_size=3,spline_order=1)

        elif kan_type == "kan52":
            self.linear = KANLinear(ch_in,ch_out,grid_size=5,spline_order=2)
        elif kan_type == "kan51":
            self.linear = KANLinear(ch_in,ch_out,grid_size=5,spline_order=1)

        

        




        elif kan_type == "cankan":
            self.linear = CANKANLinear(ch_in,ch_out)
        elif kan_type == "canskan":
            self.linear = CANSKANLinear(ch_in,ch_out)

        elif kan_type == "lskan":
            self.linear = nn.Sequential(
                KANLinear(in_features=ch_in,out_features=emb_dim,grid_size=10,spline_order=3),
                KANLinear(in_features=emb_dim,out_features=emb_dim,grid_size=5,spline_order=2),
                KANLinear(in_features=emb_dim,out_features=ch_out,grid_size=1,spline_order=1)
            )
        
        elif kan_type == "olskan":
            self.linear = nn.Sequential(
                KANLinear(in_features=ch_in,out_features=emb_dim,grid_size=5,spline_order=3),
                KANLinear(in_features=emb_dim,out_features=emb_dim,grid_size=5,spline_order=2),
                KANLinear(in_features=emb_dim,out_features=ch_out,grid_size=5,spline_order=1)
            )
        elif kan_type == "oslkan":
            self.linear = nn.Sequential(
                KANLinear(in_features=ch_in,out_features=emb_dim,grid_size=5,spline_order=1),
                KANLinear(in_features=emb_dim,out_features=emb_dim,grid_size=5,spline_order=2),
                KANLinear(in_features=emb_dim,out_features=ch_out,grid_size=5,spline_order=3)
            )

        elif kan_type == "slkan":
            self.linear = nn.Sequential(
                KANLinear(in_features=ch_in,out_features=emb_dim,grid_size=1,spline_order=1),
                KANLinear(in_features=emb_dim,out_features=emb_dim,grid_size=5,spline_order=2),
                KANLinear(in_features=emb_dim,out_features=ch_out,grid_size=10,spline_order=3)
            )
        elif kan_type == "lkan":
            self.linear = nn.Sequential(
                KANLinear(in_features=ch_in,out_features=emb_dim,grid_size=10,spline_order=3),
                KANLinear(in_features=emb_dim,out_features=emb_dim,grid_size=10,spline_order=3),
                KANLinear(in_features=emb_dim,out_features=ch_out,grid_size=10,spline_order=3)
            )
        
        elif kan_type == "mkan":
            self.linear = nn.Sequential(
                KANLinear(in_features=ch_in,out_features=emb_dim,grid_size=5,spline_order=3),
                KANLinear(in_features=emb_dim,out_features=emb_dim,grid_size=5,spline_order=3),
                KANLinear(in_features=emb_dim,out_features=ch_out,grid_size=5,spline_order=3)
            )
        
        elif kan_type == "skan":
            self.linear = nn.Sequential(
                KANLinear(in_features=ch_in,out_features=emb_dim,grid_size=1,spline_order=1),
                KANLinear(in_features=emb_dim,out_features=emb_dim,grid_size=1,spline_order=1),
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
            
        elif kan_type == "mlps":
            self.linear = nn.Sequential(
                nn.Sigmoid(),
                nn.Linear(in_features=ch_in,out_features=emb_dim),
                nn.Sigmoid(),
                nn.Linear(in_features=emb_dim,out_features=emb_dim),
                nn.Sigmoid(),
                nn.Linear(in_features=emb_dim,out_features=ch_out)
            )

        ## scalar study:
        elif kan_type == "pe12":
            self.linear = ParallelExperts(ch_in, ch_out,12)
        elif kan_type == "pe9":
            self.linear = ParallelExperts(ch_in, ch_out,9)
        elif kan_type == "pe6":
            self.linear = ParallelExperts(ch_in, ch_out,6)
        elif kan_type == "pe3":
            self.linear = ParallelExperts(ch_in, ch_out,3)
        elif kan_type == "pe1":
            self.linear = ParallelExperts(ch_in, ch_out,1)


        elif kan_type == "efficientkan":
            self.linear = EfficientKANLinear(ch_in,ch_out)
        elif kan_type == "fastkan":
            self.linear = FastKANLayer(ch_in,ch_out)
        elif kan_type == "fourierkan":
            self.linear = NaiveFourierKANLayer(ch_in,ch_out,gridsize=5)
        elif kan_type == "wavkan":
            self.linear = WavKANLinear(ch_in,ch_out)
        elif kan_type == "larctankan":
            self.linear = SKANLinear(ch_in,ch_out,base_function=larctan)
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


class FANLayer(nn.Module):
    """
    FANLayer: The layer used in FAN (https://arxiv.org/abs/2410.02675).
    
    Args:
        input_dim (int): The number of input features.
        output_dim (int): The number of output features.
        p_ratio (float): The ratio of output dimensions used for cosine and sine parts (default: 0.25).
        activation (str or callable): The activation function to apply to the g component. If a string is passed,
            the corresponding activation from torch.nn.functional is used (default: 'gelu', we set to None in FANformer).
        use_p_bias (bool): If True, include bias in the linear transformations of p component (default: True). 
            There is almost no difference between bias and non-bias in our experiments.
    """
    
    def __init__(self, input_dim, output_dim, p_ratio=0.25, activation="gelu", use_p_bias=True):
        super(FANLayer, self).__init__()
        
        # Ensure the p_ratio is within a valid range
        assert 0 <= p_ratio <= 0.5, "p_ratio must be between 0 and 0.5"
        
        self.p_ratio = p_ratio
        p_output_dim = int(output_dim * self.p_ratio)
        g_output_dim = output_dim - p_output_dim * 2  # Account for cosine and sine terms
        

        self.input_linear = nn.Linear(input_dim, p_output_dim+g_output_dim, bias=use_p_bias)
        
        self.fused_dims = (p_output_dim, g_output_dim)
        
        # Set the activation function
        if isinstance(activation, str):
            self.activation = getattr(F, activation)
        else:
            self.activation = activation if activation else lambda x: x

    def forward(self, x):
        """
        Args:
            x (Tensor): Input tensor of shape (batch_size, input_dim).
        
        Returns:
            Tensor: Output tensor of shape (batch_size, output_dim), after applying the FAN layer.
        """
        pg = self.input_linear(x)
        
        p, g = pg.split(self.fused_dims, dim=-1)
        
        # Concatenate cos(p), sin(p), and activated g along the last dimension
        output = torch.cat((torch.cos(p), torch.sin(p), self.activation(g)), dim=-1)
        
        return output
    
class FAN(nn.Module):
    def __init__(self, input_dim, output_dim, p_ratio=0.25, activation="gelu"):
        super(FAN, self).__init__()
        
        self.fanlayer = FANLayer(input_dim, output_dim, p_ratio, activation)
        self.linear = nn.Linear(output_dim, output_dim, bias=True)
        
    def forward(self, src):
        return self.linear(self.fanlayer(src))




class embedded_module(nn.Module):
    def __init__(self, ch_in, ch_out, lineartype = "linear"):

        '''
        ch_in: tau
        ch_out: d
        '''

        super(embedded_module, self).__init__()

        self.ch_in = ch_in
        self.lineartype = lineartype

        if lineartype == "linear":
            self.linear_t = nn.Sequential(
                            nn.Linear(ch_in, ch_out),
                            nn.LayerNorm(ch_out),
                            nn.ReLU()
                            )
            self.linear_f = nn.Sequential(
                            nn.Linear(2*ch_in, ch_out),
                            nn.LayerNorm(ch_out),
                            nn.ReLU()
                            )
            self.linear_cat = nn.Linear(2*ch_out, 2*ch_out)
        
        elif lineartype == "fan":
            # self.fan = FAN(ch_in, 2*ch_out, p_ratio=0.25, activation="gelu")

            self.linear_t = nn.Sequential(
                            FANLayer(ch_in, ch_out),
                            nn.LayerNorm(ch_out),
                            nn.ReLU()
                            )
            self.linear_f = nn.Sequential(
                            FANLayer(2*ch_in, ch_out),
                            nn.LayerNorm(ch_out),
                            nn.ReLU()
                            )
            self.linear_cat = FANLayer(2*ch_out, 2*ch_out)

        elif lineartype == "mixed":
            print("using mixed")
            self.linear_t = nn.Sequential(
                            FANLayer(ch_in, ch_out),
                            nn.LayerNorm(ch_out),
                            # nn.ReLU()
                            )
            
            self.linear_f = nn.Sequential(
                            nn.Linear(2*ch_in, ch_out),
                            nn.LayerNorm(ch_out),
                            # nn.ReLU()
                            )
            self.linear_cat = linearkan(2*ch_out, 2*ch_out,kan_type="efficientkan")

        else:
            self.linear_t = nn.Sequential(
                            linearkan(ch_in, ch_out, kan_type=lineartype),
                            nn.LayerNorm(ch_out),
                            nn.ReLU()
                            )
            self.linear_f = nn.Sequential(
                            linearkan(2*ch_in, ch_out, kan_type=lineartype),
                            nn.LayerNorm(ch_out),
                            nn.ReLU()
                            )
            self.linear_cat = linearkan(2*ch_out, 2*ch_out, kan_type=lineartype)



    def forward(self, x):
        # x shape: b,c,l

        b,c,w = x.shape
        x = x.view(b,c,-1,self.ch_in)

        
        x_t = self.linear_t(x)
        x_fft = torch.fft.fft(x, dim=-1)
        x_real = x_fft.real
        x_imag = x_fft.imag
        x_f = torch.cat((x_real,x_imag),dim=-1)
        x_f = self.linear_f(x_f)
        out = torch.cat((x_t, x_f),dim=-1)
        out = self.linear_cat(out)

        return(out)
    
class mix_module(nn.Module):
    def __init__(self, ch_in, th_in,lineartype = "linear"):

        '''
        ch_in: 2d*T
        th_in: 2d*C
        
        '''
        super(mix_module, self).__init__()

        if lineartype == "linear":
            self.temp_mix = nn.Sequential(
                nn.LayerNorm(ch_in),
                nn.Linear(ch_in, ch_in//8),
                nn.ReLU(),
                nn.Linear(ch_in//8, ch_in),
            )
            self.norm = nn.LayerNorm(ch_in)
            # self.norm = nn.Sigmoid()

            self.mod_mix = nn.Sequential(
                nn.Linear(th_in,th_in//16),
                nn.ReLU(),
                nn.Linear(th_in//16,th_in)
            )
        elif lineartype == "fan":
            self.temp_mix = nn.Sequential(
                nn.LayerNorm(ch_in),
                FANLayer(ch_in, ch_in//8, p_ratio=0.25, activation="gelu"),
                # nn.ReLU(),
                FANLayer(ch_in//8, ch_in, p_ratio=0.25, activation="gelu"),
            )
            self.norm = nn.LayerNorm(ch_in)
            self.mod_mix = nn.Sequential(
                FANLayer(th_in,th_in//16, p_ratio=0.25, activation="gelu"),
                FANLayer(th_in//16,th_in, p_ratio=0.25, activation="gelu"),
            )
        else:
            self.temp_mix = nn.Sequential(
                nn.LayerNorm(ch_in),
                linearkan(ch_in, ch_in//8, kan_type=lineartype),
                nn.ReLU(),
                linearkan(ch_in//8, ch_in, kan_type=lineartype),
            )
            # self.norm = nn.LayerNorm(ch_in)
            self.norm = nn.Sigmoid()

            self.mod_mix = nn.Sequential(
                linearkan(th_in,th_in//16, kan_type=lineartype),
                linearkan(th_in//16,th_in, kan_type=lineartype)
                )


    def forward(self,x):

        b,c,t,d = x.shape
        x_t = x.view(b,c,-1)
        x = self.temp_mix(x_t)
        
        x = x + x_t
        x = self.norm(x)

        x = x.view(b,c,t,d)
        x_m = x.permute(0,2,1,3)
        x_m = x_m.reshape(b,t,-1)
        x_m = self.mod_mix(x_m)
        x_m = x_m.view(b,c,t,d)
        x = x + x_m

        #b,c,t,2d
        return(x)
    
class classifier(nn.Module):

    def __init__(self, ch_in,dense_dim, ch_out,lineartype = "linear"):
        '''
        ch_in: 2d,
        dense_dim: c*T
        ch_out: classes
        '''
        super(classifier,self).__init__()

        if lineartype == "linear":
            self.fc1 = nn.Linear(ch_in,1)
            self.act = nn.ReLU()
            self.fc2 = nn.Linear(dense_dim,ch_out)
        elif lineartype == "fan":
            self.fc1 = FANLayer(ch_in,1, p_ratio=0.25, activation="gelu")
            # self.act = nn.ReLU()
            self.fc2 = nn.Linear(dense_dim,ch_out)
        else:
            if lineartype in ["olskan","lskan","oslkan","slkan","lkan","mkan","skan","mlp"]:
                self.fc1 = nn.Linear(ch_in,1)
                self.act = nn.Identity()
                self.fc2 = linearkan(dense_dim,ch_out,kan_type=lineartype)
            else:
                self.fc1 = linearkan(ch_in,1,kan_type=lineartype)
                self.act = nn.ReLU()
                self.fc2 = linearkan(dense_dim,ch_out,kan_type=lineartype)

    def forward(self, x):

        #x: b,c,t,2d
        b,c,t,_ = x.shape

        x = self.fc1(x)
        x = x.view(b,-1)
        x = self.act(x)
        x = self.fc2(x)

        return x

def apply_rope(x, base=200):
    """
    Rotary embedding for input x of shape (batch_size, dim, seq_len)
    """
    b, d, t = x.shape
    assert d % 2 == 0, "Embedding dimension must be even for RoPE."

    # Transpose to (B, T, D)
    x = x.permute(0, 2, 1)

    half_d = d // 2
    freq_seq = torch.arange(half_d, device=x.device, dtype=torch.float32)
    inv_freq = 1.0 / (base ** (freq_seq / half_d))

    pos = torch.arange(t, device=x.device, dtype=torch.float32)
    sinusoid_inp = torch.einsum('i,j->ij', pos, inv_freq)

    sin = torch.sin(sinusoid_inp)[None, :, :].repeat(b, 1, 1)  # (B, T, half_d)
    cos = torch.cos(sinusoid_inp)[None, :, :].repeat(b, 1, 1)

    x1 = x[:, :, 0::2]
    x2 = x[:, :, 1::2]
    x_rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    # Transpose back to (B, D, T)
    return x_rot.permute(0, 2, 1)


class mlphar_model(nn.Module):

    def __init__(self, ch_in, T, tau, d, class_n, embeding_type="linear", mix_type="linear", cls_type="linear",torken_type="identity"):
        super(mlphar_model,self).__init__()

        self.model_embeding = embedded_module(tau,d,embeding_type)
        self.model_mix = mix_module(2*d*T, 2*d*ch_in,mix_type)
        self.cls = classifier(2*d, ch_in*T, class_n,cls_type)
        self.ws = T*tau
        if torken_type == "fan":
            self.token_layer = FANLayer(T*tau, T*tau) 
        elif torken_type == "linear":
            self.token_layer = nn.Linear(T*tau, T*tau)
        elif torken_type == "identity":
            self.token_layer = nn.Identity()
        elif torken_type == "rope":
            print("using rope")
            self.token_layer = apply_rope
        else:
            self.token_layer = linearkan(T*tau, T*tau, kan_type=torken_type)
        
    def forward(self, x):
        
        x = torch.squeeze(x,dim=1) # batch, window size, channels
        x = x.permute(0,2,1) # batch, channels, window size
        x = self.token_layer(x)
        x = self.model_embeding(x)
        x = self.model_mix(x)
        x = self.cls(x)

        return x
        