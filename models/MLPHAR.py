import torch
import torch.nn as nn
from models.kan import *
from models.convkan import KANFeatureModel
from models.fan import FANLayer


class ParallelExperts(nn.Module):
    def __init__(self, ch_in,ch_out, experts=9):
        super().__init__()
        self.experts = nn.ModuleList([nn.Linear(ch_in, ch_out) for _ in range(experts)])

    def forward(self, x):
        return sum(e(x) for e in self.experts) / len(self.experts)    # same shape, 9× params

_SPLINE_VARIANTS = {
    "kan13": (1, 3), "kan23": (2, 3), "kan33": (3, 3), "kan43": (4, 3),
    "kan53": (5, 3), "kan63": (6, 3), "kan73": (7, 3), "kan83": (8, 3),
    "kan93": (9, 3), "kan103": (10, 3), "kan153": (15, 3), "kan203": (20, 3),
    "kan253": (25, 3), "kan12": (1, 2), "kan11": (1, 1),
    "kan32": (3, 2), "kan31": (3, 1), "kan52": (5, 2), "kan51": (5, 1),
}

_SPLINE_STACKS = {
    "lskan": ((10, 3), (5, 2), (1, 1)),
    "olskan": ((5, 3), (5, 2), (5, 1)),
    "oslkan": ((5, 1), (5, 2), (5, 3)),
    "slkan": ((1, 1), (5, 2), (10, 3)),
    "lkan": ((10, 3), (10, 3), (10, 3)),
    "mkan": ((5, 3), (5, 3), (5, 3)),
    "skan": ((1, 1), (1, 1), (1, 1)),
}


class linearkan(torch.nn.Module):
    def __init__(self, ch_in, ch_out, kan_type):
        super(linearkan,self).__init__()
        self.ch_out = ch_out
        emb_dim = ch_out
        if kan_type == "kan":
            self.linear = KANLinear(ch_in,ch_out)
        
        elif kan_type in _SPLINE_VARIANTS:
            grid_size, spline_order = _SPLINE_VARIANTS[kan_type]
            self.linear = KANLinear(ch_in, ch_out, grid_size=grid_size, spline_order=spline_order)
        elif kan_type == "cankan":
            self.linear = CANKANLinear(ch_in,ch_out)
        elif kan_type == "canskan":
            self.linear = CANSKANLinear(ch_in,ch_out)

        elif kan_type in _SPLINE_STACKS:
            dimensions = (ch_in, emb_dim, emb_dim, ch_out)
            self.linear = nn.Sequential(*(
                KANLinear(source, target, grid_size=grid_size, spline_order=spline_order)
                for source, target, (grid_size, spline_order)
                in zip(dimensions, dimensions[1:], _SPLINE_STACKS[kan_type])
            ))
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
        elif kan_type in {f"efficientkan_grid{size}" for size in range(1, 7)}:
            self.linear = EfficientKANLinear(ch_in, ch_out, grid_size=int(kan_type[-1]))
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
        if x.ndim == 2:
            return self.linear(x)
        if x.ndim not in (3, 4):
            raise ValueError(f"KAN projection expects a 2D–4D tensor, got {x.ndim}D")
        batch, features = x.shape[0], x.shape[-1]
        token_count = x.shape[1] if x.ndim == 3 else x.shape[1] * x.shape[2]
        if batch == 0 or token_count == 0:
            return x.new_empty((*x.shape[:-1], self.ch_out))
        tokens = x.reshape(batch, token_count, features)
        if isinstance(self.linear, WavKANLinear):
            # BatchNorm in WavKAN uses separate statistics for each token.
            projected = torch.stack([self.linear(token) for token in tokens.unbind(dim=1)], dim=1)
        else:
            # Bound intermediate spline allocations for long windows and wide inputs.
            chunk_size = max(1, 8192 // max(batch, 1))
            projected = torch.cat([
                self.linear(chunk.reshape(-1, features)).reshape(batch, chunk.shape[1], self.ch_out)
                for chunk in tokens.split(chunk_size, dim=1)
            ], dim=1)
        return projected.reshape(*x.shape[:-1], self.ch_out)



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

        if lineartype == "mixed":
            print("using mixed")
            self.linear_t = nn.Sequential(FANLayer(ch_in, ch_out), nn.LayerNorm(ch_out))
            self.linear_f = nn.Sequential(nn.Linear(2 * ch_in, ch_out), nn.LayerNorm(ch_out))
            self.linear_cat = linearkan(2 * ch_out, 2 * ch_out, kan_type="efficientkan")
        else:
            def projection(in_features, out_features):
                if lineartype == "linear":
                    return nn.Linear(in_features, out_features)
                if lineartype == "fan":
                    return FANLayer(in_features, out_features)
                return linearkan(in_features, out_features, kan_type=lineartype)

            self.linear_t = nn.Sequential(
                projection(ch_in, ch_out), nn.LayerNorm(ch_out), nn.ReLU()
            )
            self.linear_f = nn.Sequential(
                projection(2 * ch_in, ch_out), nn.LayerNorm(ch_out), nn.ReLU()
            )
            self.linear_cat = projection(2 * ch_out, 2 * ch_out)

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
        x_m = x_m.reshape(b, t, c, d).transpose(1, 2)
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
            self.act = nn.Identity()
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
    """Rotate feature pairs along the temporal token axis of [B, C, T, D]."""
    num_tokens, dim = x.shape[-2:]
    if dim % 2:
        raise ValueError("RoPE requires an even token feature dimension")
    frequencies = base ** (-torch.arange(0, dim, 2, device=x.device, dtype=torch.float32) / dim)
    positions = torch.arange(num_tokens, device=x.device, dtype=torch.float32)
    angles = positions[:, None] * frequencies
    sin, cos = angles.sin().to(x.dtype), angles.cos().to(x.dtype)
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class mlphar_model(nn.Module):

    def __init__(self, ch_in, T, tau, d, class_n, embeding_type="linear", mix_type="linear", cls_type="linear",torken_type="identity"):
        super(mlphar_model,self).__init__()

        self.model_embeding = embedded_module(tau,d,embeding_type)
        self.model_mix = mix_module(2*d*T, 2*d*ch_in,mix_type)
        self.cls = classifier(2*d, ch_in*T, class_n,cls_type)
        self.ws = T*tau
        self.use_rope = torken_type == "rope"
        if torken_type == "fan":
            self.token_layer = FANLayer(T*tau, T*tau) 
        elif torken_type == "linear":
            self.token_layer = nn.Linear(T*tau, T*tau)
        elif torken_type in ("identity", "rope"):
            self.token_layer = nn.Identity()
        else:
            self.token_layer = linearkan(T*tau, T*tau, kan_type=torken_type)
        
    def forward(self, x):
        
        x = torch.squeeze(x,dim=1) # batch, window size, channels
        x = x.permute(0,2,1) # batch, channels, window size
        if x.shape[-1] != self.ws:
            raise ValueError(f"MLPHAR expected {self.ws} samples per window, got {x.shape[-1]}")
        x = self.token_layer(x)
        x = self.model_embeding(x)
        if self.use_rope:
            x = apply_rope(x)
        x = self.model_mix(x)
        x = self.cls(x)

        return x
        