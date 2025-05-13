import torch
import torch.nn as nn
import torch.nn.functional as F

class FANLayer(nn.Module):
    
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

### Following code is DeepConvGRU (TinyHAR++), now comment out (line 6 to line 255) for an ablation study. 
class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1):
        super(DepthwiseSeparableConv, self).__init__()
        padding = (dilation * (kernel_size - 1) + 1) // 2
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, (kernel_size, 1),
            padding=(padding, 0),  # Maintain temporal length
            dilation=(dilation, 1),  # Add dilation here
            groups=in_channels
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, (1, 1))

    def forward(self, x):
        return self.pointwise(self.depthwise(x))

class DepthwiseSeparableMLP(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.dilation = dilation

        # Compute padding so that output temporal length = input temporal length
        self.padding = (dilation * (kernel_size - 1) + 1) // 2

        # Unfold layer to extract (kernel_size x 1) patches along the time (height) dimension
        self.unfold = nn.Unfold(
            kernel_size=(kernel_size, 1),
            dilation=(dilation, 1),
            padding=(self.padding, 0)
        )

        # Depthwise weights & bias: one linear per channel over the kernel_size patch
        # dw_weight[c] has shape (kernel_size,)
        self.dw_weight = nn.Parameter(torch.randn(in_channels, kernel_size))
        self.dw_bias   = nn.Parameter(torch.zeros(in_channels))

        # Pointwise mixing: at each (t,f) position, map in_channels → out_channels
        self.pointwise = nn.Linear(in_channels, out_channels)

        # Weight init (optional)
        nn.init.kaiming_normal_(self.dw_weight)
        nn.init.zeros_(self.dw_bias)
        nn.init.kaiming_normal_(self.pointwise.weight)
        nn.init.zeros_(self.pointwise.bias)

    def forward(self, x):
        # x: [B, C, T, F]
        B, C, T, F = x.shape

        # 1) Unfold to patches: → [B, C*kernel_size*1, T*F]
        patches = self.unfold(x)  

        # 2) Reshape to [B, C, kernel_size, T*F]
        patches = patches.view(B, C, self.kernel_size, T * F)

        # 3) Depthwise: weighted sum over kernel_size for each channel
        #    (B, C, kernel_size, L) * (1, C, kernel_size, 1) → sum→ (B, C, L)
        dw = (patches * self.dw_weight.view(1, C, self.kernel_size, 1)).sum(dim=2)
        dw = dw + self.dw_bias.view(1, C, 1)

        # 4) Reshape back to [B, C, T, F]
        dw = dw.view(B, C, T, F)

        # 5) Pointwise MLP: for each spatial location, mix channels
        #    permute to (B, T, F, C), apply Linear → (B, T, F, out_channels)
        pw_in = dw.permute(0, 2, 3, 1)
        pw_out = self.pointwise(pw_in)

        # 6) permute back to (B, out_channels, T, F)
        out = pw_out.permute(0, 3, 1, 2)
        return out

class DepthwiseSeparableFAN(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.dilation = dilation

        # Compute padding so that output temporal length = input temporal length
        self.padding = (dilation * (kernel_size - 1) + 1) // 2

        # Unfold layer to extract (kernel_size x 1) patches along the time (height) dimension
        self.unfold = nn.Unfold(
            kernel_size=(kernel_size, 1),
            dilation=(dilation, 1),
            padding=(self.padding, 0)
        )

        # Depthwise weights & bias: one linear per channel over the kernel_size patch
        # dw_weight[c] has shape (kernel_size,)
        self.dw_weight = nn.Parameter(torch.randn(in_channels, kernel_size))
        self.dw_bias   = nn.Parameter(torch.zeros(in_channels))

        # Pointwise mixing: at each (t,f) position, map in_channels → out_channels
        self.pointwise = FANLayer(in_channels, out_channels)

        # Weight init (optional)
        nn.init.kaiming_normal_(self.dw_weight)
        nn.init.zeros_(self.dw_bias)
        # nn.init.kaiming_normal_(self.pointwise.weight)
        # nn.init.zeros_(self.pointwise.bias)

    def forward(self, x):
        # x: [B, C, T, F]
        B, C, T, F = x.shape

        # 1) Unfold to patches: → [B, C*kernel_size*1, T*F]
        patches = self.unfold(x)  

        # 2) Reshape to [B, C, kernel_size, T*F]
        patches = patches.view(B, C, self.kernel_size, T * F)

        # 3) Depthwise: weighted sum over kernel_size for each channel
        #    (B, C, kernel_size, L) * (1, C, kernel_size, 1) → sum→ (B, C, L)
        dw = (patches * self.dw_weight.view(1, C, self.kernel_size, 1)).sum(dim=2)
        dw = dw + self.dw_bias.view(1, C, 1)

        # 4) Reshape back to [B, C, T, F]
        dw = dw.view(B, C, T, F)

        # 5) Pointwise MLP: for each spatial location, mix channels
        #    permute to (B, T, F, C), apply Linear → (B, T, F, out_channels)
        pw_in = dw.permute(0, 2, 3, 1)
        pw_out = self.pointwise(pw_in)

        # 6) permute back to (B, out_channels, T, F)
        out = pw_out.permute(0, 3, 1, 2)
        return out
    

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1, use_maxpool=True, shortcut=True,feature_type="conv"):
        super().__init__()
        self.use_maxpool = use_maxpool
        self.shortcut = shortcut
        
        # Main convolution path
        if feature_type == "conv":
            print("Using conv")
            conv_layers = [
                DepthwiseSeparableConv(in_channels, out_channels, kernel_size, dilation),
                nn.BatchNorm2d(out_channels),
                nn.ReLU()
            ]

        elif feature_type == "linear":
            print("Using linear")
            conv_layers = [
                DepthwiseSeparableMLP(in_channels, out_channels, kernel_size, dilation),
                nn.BatchNorm2d(out_channels),
                nn.ReLU()
            ]
        elif feature_type == "fan":
            print("Using FAN")
            conv_layers = [
                DepthwiseSeparableFAN(in_channels, out_channels, kernel_size, dilation),
                nn.BatchNorm2d(out_channels),
                nn.ReLU()
            ]
        else:
            raise ValueError("feature_type must be either 'conv' or 'linear'")
        
        if self.use_maxpool:
            conv_layers.append(nn.MaxPool2d((2, 1)))
        
        self.conv = nn.Sequential(*conv_layers)

        # Shortcut path
        self.F_shortcut = self._create_shortcut(in_channels, out_channels)

    def _create_shortcut(self, in_channels, out_channels):
        layers = []
        if in_channels != out_channels:
            layers.append(nn.Conv2d(in_channels, out_channels, (1, 1)))
            layers.append(nn.BatchNorm2d(out_channels))
        if self.use_maxpool:
            layers.append(nn.MaxPool2d((2, 1)))  # Always apply pooling if used in main path
        if not layers:
            return nn.Identity()
        return nn.Sequential(*layers)

    def forward(self, x):
        if self.shortcut:
            return self.conv(x) + self.F_shortcut(x)
        else:
            return self.conv(x)



class DeepConvGRU(nn.Module):
    def __init__(self, input_shape, nb_classes, filter_scaling_factor, config, feature_extraction_type="conv"):
        super(DeepConvGRU, self).__init__()
        self.input_channels = input_shape[3]
        self.seq_length = input_shape[2]
        self.nb_conv_blocks = config["nb_conv_blocks"]  # Get number of blocks from config
        self.nb_units_gru = config["nb_units_gru"]
        self.nb_filters = config["nb_filters"]
        self.drop_prob = config["drop_prob"]
        self.nb_classes = nb_classes

        # Build conv blocks dynamically
        conv_blocks = []
        # First two blocks with maxpool
        conv_blocks.append(
            ConvBlock(1, self.nb_filters, kernel_size=5, dilation=1, 
                     use_maxpool=True, shortcut=True,feature_type=feature_extraction_type)
        )
        conv_blocks.append(
            ConvBlock(self.nb_filters, 2*self.nb_filters, kernel_size=5, 
                     dilation=1, use_maxpool=True, shortcut=True,feature_type=feature_extraction_type)
        )
        
        # Additional blocks without maxpool
        for _ in range(self.nb_conv_blocks):
            conv_blocks.append(
                ConvBlock(2*self.nb_filters, 2*self.nb_filters, kernel_size=5,
                         dilation=1, use_maxpool=False, shortcut=True)
            )
            
        self.conv_blocks = nn.Sequential(*conv_blocks)

        # Auto-configure GRU input dimension
        with torch.no_grad():
            dummy = torch.randn(1, 1, self.seq_length, self.input_channels)
            out = self.conv_blocks(dummy)
            gru_input_dim = out.size(1) * out.size(3)

        self.gru = nn.GRU(
            input_size=gru_input_dim,
            hidden_size=self.nb_units_gru,
            bidirectional=True,
            batch_first=True
        )

        self.attention = nn.Linear(2*self.nb_units_gru, 1)
        self.classifier = nn.Sequential(
            nn.Linear(2*self.nb_units_gru, self.nb_classes)
        )
        self.dropout = nn.Dropout(self.drop_prob)

    def forward(self, x):
        x = self.conv_blocks(x)
        B, C, T, C_in = x.shape
        x = x.permute(0, 2, 1, 3).reshape(B, T, -1)
        x = self.dropout(x)
        x, _ = self.gru(x)
        attn_weights = torch.softmax(self.attention(x), dim=1)
        x = torch.sum(attn_weights * x, dim=1)
        return self.classifier(x)

    def number_of_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


