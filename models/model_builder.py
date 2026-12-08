# ---- import models ---------------
from models.Attend import AttendDiscriminate
from models.deepconvlstm import DeepConvLSTM
from models.deepconvlstm_attn import DeepConvLSTM_ATTN
from models.crossatten.model import Cross_TS,TSTransformer_Basic
from models.TinyHAR import TinyHAR_Model
from models.SA_HAR import SA_HAR
from models.mcnn import MCNN
from models.MLPHAR import mlphar_model
from models.mlphar_reference import MLPHARClassifier
from models.kanboost import KanBoost_Model
from models.kanboost_mcnn import KanBoostMCNN
from models.kanboost_deepconvlstm import KanBoostDeepConvLSTM
from models.deepconvgru import DeepConvGRU

from dataloaders.utils import PrepareWavelets,FiltersExtention
# ------- import other packages ----------------
import torch
import torch.nn as nn
import yaml

class Identity(nn.Module):

  def __init__(self):
    super(Identity, self).__init__()

  def forward(self, x):
    return x

class Wavelet_learnable_filter(nn.Module):
    def __init__(self, args, f_in):
        super(Wavelet_learnable_filter, self).__init__()
        self.args = args
        center = args.windowsize // 2
        self.Filter_ReplicationPad2d = nn.ReflectionPad2d((center, center, 0, 0))
        raw_filter = torch.zeros((1, 1, 1, args.windowsize), dtype=torch.float64)
        raw_filter[0, 0, 0, center] = 1
        SelectedWavelet = PrepareWavelets(K=args.number_wavelet_filtering, length=args.windowsize, seed=self.args.seed)
        ScaledFilter = FiltersExtention(SelectedWavelet)
        ScaledFilter = torch.cat((raw_filter,ScaledFilter),0)

        #print("debug: ", ScaledFilter.shape[0], "   ", f_in)


        self.wavelet_conv = nn.Conv2d(1, f_in, 
                                      (1,ScaledFilter.shape[3]),
                                      stride=1, bias=False, padding='valid') 
        # TODO shut down
        if not args.wavelet_filtering_learnable and f_in==ScaledFilter.shape[0]:
            print("clone the  wavefiler weight")
            self.wavelet_conv.weight.data.copy_(ScaledFilter)                                        
        self.wavelet_conv.weight.requires_grad = True
        if self.args.wavelet_filtering_layernorm:
            print("wavelet layernorm")
            self.layer_norm = nn.LayerNorm(self.args.windowsize, elementwise_affine=False)
                                                               
    def forward(self,x):
        # input shape B 1 L  C  
        x = x.permute(0,1,3,2)
        x = self.Filter_ReplicationPad2d(x)
        x = self.wavelet_conv(x)[:,:,:,:self.args.windowsize]

        if self.args.wavelet_filtering_layernorm:
            x = self.layer_norm(x)

        x = x.permute(0,1,3,2)
        return x

_MODEL_CONFIG_ALIASES = {
    "kanboost": "tinyhar",
    "kanboost_mcnn": "mcnn",
    "kanboost_deepconvlstm": "deepconvlstm",
}

_CONFIGURED_MODELS = {
    "attend": (AttendDiscriminate, "AttendDiscriminate"),
    "mcnn": (MCNN, "Milti-Branch CNN"),
    "deepconvlstm_attn": (DeepConvLSTM_ATTN, "deepconvlstm_attn"),
    "sahar": (SA_HAR, "sahar"),
    "deepconvlstm": (DeepConvLSTM, "DeepConvLSTM"),
    "deepconvgru": (DeepConvGRU, "DeepConvGRU"),
}

_KANBOOST_MODELS = {
    "kanboost_mcnn": KanBoostMCNN,
    "kanboost_deepconvlstm": KanBoostDeepConvLSTM,
}


def load_model_config(model_type):
    config_name = _MODEL_CONFIG_ALIASES.get(model_type, model_type)
    with open("configs/model.yaml") as config_file:
        return yaml.load(config_file, Loader=yaml.FullLoader)[config_name]


class model_builder(nn.Module):
    def __init__(self, args, input_f_channel=None):
        super().__init__()
        self.args = args
        f_in = args.f_in if input_f_channel is None else input_f_channel

        if args.wavelet_filtering:
            self.wave_conv = Wavelet_learnable_filter(args, f_in)
            if args.wavelet_filtering_regularization:
                print("Wavelet Filtering Regularization")
                gamma = torch.zeros((1, f_in, 1, 1))
                gamma[0, 0, 0, 0] = 1
                self.gamma = nn.Parameter(gamma)

        model_type = args.model_type
        if model_type in _CONFIGURED_MODELS or model_type == "tinyhar":
            input_shape = (1, f_in, args.input_length, args.c_in)

        if model_type in _CONFIGURED_MODELS:
            constructor, display_name = _CONFIGURED_MODELS[model_type]
            options = {}
            if model_type == "deepconvgru":
                options["feature_extraction_type"] = args.feature_extraction_type
            self.model = constructor(
                input_shape, args.num_classes, args.filter_scaling_factor,
                load_model_config(model_type), **options,
            )
            print(f"Build the {display_name} model!")

        elif model_type in ("tinyhar", "kanboost"):
            config = load_model_config(model_type)
            options = dict(
                filter_num=config["filter_num"],
                cross_channel_interaction_type=args.cross_channel_interaction_type,
                cross_channel_aggregation_type=args.cross_channel_aggregation_type,
                temporal_info_interaction_type=args.temporal_info_interaction_type,
                temporal_info_aggregation_type=args.temporal_info_aggregation_type,
            )
            if model_type == "tinyhar":
                self.model = TinyHAR_Model(input_shape, args.num_classes, **options)
                print("Build the TinyHAR model!")
            else:
                self.model = KanBoost_Model(
                    (1, args.f_in, args.input_length, args.c_in), args.num_classes,
                    torken_type="identity", grid=5,
                    feature_extraction_type=args.feature_extraction_type,
                    classifier_type=args.cls_type, **options,
                )

        elif model_type in _KANBOOST_MODELS:
            config = load_model_config(model_type)
            self.model = _KANBOOST_MODELS[model_type](
                input_shape=(1, args.f_in, args.input_length, args.c_in),
                number_class=args.num_classes,
                filter_num=config["nb_filters"],
                feature_extraction_type=args.feature_extraction_type,
                classifier_type=args.cls_type,
            )

        elif model_type == "mlphar_reference":
            self.model = MLPHARClassifier(
                args.c_in, args.num_classes, args.windowsize, {"filter_num": args.dim},
                embedding=args.embeding_type, mixer=args.mix_type, classifier=args.cls_type,
            )

        elif model_type == "mlphar":
            self.model = mlphar_model(
                ch_in=args.num_channels, T=args.T, tau=args.tau, d=args.dim,
                class_n=args.num_classes, embeding_type=args.embeding_type,
                mix_type=args.mix_type, cls_type=args.cls_type, torken_type=args.token_type,
            )
            print("Build the MLP_HAR model!")

        else:
            raise ValueError(f"Unknown model: {model_type!r}")

    def forward(self, x):
        if self.args.wavelet_filtering:
            x = self.wave_conv(x)
            if self.args.wavelet_filtering_regularization:
                x = x * self.gamma
        return self.model(x)
