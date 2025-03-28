# #experiment on 3 layer kan
./run.sh --model tinyhar --seed 1 --cross_channel_interaction_type transformer_fan
./run.sh --model tinyhar --seed 2 --cross_channel_interaction_type transformer_fan
./run.sh --model tinyhar --seed 3 --cross_channel_interaction_type transformer_fan
./run.sh --model tinyhar --seed 4 --cross_channel_interaction_type transformer_fan
./run.sh --model tinyhar --seed 5 --cross_channel_interaction_type transformer_fan

# ./run.sh --model tinyhar --seed 1 --cross_channel_interaction_type transformer
# ./run.sh --model tinyhar --seed 2 --cross_channel_interaction_type transformer
# ./run.sh --model tinyhar --seed 3 --cross_channel_interaction_type transformer
# ./run.sh --model tinyhar --seed 4 --cross_channel_interaction_type transformer
# ./run.sh --model tinyhar --seed 5 --cross_channel_interaction_type transformer

# ./run.sh --model tinyhar --seed 1 --cross_channel_interaction_type transformer_linear
# ./run.sh --model tinyhar --seed 2 --cross_channel_interaction_type transformer_linear
# ./run.sh --model tinyhar --seed 3 --cross_channel_interaction_type transformer_linear
# ./run.sh --model tinyhar --seed 4 --cross_channel_interaction_type transformer_linear
# ./run.sh --model tinyhar --seed 5 --cross_channel_interaction_type transformer_linear


# ./run.sh --model mlphar --seed 1 --embeding_type fan --mix_type fan --cls_type linear
# ./run.sh --model mlphar --seed 2 --embeding_type fan --mix_type fan --cls_type linear
# ./run.sh --model mlphar --seed 3 --embeding_type fan --mix_type fan --cls_type linear
# ./run.sh --model mlphar --seed 4 --embeding_type fan --mix_type fan --cls_type linear
# ./run.sh --model mlphar --seed 5 --embeding_type fan --mix_type fan --cls_type linear

# ./run.sh --model mlphar --seed 1 --embeding_type linear --mix_type linear --cls_type linear  
# ./run.sh --model mlphar --seed 2 --embeding_type linear --mix_type linear --cls_type linear  
# ./run.sh --model mlphar --seed 3 --embeding_type linear --mix_type linear --cls_type linear  
# ./run.sh --model mlphar --seed 4 --embeding_type linear --mix_type linear --cls_type linear  
# ./run.sh --model mlphar --seed 5 --embeding_type linear --mix_type linear --cls_type linear  

# ./run.sh --model mlphar --seed 1 --embeding_type fan --mix_type linear --cls_type linear
# ./run.sh --model mlphar --seed 2 --embeding_type fan --mix_type linear --cls_type linear
# ./run.sh --model mlphar --seed 3 --embeding_type fan --mix_type linear --cls_type linear
# ./run.sh --model mlphar --seed 4 --embeding_type fan --mix_type linear --cls_type linear
# ./run.sh --model mlphar --seed 5 --embeding_type fan --mix_type linear --cls_type linear

# ./run.sh --model mlphar --seed 1 --embeding_type linear --mix_type fan --cls_type linear
# ./run.sh --model mlphar --seed 2 --embeding_type linear --mix_type fan --cls_type linear
# ./run.sh --model mlphar --seed 3 --embeding_type linear --mix_type fan --cls_type linear
# ./run.sh --model mlphar --seed 4 --embeding_type linear --mix_type fan --cls_type linear
# ./run.sh --model mlphar --seed 5 --embeding_type linear --mix_type fan --cls_type linear

# ./run.sh --model mlphar --seed 1 --embeding_type linear --mix_type linear --cls_type fan
# ./run.sh --model mlphar --seed 2 --embeding_type linear --mix_type linear --cls_type fan
# ./run.sh --model mlphar --seed 3 --embeding_type linear --mix_type linear --cls_type fan
# ./run.sh --model mlphar --seed 4 --embeding_type linear --mix_type linear --cls_type fan
# ./run.sh --model mlphar --seed 5 --embeding_type linear --mix_type linear --cls_type fan

# ./run.sh --model mlphar --seed 1 --embeding_type fan --mix_type fan --cls_type fan
# ./run.sh --model mlphar --seed 2 --embeding_type fan --mix_type fan --cls_type fan
# ./run.sh --model mlphar --seed 3 --embeding_type fan --mix_type fan --cls_type fan
# ./run.sh --model mlphar --seed 4 --embeding_type fan --mix_type fan --cls_type fan
# ./run.sh --model mlphar --seed 5 --embeding_type fan --mix_type fan --cls_type fan