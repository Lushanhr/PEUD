#!/bin/bash
# models=("NoResidualFinalModel" "NoSocialFinalModel" "FinalModel")
# models=("NoResidualFusion" "InterpretableResidualFusion" "NoSocialInterpretableResidualFusion")
# models=("noPrac" "NoIntere" "NoWonder" "NoResidualFusion" "InterpretableResidualFusion" "NoSocialInterpretableResidualFusion" )
models=("StaticResidualFusion" "NoAdapt" "noPrac" "NoIntere" "NoWonder" "InterpretableResidualFusion" "NoResidualFusion" "NoSocialInterpretableResidualFusion")
seeds=(2024 2025 2026 2027 2028) 
lr=1e-3
bz=128
hiddendim=64
dropout=0.3
device=cuda:3
weightdecay=1e-5
du=8

for model in "${models[@]}"; do
  for seed in "${seeds[@]}"; do
    log_file="ICIP_log/${model}_seed${seed}.log"
    echo "Starting ${model} with seed ${seed}, logging to ${log_file}"
    nohup python train.py --model_id "$model" --seed "$seed" --lr "$lr" --batch_size "$bz" --device "$device" --hidden_dim "$hiddendim" --dropout "$dropout" --weight_decay "$weightdecay" --du "$du"> "$log_file" 2>&1 &
    sleep 5 # 等待 15 秒再启下一个
  done
done

echo "All jobs started."