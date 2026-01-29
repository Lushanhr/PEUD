#!/bin/bash

# models=("noPrac" "NoIntere" "NoWonder")
# ("NoResidualFusion" "InterpretableResidualFusion" "NoSocialInterpretableResidualFusion")
# models=("InterpretableResidualFusion" "NoResidualFusion"  "NoSocialInterpretableResidualFusion")
models=("InterpretableResidualFusion")
# models=("StaticResidualFusion" "NoAdapt" "noPrac" "NoIntere" "NoWonder")
seeds=(2024)
# seeds=(2028 2024 2025 2026 2027)
lr=3e-4
bz=512
hiddendim=128
dropout=0.3
device=cuda:2
weightdecay=1e-5
du=13

# 设置最大并发数
MAX_JOBS=7

for model in "${models[@]}"; do
  for seed in "${seeds[@]}"; do
    
    # --- 核心修改逻辑开始 ---
    # 检查当前后台运行的任务数量 (-r 表示只统计 running 的任务)
    # 如果数量 >= MAX_JOBS，则暂停循环，每隔 5 秒检查一次
    while [ $(jobs -r | wc -l) -ge "$MAX_JOBS" ]; do
        echo "当前运行任务数已达 ${MAX_JOBS} 个，等待中..."
        sleep 5
    done
    # --- 核心修改逻辑结束 ---

    log_file="SMPD_log/${model}_seed${seed}_true128_forSHAP.log"
    echo "Starting ${model} with seed ${seed}, logging to ${log_file}"
    
    # 启动任务放入后台
    nohup python train.py \
        --model_id "$model" \
        --seed "$seed" \
        --lr "$lr" \
        --batch_size "$bz" \
        --device "$device" \
        --hidden_dim "$hiddendim" \
        --dropout "$dropout" \
        --weight_decay "$weightdecay" > "$log_file" 2>&1 &
    
    # 稍微等待一下，防止 log 文件创建冲突或瞬间负载过高
    sleep 15
  done
done

# 循环结束后，等待所有剩余的后台任务执行完毕
echo "所有任务已提交，等待剩余任务结束..."
wait
echo "All jobs finished."