#!/bin/bash

split_ratios=(0.01 0.1 1.0)
sampling_methods=("random")

export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1

generate_random_port() {
    while :; do
        PORT=$(((RANDOM % 63000) + 2000))
        ss -lpn | grep -q ":$PORT " || break
    done
    echo $PORT
}

# Train
for ratio in "${split_ratios[@]}"; do
    for method in "${sampling_methods[@]}"; do
        output_dir="checkpoints/finetune_ours_test_${ratio}/cpsc2018/data/finetune_data_base_linear_${ratio}_${method}/"
        log_dir="log/finetune_ours_test_${ratio}/cpsc2018/data/finetune_data_base_linear_${ratio}_${method}"

        rm -rf "$output_dir"

        PORT=$(generate_random_port)
        echo "Running CPSC2018 training with split_ratio: $ratio and sampling_method: $method on port: $PORT"
        torchrun --nnodes=1 --master_port=$PORT --nproc_per_node=1 run_class_finetuning.py \
            --dataset_dir datasets/ecg_datasets/CPSC2018_QRS/data \
            --output_dir "$output_dir" \
            --log_dir "$log_dir" \
            --model CLEAR_finetune_base \
            --finetune ./released_ckpt.pth \
            --trainable linear \
            --split_ratio "$ratio" \
            --sampling_method "$method" \
            --weight_decay 0.05 \
            --batch_size 256 \
            --lr 5e-3 \
            --update_freq 1 \
            --warmup_epochs 10 \
            --epochs 100 \
            --layer_decay 0.9 \
            --save_ckpt_freq 100 \
            --seed 0 \
            --is_binary \
            --nb_classes 9 \
            --world_size 1 \
            --atten_mask \
            --cls_token_num 12 \
            --mask_ratio 0
    done
done

# Test
for ratio in "${split_ratios[@]}"; do
    for method in "${sampling_methods[@]}"; do
        output_dir="checkpoints/finetune_ours_test_${ratio}/cpsc2018/data/finetune_data_base_linear_${ratio}_${method}/"
        log_dir="log/finetune_ours_test_${ratio}/cpsc2018/data/finetune_data_base_linear_${ratio}_${method}"

        PORT=$(generate_random_port)
        echo "Running CPSC2018 testing with split_ratio: $ratio and sampling_method: $method on port: $PORT"
        torchrun --nnodes=1 --master_port=$PORT --nproc_per_node=1 run_class_finetuning.py \
            --dataset_dir datasets/ecg_datasets/CPSC2018_QRS/data \
            --output_dir "$output_dir" \
            --log_dir "$log_dir" \
            --model CLEAR_finetune_base \
            --eval \
            --trainable linear \
            --split_ratio "$ratio" \
            --sampling_method "$method" \
            --batch_size 256 \
            --seed 0 \
            --is_binary \
            --nb_classes 9 \
            --world_size 1 \
            --atten_mask \
            --cls_token_num 12 \
            --mask_ratio 0
    done
done
