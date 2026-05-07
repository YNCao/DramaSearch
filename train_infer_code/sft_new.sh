#76GiB
CUDA_VISIBLE_DEVICES=0,1,2,3 \
swift sft \
    --model root-path/dataset/Qwen/Qwen3-8B \
    --train_type full \
    --dataset 'root-path/Video-RAGRL/riddle_sft3k.json' \
    --torch_dtype bfloat16 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 4 \
    --learning_rate 1e-5 \
    --gradient_accumulation_steps 2 \
    --eval_steps 100 \
    --save_steps 100 \
    --save_total_limit 2 \
    --logging_steps 5 \
    --max_length 8192 \
    --output_dir output \
    --system examples/train/grpo/videorag_multimodal.txt \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 4 \
    --loss_scale videorag \
    --save_only_model true \
