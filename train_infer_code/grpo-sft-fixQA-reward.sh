# Note: If the grad_norm remains zero during training,
# please remove the `--offload_model true` parameter, or use `vllm==0.7.3`.

# cd videorag
# sh serve_retriever.sh
# cd ..

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
NPROC_PER_NODE=6 \
VIDEO_MAX_PIXELS=50176 \
FPS_MAX_FRAMES=16 \
swift rlhf \
    --rlhf_type grpo \
    --model root-path/rag-rl/output/v8-20251108-045916/checkpoint-800 \
    --external_plugins examples/train/grpo/plugin/plugin.py \
    --reward_funcs external_r1v_acc external_rag_format external_rag_prm\
    --reward_weights 1.0 1.0 0.15 \
    --use_vllm true \
    --vllm_mode server \
    --vllm_server_host 127.0.0.1 \
    --vllm_server_port 8000 \
    --attn_impl flash_attn \
    --vllm_device auto \
    --vllm_gpu_memory_utilization 0.9 \
    --train_type full \
    --torch_dtype bfloat16 \
    --dataset root-path/Video-RAGRL/riddle_rl3k_hyb-clue.json \
    --max_completion_length 500 \
    --num_train_epochs 5 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 4 \
    --learning_rate 3e-7 \
    --lr_scheduler_type 'cosine' \
    --gradient_accumulation_steps 2 \
    --eval_steps 200 \
    --save_steps 200 \
    --save_total_limit 15 \
    --logging_steps 1 \
    --output_dir root-path/ckpt-rl \
    --warmup_ratio 0.2 \
    --dataloader_num_workers 4 \
    --split_dataset_ratio 0.05 \
    --load_from_cache_file false \
    --eval_on_start false \
    --dataset_num_proc 4 \
    --num_generations 6 \
    --temperature 1.0 \
    --top_p 1.0 \
    --top_k 80 \
    --repetition_penalty 1.1 \
    --system examples/train/grpo/videorag_multimodal.txt \
    --deepspeed zero3 \
    --log_completions true \
    --num_iterations 1 \
    --beta 0.04 \
    --max_grad_norm 0.5 \
    --freeze_vit true \
    --stop_words "</search>" "</search>\n" "</search>\n\n" "</search>\n\n\n" "</search>\n\n\n\n" "</answer>" \
    --save_only_model true \
    --multi_turn_scheduler videorag \
    --max_turns 4 \
    --loss_scale videorag
