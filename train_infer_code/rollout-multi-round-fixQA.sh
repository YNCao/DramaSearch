CUDA_VISIBLE_DEVICES=7 \
swift rollout \
    --model root-path/rag-rl/output/v8-20251108-045916/checkpoint-800 \
    --use_async_engine false \
    --multi_turn_scheduler videorag \
    --max_turns 4 \
    --host 127.0.0.1 \
    --port 8000
