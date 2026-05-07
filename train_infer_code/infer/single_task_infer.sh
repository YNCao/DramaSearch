#!/bin/bash
SCRIPT="task-tool.py"

#MODEL="root-path/ckpt-rl/v4-20251108-072010/checkpoint-700"
#MODEL="root-path/ckpt-rl/v4-20251108-072010/_checkpoint-400"
#MODEL="root-path/rag-rl/output/v8-20251108-045916/checkpoint-800"
#MODEL="root-path/dataset/Qwen/Qwen3-8B"
#MODEL="root-path/dataset/Qwen/Qwen3-32B"
# MODEL="root-path/dataset/search-r1/"
MODEL="root-path/Video_ckpt/Qwen2.5-7B-Instruct"
CUDA_VISIBLE_DEVICES=0 python $SCRIPT --model_name $MODEL
