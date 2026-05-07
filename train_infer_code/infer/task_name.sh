#!/bin/bash
SCRIPT="task-fixacc.py"

#MODEL0="root-path/ckpt-rl/v4-20251108-072010/checkpoint-700"
#MODEL1="root-path/ckpt-rl/v4-20251108-072010/_checkpoint-400"
#MODEL2="root-path/rag-rl/output/v8-20251108-045916/checkpoint-800"
MODEL="root-path/dataset/Qwen/Qwen3-8B"
#MODEL4="root-path/ckpt-rl/v18-20251112-024021/checkpoint-600"
NAME0="ren_shi_jian"
NAME1="zhen_huan_zhuan"
NAME2="kuang_biao"
NAME3="huan_le_song"
NAME4="san_ti"
CUDA_VISIBLE_DEVICES=0 python $SCRIPT --model_name $MODEL --name $NAME0 &
CUDA_VISIBLE_DEVICES=1 python $SCRIPT --model_name $MODEL --name $NAME1 &
CUDA_VISIBLE_DEVICES=2 python $SCRIPT --model_name $MODEL --name $NAME2 &
CUDA_VISIBLE_DEVICES=3 python $SCRIPT --model_name $MODEL --name $NAME3 &
CUDA_VISIBLE_DEVICES=4 python $SCRIPT --model_name $MODEL --name $NAME4 &


