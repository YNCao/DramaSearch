#!/bin/bash

# 配置参数，方便后续修改
SCRIPT="parallel_multi_turn_infer.py"
NAME='zhen_huan_zhuan'
# 定义合并后的日志文件名（包含name值）
MERGED_LOG="merged_${NAME}_logs.log"
# 单个GPU日志的前缀
LOG_PREFIX="log_gpu"

# 先删除旧的合并日志和单个日志（避免残留）
rm -f $MERGED_LOG ${LOG_PREFIX}*.log

# 启动4个绑定不同GPU的程序，后台运行并输出到各自日志
CUDA_VISIBLE_DEVICES=0 python $SCRIPT --model_name 'root-path/ckpt-rl/v4-20251108-072010/checkpoint-700' --name $NAME > ${LOG_PREFIX}0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python $SCRIPT --model_name 'root-path/ckpt-rl/v4-20251108-072010/_checkpoint-400' --name $NAME > ${LOG_PREFIX}1.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 python $SCRIPT --model_name 'root-path/rag-rl/output/v8-20251108-045916/checkpoint-800' --name $NAME > ${LOG_PREFIX}2.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 python $SCRIPT --model_name 'root-path/dataset/Qwen/Qwen3-8B' --name $NAME > ${LOG_PREFIX}3.log 2>&1 &

echo "4个程序已启动，分别绑定GPU 0-3..."
echo "等待所有程序执行完毕，即将合并日志..."

# 等待所有后台程序执行完成
wait

echo "所有程序执行完毕，开始合并日志..."

# 拼接所有单个GPU日志到合并日志（可按0-3顺序拼接）
cat ${LOG_PREFIX}0.log ${LOG_PREFIX}1.log ${LOG_PREFIX}2.log ${LOG_PREFIX}3.log > $MERGED_LOG

# （可选）在合并日志末尾添加时间戳，标记合并完成
echo -e "\n===== 所有日志合并完成，合并时间：$(date) =====" >> $MERGED_LOG

# 删除单个GPU日志文件
rm -f ${LOG_PREFIX}0.log ${LOG_PREFIX}1.log ${LOG_PREFIX}2.log ${LOG_PREFIX}3.log

echo "操作完成！合并后的日志文件：$MERGED_LOG"
