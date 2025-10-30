#!/bin/bash
# 服务器1 - 单GPU顺序训练脚本 (nohup后台运行)
# 训练模型: T, S, L2 (顺序执行)
# 预计时间: ~82小时 (约3.4天)
# 用法: nohup bash train_server1.sh > /root/autodl-tmp/MyMambaVision/server1_all.log 2>&1 &

# ⚠️ 强制清除分布式训练环境变量 (防止多进程启动)
unset WORLD_SIZE
unset LOCAL_RANK
unset RANK
unset MASTER_ADDR
unset MASTER_PORT

# 明确指定使用第一张GPU
export CUDA_VISIBLE_DEVICES=0

# 激活conda环境 (如果不在base环境)
# source ~/miniconda3/etc/profile.d/conda.sh
# conda activate mambavision

# 数据集路径 (相对于mambavision目录)
DATA_DIR="../datasets"
BASE_OUTPUT="/root/autodl-tmp/MyMambaVision/output"
BASE_LOG="/root/autodl-tmp/MyMambaVision/logs"
ROUTER_CONFIG="./configs/mamba_router.yaml"

# ConceptMixer损失权重
W_ENTROPY=1.0e-3
W_LOAD=1.0e-3
W_KL=1.0e-3
W_M=1.0e-4
KAPPA=1.0

# 训练配置
EPOCHS=100
LR=1e-3

echo "=========================================="
echo "🖥️  服务器1 - 单GPU顺序训练"
echo "=========================================="
echo "训练模型: T → S → L2"
echo "GPU: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "数据集: $DATA_DIR"
echo "总epochs: $EPOCHS (每个模型)"
echo "预计总时间: ~82小时 (约3.4天)"
echo "开始时间: $(date)"
echo "=========================================="

# 创建输出目录
mkdir -p $BASE_OUTPUT
mkdir -p $BASE_LOG

# 保存启动信息
echo "服务器1训练开始于: $(date)" > $BASE_OUTPUT/server1_status.txt
echo "训练模型: T, S, L2" >> $BASE_OUTPUT/server1_status.txt
echo "PID: $$" >> $BASE_OUTPUT/server1_status.txt

# ============================================
# 1. Tiny模型 (mamba_vision_T_router)
# ============================================
echo ""
echo ">>> [1/3] 训练 mamba_vision_T_router"
echo "配置: depths=[1,3,8,4], dim=80, ~23M参数"
echo "Batch size: 128"
echo "------------------------------------------"
echo "开始时间: $(date)"

python -u train.py \
    --model mamba_vision_T_router \
    --router-config $ROUTER_CONFIG \
    --data_dir $DATA_DIR \
    --output $BASE_OUTPUT/T_router \
    --log_dir $BASE_LOG/T_router \
    --w-entropy $W_ENTROPY \
    --w-load $W_LOAD \
    --w-kl $W_KL \
    --w-M $W_M \
    --kappa $KAPPA \
    --batch-size 128 \
    --epochs $EPOCHS \
    --lr $LR \
    --amp

T_EXIT_CODE=$?
echo "完成时间: $(date)"
if [ $T_EXIT_CODE -eq 0 ]; then
    echo "✅ Tiny模型训练完成!"
else
    echo "❌ Tiny模型训练失败! (退出码: $T_EXIT_CODE)"
    echo "停止后续训练,请检查日志"
    exit $T_EXIT_CODE
fi

# ============================================
# 2. Small模型 (mamba_vision_S_router)
# ============================================
echo ""
echo ">>> [2/3] 训练 mamba_vision_S_router"
echo "配置: depths=[3,3,7,5], dim=96, ~35M参数"
echo "Batch size: 96"
echo "------------------------------------------"
echo "开始时间: $(date)"

python -u train.py \
    --model mamba_vision_S_router \
    --router-config $ROUTER_CONFIG \
    --data_dir $DATA_DIR \
    --output $BASE_OUTPUT/S_router \
    --log_dir $BASE_LOG/S_router \
    --w-entropy $W_ENTROPY \
    --w-load $W_LOAD \
    --w-kl $W_KL \
    --w-M $W_M \
    --kappa $KAPPA \
    --batch-size 96 \
    --epochs $EPOCHS \
    --lr $LR \
    --amp

S_EXIT_CODE=$?
echo "完成时间: $(date)"
if [ $S_EXIT_CODE -eq 0 ]; then
    echo "✅ Small模型训练完成!"
else
    echo "❌ Small模型训练失败! (退出码: $S_EXIT_CODE)"
    echo "停止后续训练,请检查日志"
    exit $S_EXIT_CODE
fi

# ============================================
# 3. Large2模型 (mamba_vision_L2_router)
# ============================================
echo ""
echo ">>> [3/3] 训练 mamba_vision_L2_router"
echo "配置: depths=[3,4,20,8], dim=196, ~100M参数"
echo "Batch size: 48"
echo "------------------------------------------"
echo "开始时间: $(date)"

python -u train.py \
    --model mamba_vision_L2_router \
    --router-config $ROUTER_CONFIG \
    --data_dir $DATA_DIR \
    --output $BASE_OUTPUT/L2_router \
    --log_dir $BASE_LOG/L2_router \
    --w-entropy $W_ENTROPY \
    --w-load $W_LOAD \
    --w-kl $W_KL \
    --w-M $W_M \
    --kappa $KAPPA \
    --batch-size 48 \
    --epochs $EPOCHS \
    --lr $LR \
    --amp

L2_EXIT_CODE=$?
echo "完成时间: $(date)"
if [ $L2_EXIT_CODE -eq 0 ]; then
    echo "✅ Large2模型训练完成!"
else
    echo "❌ Large2模型训练失败! (退出码: $L2_EXIT_CODE)"
    echo "Large2失败于: $(date)" >> $BASE_OUTPUT/server1_status.txt
    exit $L2_EXIT_CODE
fi

# ============================================
# 训练完成总结
# ============================================
echo ""
echo "=========================================="
echo "🎉 服务器1 - 所有模型训练完成!"
echo "=========================================="
echo "结束时间: $(date)"
echo ""
echo "📊 训练结果:"
echo "  - T (Tiny):    ✅ (bs=128 | ~23M参数)"
echo "  - S (Small):   ✅ (bs=96  | ~35M参数)"
echo "  - L2 (Large2): ✅ (bs=48  | ~100M参数)"
echo ""
echo "📁 输出目录: $BASE_OUTPUT/"
echo "📁 日志目录: $BASE_LOG/"
echo ""
echo "🔍 查看结果:"
echo "  ls -lh $BASE_OUTPUT/*/model_best.pth.tar"
echo "  TensorBoard: tensorboard --logdir $BASE_LOG --host 0.0.0.0 --port 6007"
echo "=========================================="

# 保存完成信息
echo "服务器1全部完成于: $(date)" >> $BASE_OUTPUT/server1_status.txt
echo "✅ T, S, L2 训练成功" >> $BASE_OUTPUT/server1_status.txt

# 发送完成通知(可选)
echo "🎊 服务器1训练完成! 查看结果: $BASE_OUTPUT/" | wall 2>/dev/null || true
