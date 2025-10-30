#!/bin/bash
# 服务器2 - 单GPU顺序训练脚本 (nohup后台运行)
# 训练模型: T2, B, L (顺序执行)
# 预计时间: ~85小时 (约3.5天)
# 用法: nohup bash train_server2.sh > /root/autodl-tmp/MyMambaVision/server2_all.log 2>&1 &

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
echo "🖥️  服务器2 - 单GPU顺序训练"
echo "=========================================="
echo "训练模型: T2 → B → L"
echo "GPU: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "数据集: $DATA_DIR"
echo "总epochs: $EPOCHS (每个模型)"
echo "预计总时间: ~85小时 (约3.5天)"
echo "开始时间: $(date)"
echo "=========================================="

# 创建输出目录
mkdir -p $BASE_OUTPUT
mkdir -p $BASE_LOG

# 保存启动信息
echo "服务器2训练开始于: $(date)" > $BASE_OUTPUT/server2_status.txt
echo "训练模型: T2, B, L" >> $BASE_OUTPUT/server2_status.txt
echo "PID: $$" >> $BASE_OUTPUT/server2_status.txt

# ============================================
# 1. Tiny2模型 (mamba_vision_T2_router)
# ============================================
echo ""
echo ">>> [1/3] 训练 mamba_vision_T2_router"
echo "配置: depths=[1,3,11,4], dim=80, ~27M参数"
echo "Batch size: 128"
echo "------------------------------------------"
echo "开始时间: $(date)"

python -u train.py \
    --model mamba_vision_T2_router \
    --router-config $ROUTER_CONFIG \
    --data_dir $DATA_DIR \
    --output $BASE_OUTPUT/T2_router \
    --log_dir $BASE_LOG/T2_router \
    --w-entropy $W_ENTROPY \
    --w-load $W_LOAD \
    --w-kl $W_KL \
    --w-M $W_M \
    --kappa $KAPPA \
    --batch-size 128 \
    --epochs $EPOCHS \
    --lr $LR \
    --amp

T2_EXIT_CODE=$?
echo "完成时间: $(date)"
if [ $T2_EXIT_CODE -eq 0 ]; then
    echo "✅ Tiny2模型训练完成!"
else
    echo "❌ Tiny2模型训练失败! (退出码: $T2_EXIT_CODE)"
    echo "停止后续训练,请检查日志"
    exit $T2_EXIT_CODE
fi

# ============================================
# 2. Base模型 (mamba_vision_B_router)
# ============================================
echo ""
echo ">>> [2/3] 训练 mamba_vision_B_router"
echo "配置: depths=[3,3,10,5], dim=128, ~64M参数"
echo "Batch size: 64"
echo "------------------------------------------"
echo "开始时间: $(date)"

python -u train.py \
    --model mamba_vision_B_router \
    --router-config $ROUTER_CONFIG \
    --data_dir $DATA_DIR \
    --output $BASE_OUTPUT/B_router \
    --log_dir $BASE_LOG/B_router \
    --w-entropy $W_ENTROPY \
    --w-load $W_LOAD \
    --w-kl $W_KL \
    --w-M $W_M \
    --kappa $KAPPA \
    --batch-size 64 \
    --epochs $EPOCHS \
    --lr $LR \
    --amp

B_EXIT_CODE=$?
echo "完成时间: $(date)"
if [ $B_EXIT_CODE -eq 0 ]; then
    echo "✅ Base模型训练完成!"
else
    echo "❌ Base模型训练失败! (退出码: $B_EXIT_CODE)"
    echo "停止后续训练,请检查日志"
    exit $B_EXIT_CODE
fi

# ============================================
# 3. Large模型 (mamba_vision_L_router)
# ============================================
echo ""
echo ">>> [3/3] 训练 mamba_vision_L_router"
echo "配置: depths=[3,4,16,8], dim=196, ~92M参数"
echo "Batch size: 48"
echo "------------------------------------------"
echo "开始时间: $(date)"

python -u train.py \
    --model mamba_vision_L_router \
    --router-config $ROUTER_CONFIG \
    --data_dir $DATA_DIR \
    --output $BASE_OUTPUT/L_router \
    --log_dir $BASE_LOG/L_router \
    --w-entropy $W_ENTROPY \
    --w-load $W_LOAD \
    --w-kl $W_KL \
    --w-M $W_M \
    --kappa $KAPPA \
    --batch-size 48 \
    --epochs $EPOCHS \
    --lr $LR \
    --amp

L_EXIT_CODE=$?
echo "完成时间: $(date)"
if [ $L_EXIT_CODE -eq 0 ]; then
    echo "✅ Large模型训练完成!"
else
    echo "❌ Large模型训练失败! (退出码: $L_EXIT_CODE)"
    echo "Large失败于: $(date)" >> $BASE_OUTPUT/server2_status.txt
    exit $L_EXIT_CODE
fi

# ============================================
# 训练完成总结
# ============================================
echo ""
echo "=========================================="
echo "🎉 服务器2 - 所有模型训练完成!"
echo "=========================================="
echo "结束时间: $(date)"
echo ""
echo "📊 训练结果:"
echo "  - T2 (Tiny2): ✅ (bs=128 | ~27M参数)"
echo "  - B (Base):   ✅ (bs=64  | ~64M参数)"
echo "  - L (Large):  ✅ (bs=48  | ~92M参数)"
echo ""
echo "📁 输出目录: $BASE_OUTPUT/"
echo "📁 日志目录: $BASE_LOG/"
echo ""
echo "🔍 查看结果:"
echo "  ls -lh $BASE_OUTPUT/*/model_best.pth.tar"
echo "  TensorBoard: tensorboard --logdir $BASE_LOG --host 0.0.0.0 --port 6007"
echo "=========================================="

# 保存完成信息
echo "服务器2全部完成于: $(date)" >> $BASE_OUTPUT/server2_status.txt
echo "✅ T2, B, L 训练成功" >> $BASE_OUTPUT/server2_status.txt

# 发送完成通知(可选)
echo "🎊 服务器2训练完成! 查看结果: $BASE_OUTPUT/" | wall 2>/dev/null || true
