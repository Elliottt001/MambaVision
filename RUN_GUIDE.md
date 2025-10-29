# MambaVision with ConceptMixer - 运行指南

本文档提供了在服务器上部署和运行带有 ConceptMixer 的 MambaVision 项目的详细步骤。

---

## 1. 部署与环境设置

您已经将项目打包为 `MyMambaVision.tar.gz` 并上传到服务器的 `/root/autodl-tmp/` 目录下。

### 1.1 登录并解压

首先，通过 SSH 登录到您的服务器：
```bash
ssh -p 21468 root@connect.westb.seetacloud.com
```

进入目标目录并解压项目文件：
```bash
cd /root/autodl-tmp
tar -xzvf MyMambaVision.tar.gz
cd MyMambaVision
```

### 1.2 设置 Python 环境

为了保持环境纯净，建议在虚拟环境中安装依赖。

```bash
# 创建一个新的虚拟环境
python3 -m venv venv

# 激活虚拟环境
source venv/bin/activate

# 安装所有必需的依赖包
pip install -r requirements.txt
```
*注意：每次重新登录服务器后，都需要重新执行 `source venv/bin/activate` 来激活环境。*

---

## 2. 运行训练

训练脚本 `train.py` 已经过修改，以支持 ConceptMixer 的配置。

### 2.1 训练命令示例

要启动一个使用 ConceptMixer 的训练任务，您需要：
- 指定我们新创建的 `mambavision_tiny_router` 模型。
- 通过 `--router-config` 参数提供路由配置文件。
- 指定您的数据集路径和输出目录。

以下是一个完整的训练命令示例：

```bash
# 确保您在项目根目录下的 mambavision 目录中
cd mambavision

# 运行训练脚本
python train.py \
    --model mambavision_tiny_router \
    --router-config ./configs/mamba_router.yaml \
    --data_dir /path/to/your/dataset \
    --output /root/autodl-tmp/MyMambaVision/output/mamba_router_exp1 \
    --log_dir /root/autodl-tmp/MyMambaVision/logs/mamba_router_exp1 \
    --w-entropy 1.0e-3 \
    --w-load 1.0e-3 \
    --w-kl 1.0e-3 \
    --w-M 1.0e-4 \
    --kappa 1.0 \
    --batch-size 128 \
    --epochs 100 \
    --lr 1e-3 \
    --amp
```

### 2.2 关键参数说明

- `--model mambavision_tiny_router`: **（必须）** 指定使用我们新创建的支持路由的模型。
- `--router-config ./configs/mamba_router.yaml`: **（必须）** 指定 ConceptMixer 的配置文件，其中定义了路由器的结构和行为。
- `--data_dir`: **（必须）** 您的 ImageNet 或其他数据集的路径。
- `--output`: 训练检查点（checkpoints）的保存路径。
- `--log_dir`: TensorBoard 日志的保存路径。
- `--w-entropy`, `--w-load`, `--w-kl`, `--w-M`: ConceptMixer 各项损失的权重，您可以根据实验需要进行调整。
- `--kappa`: KL 散度预算损失的目标值。
- `--amp`: 启用自动混合精度训练，以提高速度并减少显存占用。

---

## 3. 监控训练过程

您可以使用 TensorBoard 来实时监控训练过程，包括任务损失、ConceptMixer 的各项辅助损失以及内部状态的可视化。

### 3.1 启动 TensorBoard

在服务器上打开一个新的终端会话（或使用 `tmux`/`screen`），然后运行以下命令：

```bash
# 激活虚拟环境
cd /root/autodl-tmp/MyMambaVision
source venv/bin/activate

# 启动 TensorBoard，指向您在训练命令中设置的 log_dir
tensorboard --logdir /root/autodl-tmp/MyMambaVision/logs --bind_all
```
`--bind_all` 参数允许从任何 IP 地址访问 TensorBoard。

### 3.2 访问 TensorBoard

在您的本地浏览器中，访问 `http://<your_server_ip>:6006`。您将看到以下监控图表：
- **Scalars**:
  - `perf/`: 主要性能指标，如 `test_acc1`, `train_loss` 等。
  - `ConceptMixer_Loss/`: `entropy`, `load`, `kl`, `M` 四项辅助损失的变化。
  - `ConceptMixer/`: `avg_entropy`, `load_variance`, `M_norm` 等内部状态指标。
- **Images**:
  - `ConceptMixer/routing_heatmap`: 可视化路由权重矩阵的热图，帮助分析 token 是如何被分配到不同概念桶的。
- **Histograms**:
  - `ConceptMixer/bucket_loads`: 各个概念桶的负载分布直方图，用于评估负载均衡效果。

---

祝您实验顺利！
