import torch
import numpy as np
from tensorboardX import SummaryWriter
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
from PIL import Image

class TensorboardLogger(object):
    def __init__(self, log_dir):
        self.writer = SummaryWriter(logdir=log_dir)
        self.step = 0

    def set_step(self, step=None):
        if step is not None:
            self.step = step
        else:
            self.step += 1

    def update(self, head='scalar', step=None, **kwargs):
        for k, v in kwargs.items():
            if v is None:
                continue
            if isinstance(v, torch.Tensor):
                v = v.item()
            assert isinstance(v, (float, int))
            self.writer.add_scalar(head + "/" + k, v, self.step if step is None else step)

    def flush(self):
        self.writer.flush()
    
    def log_concept_mixer_stats(self, stats, step=None):
        """
        按原始规划记录 ConceptMixer 统计信息
        Args:
            stats: ConceptMixer 统计信息列表
            step: 训练步数
        """
        current_step = self.step if step is None else step
        
        if not stats:
            return
            
        # 1. 路由熵分析
        entropies = []
        load_variances = []
        
        for stat in stats:
            if 'R_tensor' in stat:
                R = stat['R_tensor']  # (B, n, k)
                
                # 计算路由熵
                R_prob = torch.softmax(R, dim=-1)
                entropy = -torch.sum(R_prob * torch.log(R_prob + 1e-8), dim=-1)  # (B, n)
                avg_entropy = torch.mean(entropy)
                entropies.append(avg_entropy.item())
                
                # 计算负载均衡指标
                bucket_loads = torch.sum(R_prob, dim=(0, 1))  # (k,)
                load_variance = torch.var(bucket_loads)
                load_variances.append(load_variance.item())
                
                # 记录桶负载分布直方图
                self.writer.add_histogram(
                    'ConceptMixer/bucket_loads', 
                    bucket_loads.cpu().numpy(), 
                    current_step
                )
        
        # 记录平均指标
        if entropies:
            self.writer.add_scalar('ConceptMixer/avg_entropy', np.mean(entropies), current_step)
        if load_variances:
            self.writer.add_scalar('ConceptMixer/load_variance', np.mean(load_variances), current_step)
            
        # 2. 概念图谱 M 矩阵可视化
        M_norms = []
        for stat in stats:
            if 'M_norm' in stat:
                # M_norm 已经是 float,不需要 .item()
                M_norms.append(stat['M_norm'])
                
        if M_norms:
            self.writer.add_scalar('ConceptMixer/M_norm', np.mean(M_norms), current_step)
            
        # 3. 可视化第一个概念图谱热图（如果有的话）
        if stats and 'R_tensor' in stats[0]:
            try:
                # 简化的热图可视化
                R_sample = stats[0]['R_tensor'][0]  # 取第一个样本 (n, k)
                
                # 创建热图
                fig, ax = plt.subplots(figsize=(8, 6))
                im = ax.imshow(R_sample.detach().cpu().numpy(), cmap='viridis', aspect='auto')
                ax.set_title('ConceptMixer Routing Weights')
                ax.set_xlabel('Buckets')
                ax.set_ylabel('Tokens')
                plt.colorbar(im)
                
                # 转换为图像并记录
                buf = BytesIO()
                plt.savefig(buf, format='png', bbox_inches='tight', dpi=100)
                buf.seek(0)
                img = Image.open(buf)
                img_array = np.array(img)
                plt.close()
                
                # 转换为 CHW 格式
                if len(img_array.shape) == 3:
                    img_array = img_array.transpose(2, 0, 1)
                
                self.writer.add_image('ConceptMixer/routing_heatmap', img_array, current_step)
                
            except Exception as e:
                # 如果可视化失败，记录一个标量
                self.writer.add_scalar('ConceptMixer/visualization_error', 1.0, current_step)
                
    def log_concept_mixer_losses(self, losses, step=None):
        """
        按原始规划记录 ConceptMixer 损失
        Args:
            losses: 损失字典 {'entropy': ..., 'load': ..., 'kl': ..., 'M': ...}
            step: 训练步数
        """
        current_step = self.step if step is None else step
        
        for loss_name, loss_value in losses.items():
            if isinstance(loss_value, torch.Tensor):
                loss_value = loss_value.item()
            self.writer.add_scalar(f'ConceptMixer_Loss/{loss_name}', loss_value, current_step)