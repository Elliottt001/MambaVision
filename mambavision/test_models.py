#!/usr/bin/env python3
"""
测试所有router模型是否正确注册
运行方式: python test_models.py
"""

import sys
sys.path.insert(0, '/root/autodl-tmp/MyMambaVision/mambavision')

from models import create_model
from models.registry import list_models

print("=" * 60)
print("检查注册的模型")
print("=" * 60)

# 列出所有注册的模型
all_models = list_models()
router_models = [m for m in all_models if 'router' in m.lower()]

print(f"\n✅ 总共注册了 {len(all_models)} 个模型")
print(f"✅ 其中包含 'router' 的模型有 {len(router_models)} 个:\n")

for model in sorted(router_models):
    print(f"  - {model}")

print("\n" + "=" * 60)
print("测试目标模型")
print("=" * 60)

target_models = [
    'mamba_vision_T_router',
    'mamba_vision_T2_router', 
    'mamba_vision_S_router',
    'mamba_vision_B_router',
    'mamba_vision_L_router',
    'mamba_vision_L2_router'
]

print()
for model_name in target_models:
    try:
        # 尝试创建模型
        model = create_model(model_name, num_classes=1000)
        param_count = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"✅ {model_name:30s} - {param_count:.1f}M 参数")
    except Exception as e:
        print(f"❌ {model_name:30s} - 失败: {e}")

print("\n" + "=" * 60)
print("完成!")
print("=" * 60)
