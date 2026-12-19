# Microscopic Remaining Oil Dynamic Evolution

基于动静双模态融合与达西定律物理约束的混合神经网络，实现微观剩余油时间序列动态演变预测。

## 模型设计
- **静态端（CNN3D）**：提取孔隙结构与剩余油空间分布特征（自适应池化支持 256×256×64 等尺寸）。
- **动态端（BiLSTM）**：捕捉玻璃刻蚀驱替时序（统一 30 个时间步，注入压力 / 含水率 / PV 等）。
- **特征融合 + 通道注意力**：拼接 1024 维融合特征并自适应加权关键通道。
- **达西定律物理修正**：v = (K / μ) ∇P，速度输出软约束；复合损失 = 预测误差 + λ·Darcy 一致性。
- **输出**：剩余油饱和度（∈[0,1]）、渗流速度（≥0）、动静态转换概率。

## 预处理
- `static_image_preprocess(volume, target_shape=(256,256,64))`
  - 灰度标准化 → 异常裁剪 → 三线性插值到目标体素，输出张量形状 `(1, D, H, W)`.
- `dynamic_time_series_preprocess(sequence, target_steps=30)`
  - 线性插值补缺失 → 对齐 30 步 → 每特征 Min-Max 归一化。
- `pair_modalities(static_features, dynamic_features, similarity_matrix=None)`
  - 按孔隙结构相似性（可选相似度矩阵）配对动静态样本。

## 快速开始
```python
import torch
from microscopic_remaining_oil_dynamic_evolution.model import FusionModel, PhysicalConstraintLoss

model = FusionModel(static_channels=1, dynamic_features=5, physics_weight=0.05)
criterion = PhysicalConstraintLoss(lambda_darcy=0.05)

static_volume = torch.randn(4, 1, 64, 128, 128)      # 3D 图像
dynamic_seq = torch.randn(4, 30, 5)                  # 时序特征
permeability = torch.full((4, 1), 0.2)
viscosity = torch.full((4, 1), 1.0)
pressure_grad = torch.full((4, 1), 0.5)
targets = {
    "saturation": torch.rand(4, 1),
    "velocity": torch.rand(4, 1),
    "transition_prob": torch.rand(4, 1),
}

outputs = model(static_volume, dynamic_seq, permeability, viscosity, pressure_grad)
loss = criterion(outputs, targets, permeability, viscosity, pressure_grad)
loss.backward()
```

## 测试
```bash
python -m unittest discover
```

## 单步饱和度评估：和“不变”预测相比是否更好？

保存每次实验实际相邻帧的标量饱和度（0～1）和模型预测值，按 [CSV 示例](examples/persistence_demo.csv) 的表头整理。在仓库根目录执行以下命令即可生成 JSON；只用 Python 标准库，不加载训练环境。

```sh
python scripts/evaluate_persistence.py examples/persistence_demo.csv --split test
```

每行代表同一实验的 `frame=t` 到 `t+1`。持久性基线直接用 `saturation_t` 预测下一帧，和 `prediction` 对同一 `saturation_next` 计算 MAE、MSE。程序按实验分别列出结果、按预测步汇总（micro），并对各实验的指标等权取平均（macro）。输入行可打乱，缺少的预测步不补、不跨实验拼接。

先按完整实验划分训练、验证与测试，再生成窗口。若要排查划分重叠，应把所有分区记录放在同一份 CSV，实验编号跨分区、重复编号/帧或相邻帧实值不一致都会报错。该检查不验证训练过程是否看过测试数据。用验证集选择参数，再固定模型评估测试集。示例为演示数据，不是实验结果；该工具评估标量预测精度，不衡量像素级误差或质量守恒。
