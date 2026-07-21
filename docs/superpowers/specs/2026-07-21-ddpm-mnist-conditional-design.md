# DDPM MNIST 条件生成项目设计文档

**日期**: 2026-07-21  
**框架**: PyTorch  
**目标**: 搭建完整神经网络项目架构，训练 DDPM 模型，使用 MNIST 数据集，实现输入类别生成对应数字图片。

---

## 1. 总体架构

项目采用 **纯 PyTorch 模块化结构**，核心思路是“把 DDPM 拆成三个独立层”：

1. **扩散过程层**（`diffusion/ddpm.py`）：负责前向加噪和反向去噪的数学逻辑，包括 `q_sample`、`p_sample`、完整采样链，不依赖具体网络结构。
2. **网络模型层**（`models/unet.py`）：实现带类别条件嵌入的 U-Net，只接收 `x`、`t`、`class_label`，输出预测噪声。
3. **应用脚本层**（`train.py`、`sample.py`）：把数据、扩散过程、网络、优化器组装起来，分别完成训练和推理。

### 目录结构

```
diffusion/
├── configs/
│   └── default.py          # 训练与采样超参
├── data/
│   └── mnist.py            # MNIST 数据加载与预处理
├── diffusion/
│   └── ddpm.py             # DDPM 前向/反向过程
├── models/
│   └── unet.py             # 条件 U-Net
├── utils/
│   └── checkpoint.py       # 模型保存/加载
├── train.py                # 训练入口
├── sample.py               # 推理入口
├── README.md
└── requirements.txt
```

---

## 2. 模块职责与接口

### 2.1 `configs/default.py`

集中管理所有超参数：

- `timesteps = 1000`
- `beta_schedule = "linear"`
- `image_size = 28`, `channels = 1`
- `num_classes = 10`, `class_embed_dim = 64`
- `batch_size = 128`, `epochs = 50`, `lr = 2e-4`
- `checkpoint_dir`, `device` 等

包含简单配置校验，例如 `image_size % 8 == 0`、`num_classes == 10`。

### 2.2 `models/unet.py`

实现一个轻量级 U-Net，结构包含：

- `TimeEmbedding`
- `ClassEmbedding`：把 0-9 的类别标签映射为向量，加到 time embedding 上
- 下采样-中间-上采样模块
- `ResidualBlock` 中把 time embedding 和 class embedding 注入

对外接口：

```python
def forward(self, x: Tensor, t: Tensor, c: Tensor) -> Tensor
# x: (B, 1, 28, 28)
# t: (B,)
# c: (B,)
```

### 2.3 `diffusion/ddpm.py`

封装 DDPM 算法：

- `__init__`：根据配置预计算 β、α、ᾱ 等
- `q_sample(x0, t, noise)`：前向加噪
- `p_losses(model, x0, t, c)`：计算预测噪声与真实噪声的 MSE
- `sample(model, shape, classes)`：从纯噪声逐步去噪生成图片

### 2.4 `data/mnist.py`

- 下载/加载 MNIST
- 归一化到 `[-1, 1]`
- 返回 `DataLoader`

### 2.5 `utils/checkpoint.py`

- `save_checkpoint(model, optimizer, epoch, path)`
- `load_checkpoint(model, optimizer, path)`（可选，用于断点续训）

### 2.6 `train.py`

- 解析配置
- 实例化 model、diffusion、optimizer
- 训练循环，打印每个 epoch 的平均 loss
- 保存最终模型到 `checkpoints/final.pt`

### 2.7 `sample.py`

- 加载训练好的模型
- 接收命令行类别参数，例如 `python sample.py --class 3 --num 8`
- 生成并保存图片到 `samples/`

---

## 3. 数据流

### 3.1 训练流程

1. `train.py` 读取 `configs/default.py`
2. 从 `data/mnist.py` 加载 MNIST，得到 `(image, label)` 对
3. 每个训练 step：
   - 随机采样时间步 `t ~ Uniform(0, T-1)`
   - `diffusion.q_sample(x0, t, noise)` 生成 `xt`
   - `model(xt, t, label)` 预测噪声
   - `p_losses` 计算 MSE Loss
   - 反向传播，更新 U-Net 参数
4. 每个 epoch 结束后打印平均 loss
5. 训练结束保存 `checkpoints/final.pt`

### 3.2 推理流程

1. `sample.py` 读取配置并加载 `checkpoints/final.pt`
2. 从标准高斯噪声生成 `xt`
3. 从 `t=T` 到 `t=0` 循环调用 `diffusion.p_sample(model, xt, t, class_label)`
4. 最终 `x0` 反归一化到 `[0, 1]` 并保存为图片

```
训练： x0, label  →  q_sample(xt,t)  →  model(xt,t,label)  →  loss  →  优化
推理： noise, label  →  循环 p_sample  →  x0  →  保存图片
```

---

## 4. 错误处理

### 4.1 训练阶段

- **设备检测**：自动选择 `cuda` / `mps` / `cpu`，并在 `train.py` 启动时打印当前 device
- **检查点目录**：`utils/checkpoint.py` 保存前自动 `os.makedirs(checkpoint_dir, exist_ok=True)`
- **配置校验**：`configs/default.py` 里加简单断言
- **NaN/Inf 检测**：训练时如果 loss 出现 NaN，打印警告并跳过该 batch

### 4.2 推理阶段

- **模型文件不存在**：`sample.py` 加载检查点时，如果文件不存在给出清晰提示
- **类别越界**：如果用户输入 `--class 10` 或负数，立即报错并提示合法范围 0-9
- **形状不匹配**：加载的检查点与当前配置不一致时提示

### 4.3 依赖说明

- `requirements.txt` 列出 `torch`、`torchvision`、`tqdm`、`Pillow`
- `README.md` 说明运行命令和目录约定

---

## 5. 测试与验证

不写 `pytest` 工程化测试，采用**轻量 sanity check**：

### 5.1 训练前验证

- `train.py` 启动时跑一次 shape test：
  - 用随机张量 `x=(2,1,28,28)`、`t=(2,)`、`c=(2,)` 过一遍 model
  - 确认输出形状与输入一致
  - 确认 `diffusion.q_sample` 输出形状正确

### 5.2 训练中验证

- 观察前几个 epoch 的 loss 是否从接近 1.0 左右开始下降
- 如果 loss 不下降或迅速 NaN，提示检查学习率/归一化/网络结构

### 5.3 训练后验证

- 运行 `sample.py` 生成每个数字 0-9 的样本
- 视觉检查生成结果是否与输入类别一致

### 5.4 后续可扩展

- 如需指标，可在 `sample.py` 里接入 FID 或简单像素级 MSE（本次不实现）

---

## 6. 决策记录

| 决策项 | 选择 | 理由 |
|--------|------|------|
| 框架 | PyTorch | 用户指定，生态最成熟 |
| 条件生成方式 | 基础类别嵌入 | 简单直接，适合学习 |
| 项目结构 | 纯 PyTorch 模块化 | 不引入额外依赖，职责清晰 |
| 训练日志/采样 | 最小版 | 只保留训练日志和最终模型 |
| 推理方式 | 独立脚本 | 训练与推理解耦 |
| 测试 | 轻量 sanity check | 不写 pytest，降低复杂度 |

---

## 7. 后续计划

设计文档审批通过后，调用 `writing-plans` skill 生成详细实现计划。
