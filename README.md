# DDPM MNIST Conditional Generation

使用 PyTorch 实现的类别条件 DDPM，在 MNIST 数据集上训练，输入类别即可生成对应数字图片。

## 项目结构

- `configs/default.py`: 超参数配置
- `data/mnist.py`: MNIST 数据加载
- `models/unet.py`: 条件 U-Net
- `diffusion/ddpm.py`: DDPM 扩散过程
- `utils/checkpoint.py`: 检查点工具
- `train.py`: 训练脚本
- `sample.py`: 推理脚本

## 训练

```bash
python train.py
```

训练完成后，模型保存在 `checkpoints/final.pt`。

## 推理

```bash
python sample.py --class 3 --num 8 --out samples/
```

生成 8 张数字 3 的图片并保存到 `samples/` 目录。

默认加载 `checkpoints/best.pt`，如需指定其他检查点：

```bash
python sample.py --class 3 --checkpoint checkpoints/final.pt --out samples/
```

## 验证

训练完成后，运行以下命令可生成所有类别的样本：

```bash
for i in {0..9}; do python sample.py --class $i --num 8 --out samples; done
```

## 实现说明

- 框架：PyTorch
- 条件方式：类别嵌入 + 时间嵌入注入 ResBlock
- 图片归一化范围：`[-1, 1]`
- 训练时不生成中间样本，保存最终模型 `checkpoints/final.pt` 和最优模型 `checkpoints/best.pt`
