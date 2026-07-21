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
