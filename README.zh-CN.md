# 单通道喷雾气液两相测速

本目录可以独立使用。已有权重时直接运行 `measure.py`。需要自行训练时先运行 `prepare.py` 和 `train.py`。源码包不含权重、实验图像、论文验证、消融或绘图程序。完整的参数与输出列见 [English README](README.md)。

## 安装

在本目录打开命令行，使用独立 Python 3.10 环境。如需 GPU，先安装与本机匹配的 PyTorch 2.5.0。OpenCV 只保留带 contrib 模块的版本，DeepFlow 依赖其中的 optflow。

```bat
python -m pip install -r requirements.txt
python measure.py --help
```

## 处理混合图像

每个文件夹只放同一工况同一次采集的 8 位灰度图。文件名统一前缀，最后四位为连续帧号。0000 和 0001 组成一对，0002 和 0003 组成下一对。允许从任意偶数帧开始。目录中缺帧、重号、奇数帧开头或末尾缺一帧都会停止。输出目录需尚未创建。

```bat
python measure.py --frames data/mixed --weights weights/best.pt --dt-us 20 --um-per-pixel 55.4 --out results/run01
python measure.py --frames data/mixed --weights weights/best.pt --masks-only --out results/masks
```

第一条运行完整测速，第二条只输出掩膜。示例使用 3.5 kPa 的双曝光间隔。原实验 0.5、1.0、1.5 kPa 取 60 µs，2.0、2.5 kPa 取 40 µs，3.0、3.5 kPa 取 20 µs。其他实验请填写实际的帧内时间差和物面标定值。

- `mask_*.png` 中白色代表液相。气相采用逐窗口局部均值填充，同一像素在不同窗口中可以有不同填充值。
- `pair_*.npz` 保存液相轨迹 `tracks`、气相原生矢量 `gas` 和逐轨迹位置的气相估计 `local`。位移单位为像素。乘以物面标定值（µm/px）再除以双曝光间隔（µs）得到 m/s。
- `fields.npz` 中 `paired_liquid_ms` 和 `paired_gas_ms` 用同一网格、同一批曝光对计算。`liquid_minus_gas_ms` 为液相减气相，最后一维依次为向右和向下的分量，单位为 m/s。
- 平均场先算每对曝光的格内均值，再对有观测的曝光对等权平均。独立气相场至少要有 30 对有效曝光。只运行几对时可先看单对文件。无效速度为 NaN，不应当作零速度。
- `run.json` 记录输入文件名、权重哈希和换算参数。请勿将带有个人采集信息的运行结果直接上传。

## 自行训练

将纯液相和纯气相分别放在 `data/source/oil/0.5_img` 和 `data/source/gas/0.5_img` 等工况子目录。每组图像从 0000 开始。默认七工况各取前 200 对做训练，再取 25 对用于选取最佳权重，剩余图像不参与。每个区间内将气相曝光对随机错开，同一对的两个曝光保持原顺序。

```bat
python prepare.py --raw data/source --out data/prepared
python train.py --data data/prepared --out runs/run01 --epochs 24 --batch-size 2 --num-workers 2 --seed 42
python measure.py --frames data/mixed --weights runs/run01/best.pt --dt-us 20 --out results/trained
```

标签灰度阈值为 40，训练时去除小于 9 像素的连通域。推理概率阈值为 0.5，填补封闭孔洞后去除小于 4 像素的连通域。液相追迹使用 16–8000 像素的连通域。小于追迹面积的液相仍可能干扰气相相关峰，因此气相使用追迹筛选前的掩膜。训练目标为加权二元交叉熵与软 Dice 损失之和。选权重时计算每个工况的 Dice，再对工况等权平均。
