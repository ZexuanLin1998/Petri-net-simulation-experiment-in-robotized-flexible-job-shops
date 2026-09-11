# AGV FMS 智能调度系统（PNCN 模型）

[English](README_EN.md) | 简体中文

基于 **Petri 网图神经网络（PNCN, Petri-net-based Neural Network）** 的 AGV（自动导引车）柔性作业车间调度项目。核心模型 `models` 包以**二进制形式**（`.pyd`）分发，内部网络结构不可读，对外仅暴露简洁的调用接口。

---

## 1. 环境要求

| 项目 | 要求 |
|------|------|
| 操作系统 | Windows 10/11（64 位） |
| Python | **3.9.x**（模型二进制与 Python 3.9 绑定） |
| PyTorch | 2.x（CPU 版即可运行，GPU 可选） |
| 其他依赖 | 见 [requirements.txt](requirements.txt) |

## 2. 安装

```bash
# 建议使用虚拟环境
python -m venv venv
venv\Scripts\activate          # Windows

# 安装依赖
pip install -r requirements.txt
```

> ⚠️ `models` 包中的 `.pyd` 文件仅在 **64 位 Windows + Python 3.9** 环境下可用。其他环境需要重新编译（见第 8 节）。

## 3. 快速开始

### 3.1 构建模型

推荐使用统一接口 `pncn_api.build_model`：

```python
from pncn_api import build_model

model = build_model(
    num_classes=2,        # 输出类别数（库所/变迁数量）
    in_channel=4,         # 输入特征通道数（库所特征：m、x、target、delay）
    num_pnc_layers=5,     # PNC 层数
    hidden_channel=64,    # 隐藏层通道数
    expand_ratio=0.25,    # 通道扩展比例
)
```

也可以直接使用模型类：

```python
from models import PNCN, PNWrapper

model = PNCN(
    num_classes=2,
    in_channel=4,
    num_pnc_layers=5,
    hidden_channel=64,
    expand_ratio=0.25,
)
```

### 3.2 前向推理

`PNCN.forward` 的签名为：

```python
output = model(x, C_t_stack, C_stack, C_pre)
```

| 参数 | 说明 |
|------|------|
| `x` | 库所特征张量，形状 `[batch, num_places, in_channel]` |
| `C_t_stack` | 变迁-库所关联矩阵栈 |
| `C_stack` | 库所-变迁关联矩阵栈 |
| `C_pre` | 前置关联矩阵，用于动作掩码 |

### 3.3 使用 PNWrapper（推荐用于搜索/强化学习场景）

`PNWrapper` 把模型与 Petri 网矩阵绑定为一个整体：

```python
from pncn_api import PNWrapper

wrapper = PNWrapper(model, C_stack=C_stack, C_t_stack=C_t_stack, C_pre=C_pre)

# 迁移到计算设备（会同时移动模型与所有矩阵）
wrapper = wrapper.to(device)

# 前向：等价于 model(x, C_t_stack, C_stack, C_pre)，输出已 squeeze
out = wrapper(x)

# 运行中更新 Petri 网矩阵（例如搜索过程中网结构变化）
wrapper.set_C(new_C_stack, new_C_t_stack)
```

## 4. 模型训练

### 4.1 准备数据

训练数据为 `torch.save` 保存的数据集文件。默认从以下路径读取（可在 `train_agv_fms.py` 的 `Config.dirs` 中修改）：

```
./data/train_data/test/train_data_000-666_optimal/dataset
./data/train_data/test/train_data/dataset
./data/train_data/test/train_data_777_optimal/dataset
```

### 4.2 启动训练

```bash
python train_agv_fms.py
```

关键配置项（`train_agv_fms.py` 中的 `Config` 类）：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `seed` | 90 | 随机种子，保证实验可复现 |
| `num_classes` | 2 | 模型输出类别数 |
| `in_channel` | 4 | 输入特征维度 |
| `num_pnc_layers` | 5 | PNC 层数 |
| `hidden_channel` | 64 | 隐藏通道数 |
| `expand_ratio` | 0.25 | 通道扩展比例 |
| `batch_size` | 512 | 训练批次大小 |
| `epoch` | 5000 | 训练轮次 |
| `train_val_ratio` | [0.9, 0.1] | 训练/验证集划分比例，剩余为测试集 |
| `lr_range` | [1e-3] | 学习率 |
| `weight_decay` | 1e-4 | 权值衰减（正则系数） |
| `max_patience` | 8192 | 早停容忍次数 |
| `loss_fn` | SmoothL1Loss | 损失函数 |
| `device` | "cuda:0" | 计算设备；**无 GPU 请改为 `"cpu"`** |
| `pretrained_model_path` | None | 预训练模型路径，为空则从头训练 |

### 4.3 输出位置

- 模型权重：`./data/model/supervised_learning/<时间戳>/`
- 训练日志：`./log/vl/<时间戳>_111/`
- 可视化图表：`./figure/vl/`

## 5. 搜索调度（search_agv_fms.py）

基于训练好的模型执行调度搜索：

```bash
python search_agv_fms.py
```

该脚本依赖 `pn`（Petri 网环境）、`search`（搜索算法）、`value_based_rl`（价值强化模块）三个包，并需要 `gym` 库。

## 6. 项目结构

```
code/
├── models/                     # 核心模型包（二进制分发）
│   ├── __init__.py             # 公开接口：PNCN、PNWrapper
│   ├── pncn0127.*.pyd          # PNCN 主网络（二进制）
│   ├── attention.*.pyd         # 注意力模块（二进制）
│   ├── mlp.*.pyd               # 多层感知机（二进制）
│   └── pn_wrapper.*.pyd        # Petri 网包装器（二进制）
├── pncn_api.py                 # 对外统一接口层（仅签名与文档）
├── train_agv_fms.py            # 监督学习训练脚本
├── search_agv_fms.py           # 调度搜索脚本
├── supervised_learning/        # 训练循环、损失与评估
├── pn/                         # Petri 网环境（gym）
├── search/                     # 搜索算法
├── data_generate/              # 数据生成
├── data/                       # 数据集与模型权重
├── logger/                     # 日志工具
└── setup_build.py              # 模型包编译脚本（维护者用）
```

## 7. 常见问题（FAQ）

**Q1：报错 `ImportError: DLL load failed` 或 `.pyd` 无法加载？**
模型二进制与 Python 版本/平台绑定。请确认使用 **64 位 Windows + Python 3.9**，可用 `python -c "import sys; print(sys.version)"` 检查。

**Q2：训练报错 CUDA 不可用？**
将 `Config.device` 改为 `"cpu"`，或安装与显卡匹配的 CUDA 版 PyTorch（参见 [PyTorch 官网](https://pytorch.org/get-started/locally/)）。

**Q3：报错找不到数据集文件？**
检查 `Config.dirs` 中的路径是否与实际数据存放位置一致；数据可用 `data_generate` 模块生成。

**Q4：能否查看或修改模型内部结构？**
`models` 包以二进制形式保护内部实现，仅通过 `pncn_api.py` 暴露调用接口。如需调整超参数（层数、通道数等），通过接口参数即可完成，无需修改内部代码。

## 8. 面向维护者：重新编译模型包

修改模型结构后（源文件需从内部备份恢复至 `models/`），在项目根目录执行：

```bash
python setup_build.py build_ext --inplace --compiler=mingw32
```

构建成功后删除 `models/` 下的 `.py` 与 `.c` 中间文件，仅保留 `__init__.py` 与 `.pyd`。

## 9. 许可证

本项目仅限授权范围内使用。模型结构以二进制形式分发，未经许可不得逆向工程或再分发。
