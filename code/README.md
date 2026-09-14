# AGV FMS 智能调度系统（PNCN 模型）

[English](README_EN.md) | 简体中文

基于 **Petri 网图神经网络（PNCN, Petri-net-based Neural Network）** 的 AGV（自动导引车）柔性作业车间调度项目。核心模型 `models` 包以**二进制形式**（`.pyd`）分发，内部网络结构不可读，对外仅暴露简洁的调用接口。

---

## 1. 流程总览

```mermaid
flowchart LR
    A["① 构建 Petri 网<br/>文本文件 / JSON 场景描述"] --> B["② 保存网结构<br/>C_pre.csv / C_post.csv / places_info.csv"]
    B --> C["③ 状态空间枚举<br/>前向遍历 + 反向求值"]
    C --> D["④ 构建数据集<br/>PNDataset → dataset 文件"]
    D --> E["⑤ 模型训练<br/>train_agv_fms.py"]
    E --> F["⑥ 输出<br/>模型权重 / 日志 / 图表"]
```

数据生成的核心思想：在给定的定时 Petri 网上**枚举全部可达状态**，再用反向遍历（动态规划）为每个状态计算出**最优代价标签**（`Q`：状态-动作值；`h`：最优剩余代价；`p`：最优贪心策略），最后打包成监督学习数据集，用于训练 PNCN 模型拟合这些最优值。

## 2. 环境要求

| 项目 | 要求 |
|------|------|
| 操作系统 | Windows 10/11（64 位） |
| Python | **3.9.x**（模型二进制与 Python 3.9 绑定） |
| PyTorch | 2.x（CPU 版即可运行，GPU 可选） |
| 其他依赖 | 见 [requirements.txt](requirements.txt) |

## 3. 安装

```bash
# 建议使用虚拟环境
python -m venv venv
venv\Scripts\activate          # Windows

# 安装依赖
pip install -r requirements.txt
pip install graphviz           # 数据生成模块 train_data_generate.py 依赖 graphviz
```

> ⚠️ `models` 包中的 `.pyd` 文件仅在 **64 位 Windows + Python 3.9** 环境下可用。其他环境需要重新编译（见第 10 节）。

> 💡 数据集枚举是**穷举式**的，状态数随 AGV 数量与订单规模指数增长。首次使用建议用小规模算例（如示例中的 1 台 AGV、少量订单）验证流程。

## 4. 快速开始：构建与调用模型

### 4.1 构建模型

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

### 4.2 前向推理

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

### 4.3 使用 PNWrapper（推荐用于搜索/强化学习场景）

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

## 5. 数据集生成

### 5.1 第一步：构建 Petri 网

有两种方式得到一个 `TimedPNEnv`（定时 Petri 网环境）实例。

**方式 A：从文本文件读取（推荐入门）**

项目自带示例文件位于 `data/train_data/test/`，共 7 个文件：

| 文件 | 内容 |
|------|------|
| `c.pre.txt` | 前置关联矩阵 C_pre，形状 `[库所数, 变迁数]` |
| `c.post.txt` | 后置关联矩阵 C_post，形状 `[库所数, 变迁数]` |
| `place_names.txt` | 库所名称列表 |
| `transition_names.txt` | 变迁名称列表 |
| `m0.txt` | 初始标识 m_0（长度 = 库所数） |
| `m_target.txt` | 目标标识 m_target（长度 = 库所数） |
| `delay.txt` | 每个库所的延时（长度 = 库所数） |

按 `generate_template.py` 中的方式加载：

```python
from pn.timed_pn_env import TimedPNEnv

class CustomizedTimePN(TimedPNEnv):
    def cost_fn(self, m, timesteps, transitions):
        return timesteps        # 每步代价 = 经历的时间

path = "./data/train_data/test"        # 存放上述 7 个 txt 的目录
pn = CustomizedTimePN.timed_petri_net_input(path)
```

**方式 B：从 JSON 场景描述生成**

如果已知厂区路网、工序与订单信息，可用 `data_generate/generate_pn.py` 自动构建整个 Petri 网（含路网子网、任务子网与防碰撞控制库所）。

编写场景 JSON（字段名为中文，示例见下表）：

```json
{
    "路网节点": ["0", "1", "2", "3", "4", "5"],
    "路网连接": {
        "0": ["1"], "1": ["0", "2"], "2": ["1", "3"],
        "3": ["2", "4"], "4": ["3", "5"], "5": ["4"]
    },
    "工序描述": [[0, 1], [1, 0]],
    "装载站所在节点": "0",
    "卸载站所在节点": "5",
    "机器所在节点": ["2", "3"],
    "AGV所在初始节点": ["0"],
    "订单个数": [1, 1],
    "机器加工时间": [4, 5],
    "装卸载时间": 1
}
```

| 字段 | 说明 |
|------|------|
| `路网节点` | 厂区路网节点名列表（字符串） |
| `路网连接` | 路网邻接表（无向/双向时两个方向都要写） |
| `工序描述` | 每种工件的工序序列，元素为**机器下标**（从 0 开始，对应 `机器所在节点`） |
| `装载站所在节点` / `卸载站所在节点` | 装载站 / 卸载站所在的路网节点名 |
| `机器所在节点` | 每台机器所在的路网节点名（下标 = 机器编号） |
| `AGV所在初始节点` | 每台 AGV 的初始路网节点名 |
| `订单个数` | 每种工件的订单数量 |
| `机器加工时间` | 每台机器的加工时间 |
| `装卸载时间` | AGV 装载/卸载耗时 |

生成：

```python
from data_generate.generate_pn import generate_pn_from_json

C_pre, C_post, place_names, m_0, m_target, delay, transition_names = \
    generate_pn_from_json("./data/agv_fms/1.json")

pn = CustomizedTimePN(
    C_pre=C_pre, C_post=C_post,
    place_names=place_names, transition_names=transition_names,
    m_0=m_0, m_target=m_target, delay=delay,
)
```

> `generate_pn_from_json` 还有可选参数 `apf=True`，会在 `./data/agv_fms/apf/` 下额外输出人工势场法（APF）搜索所需的势场文件，仅在运行 `search_agv_fms.py` 的 APF 搜索时需要。

### 5.2 第二步：保存网结构文件

```python
from data_generate.save_pn_as_files import save_pn_as_files

out_dir = "./data/train_data/my_case/case1"
save_pn_as_files(pn=pn, path=out_dir)
```

输出三个文件，供后续构建数据集使用：

| 文件 | 内容 |
|------|------|
| `C_pre.csv` | 前置关联矩阵 |
| `C_post.csv` | 后置关联矩阵 |
| `places_info.csv` | 每个库所的名称、初始标识 `m_0`、目标标识 `m_target`、延时 `delay` |

### 5.3 第三步：状态空间枚举与最优标签计算

```python
import numpy as np
from data_generate.train_data_generate import train_data_generate

m, x, Q, h, p = train_data_generate(
    init_m=pn.m_0,
    init_x=pn.x,                     # 初始时间状态，全 0
    pn=pn,
    is_target=lambda marking: np.all(marking >= pn.m_target),
    target_mute=True,
    path=out_dir,                    # csv 输出到同一目录
)
```

执行过程：

1. **前向遍历**（`forward_traversal_test`）：从初始标识出发枚举全部可达状态（标识 + 时间向量），打印节点数与目标状态数。
2. **反向遍历**（`backward_traversal`）：从目标状态回溯，用最短路径式动态规划为每个状态计算最优剩余代价 `h`，并写出每个状态各变迁的 Q 值。

参数说明：

| 参数 | 说明 |
|------|------|
| `is_target` | 目标状态判定函数，一般为「标识达到 m_target」 |
| `target_is_leaf` | `True` 时到达目标状态后不再扩展其后继（默认） |
| `target_mute` | `True` 时从数据集中剔除目标状态样本（目标状态无需学习） |
| `path` | 输出目录；为 `None` 时只返回数组不落盘 |

输出文件（均在 `path` 下）：

| 文件 | 形状 | 含义 |
|------|------|------|
| `m.csv` | `[N, 库所数]` | 每个状态的当前标识 |
| `x.csv` | `[N, 库所数]` | 每个状态中各库所已经历的时间 |
| `Q.csv` | `[N, 变迁数]` | 各变迁的状态-动作值（负代价，越接近 `-h` 越优） |
| `h.csv` | `[N, 1]` | 最优剩余代价（到目标的最短时间） |
| `p.csv` | `[N, 变迁数]` | 最优贪心策略（`Q == -h` 的动作为 1，归一化） |
| `g.csv` | `[N, 1]` | 该状态距初始标识已消耗的代价 |

> ⚠️ 枚举耗时会随问题规模急剧增长（脚本会实时打印进度百分比）。若规模过大导致内存不足，请减小订单数量或缩小路网。

### 5.4 第四步：构建并保存数据集

```python
from data_generate.pn_dataset import PNDataset

def obs_parser(obs):
    return obs                   # 如需特征归一化/筛选库所，在此修改

dataset = PNDataset.load_and_process(out_dir, "Q", obs_parser=obs_parser)
dataset.save(out_dir)            # 生成单个文件 <out_dir>/dataset
```

- `label_type` 可选 `"Q"`、`"h"`、`"p"`，对应 5.3 节生成的三种标签；**训练脚本默认使用 `"Q"`**。
- 观测张量形状为 `[N, 库所数, 4]`，4 个通道依次为：

| 通道 | 含义 |
|------|------|
| 0 | 当前标识 `m` |
| 1 | 目标标识 `m_target` |
| 2 | 已经历时间 `x` |
| 3 | 库所延时 `delay` |

- `dataset.save()` 使用 `torch.save` 保存整个 `PNDataset` 对象，训练脚本通过 `torch.load` 直接加载。

### 5.5 完整示例脚本

以下脚本自顶向下串起全部数据生成步骤，可直接保存运行（对应项目中的 `generate_template.py`）：

```python
import numpy as np
from pathlib import Path

from data_generate.pn_dataset import PNDataset
from data_generate.save_pn_as_files import save_pn_as_files
from data_generate.train_data_generate import train_data_generate
from pn.timed_pn_env import TimedPNEnv

class CustomizedTimePN(TimedPNEnv):
    def cost_fn(self, m, timesteps, transitions):
        return timesteps                     # 代价 = 时间

def obs_parser(obs):
    return obs

if __name__ == "__main__":
    path = Path("./data/train_data/my_case")

    # ① 读取 Petri 网（方式 A：文本文件；也可换成 JSON 方式构建）
    pn = CustomizedTimePN.timed_petri_net_input(path)

    case_name = "case1"
    # ② 保存网结构
    save_pn_as_files(pn=pn, path=path / case_name)

    # ③ 状态枚举 + 最优标签
    m, x, Q, h, p = train_data_generate(
        init_m=pn.m_0, init_x=pn.x, pn=pn,
        is_target=lambda marking: np.all(marking >= pn.m_target),
        target_mute=True,
        path=path / case_name,
    )

    # ④ 构建并保存数据集
    dataset = PNDataset.load_and_process(path / case_name, "Q", obs_parser=obs_parser)
    dataset.save(path / case_name)
```

## 6. 模型训练

### 6.1 放置数据集

将 5.4 节生成的 `dataset` 文件放到训练脚本能够找到的位置。打开 `train_agv_fms.py`，修改 `Config.dirs`：

```python
dirs = ["./data/train_data/my_case/case1/dataset"]   # 可同时挂多个数据集
test_dirs = ["./data/train_data/my_case/case1/dataset"]  # 额外测试集（可选）
```

### 6.2 修改关键配置

`Config` 类中的常用配置项：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `seed` | 90 | 随机种子，保证实验可复现 |
| `num_classes` | 2 | 模型输出类别数 |
| `in_channel` | 4 | 输入特征通道数（与 5.4 节的 4 通道观测对应，勿改） |
| `num_pnc_layers` | 5 | PNC 层数 |
| `hidden_channel` | 64 | 隐藏通道数 |
| `expand_ratio` | 0.25 | 通道扩展比例 |
| `batch_size` | 512 | 批次大小 |
| `epoch` | 5000 | 最大训练轮次 |
| `do_train` / `do_test` | True / False | 是否执行训练 / 测试 |
| `train_val_ratio` | [0.9, 0.1] | 训练/验证集比例（剩余为测试集） |
| `lr_range` | [1e-3] | 学习率 |
| `weight_decay` | 1e-4 | 权值衰减（正则系数） |
| `max_patience` | 8192 | 早停容忍次数 |
| `loss_fn` | SmoothL1Loss | 损失函数 |
| `device` | "cuda:0" | **无 GPU 请改为 `"cpu"`** |
| `pretrained_model_path` | None | 预训练权重路径；为空则从头训练 |

### 6.3 启动训练

```bash
python train_agv_fms.py
```

每个数据集内部按 `train_val_ratio` 自动切分训练/验证/测试集，多个数据集分别建立 DataLoader 并联合训练。

### 6.4 输出位置

| 内容 | 路径 |
|------|------|
| 模型权重 | `./data/model/supervised_learning/<时间戳>/` |
| 训练日志 | `./log/vl/<时间戳>_111/` |
| 可视化图表 | `./figure/vl/`（需将 `do_figure_save` 设为 `True`） |

训练过程中验证指标不再提升时按 `max_patience` 早停，最优权重保存在模型输出目录中。

## 7. 搜索调度（search_agv_fms.py）

基于训练好的模型执行调度搜索：

```bash
python search_agv_fms.py
```

该脚本依赖 `pn`（Petri 网环境）、`search`（搜索算法）、`value_based_rl`（价值强化模块）三个包，并需要 `gym` 库。

## 8. 项目结构

```
code/
├── models/                     # 核心模型包（二进制分发）
│   ├── __init__.py             # 公开接口：PNCN、PNWrapper
│   ├── pncn0127.*.pyd          # PNCN 主网络（二进制）
│   ├── attention.*.pyd         # 注意力模块（二进制）
│   ├── mlp.*.pyd               # 多层感知机（二进制）
│   └── pn_wrapper.*.pyd        # Petri 网包装器（二进制）
├── pncn_api.py                 # 对外统一接口层（仅签名与文档）
├── generate_template.py        # 数据集生成完整示例脚本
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

## 9. 常见问题（FAQ）

**Q1：报错 `ImportError: DLL load failed` 或 `.pyd` 无法加载？**
模型二进制与 Python 版本/平台绑定。请确认使用 **64 位 Windows + Python 3.9**，可用 `python -c "import sys; print(sys.version)"` 检查。

**Q2：`ModuleNotFoundError: No module named 'graphviz'`？**
数据生成模块依赖 `graphviz` Python 包，执行 `pip install graphviz`。该包用于绘制状态图，若无需绘图也可忽略其渲染告警。

**Q3：枚举状态数过大，内存不足 / 速度太慢？**
减小订单数量（`订单个数`）、减少 AGV 数量或缩小路网规模；状态数随规模指数增长。

**Q4：训练报错 CUDA 不可用？**
将 `Config.device` 改为 `"cpu"`，或安装与显卡匹配的 CUDA 版 PyTorch（参见 [PyTorch 官网](https://pytorch.org/get-started/locally/)）。

**Q5：报错找不到数据集文件？**
检查 `Config.dirs` 中的路径是否指向 `dataset.save()` 生成的 `dataset` 文件（目录 + `/dataset`，不是目录本身）；数据也可用 `data_generate` 模块生成（见第 5 节）。

**Q6：`label_type` 该选哪个？**
`"Q"`（状态-动作值）是训练脚本默认且推荐的标签；`"h"`/`"p"` 适用于只想学习剩余代价或策略分布的场景。

**Q7：能否查看或修改模型内部结构？**
`models` 包以二进制形式保护内部实现，仅通过 `pncn_api.py` 暴露调用接口。如需调整超参数（层数、通道数等），通过接口参数即可完成，无需修改内部代码。

## 10. 面向维护者：重新编译模型包

修改模型结构后（源文件需从内部备份恢复至 `models/`），在项目根目录执行：

```bash
python setup_build.py build_ext --inplace --compiler=mingw32
```

构建成功后删除 `models/` 下的 `.py` 与 `.c` 中间文件，仅保留 `__init__.py` 与 `.pyd`。

## 11. 许可证

本项目仅限授权范围内使用。模型结构以二进制形式分发，未经许可不得逆向工程或再分发。
