# AGV FMS Intelligent Scheduling System (PNCN Model)

English | [简体中文](README.md)

An AGV (Automated Guided Vehicle) flexible job-shop scheduling project based on the **Petri-net-based Neural Network (PNCN)**. The core `models` package is distributed in **binary form** (`.pyd`): the internal network architecture is unreadable, and only a clean calling interface is exposed.

---

## 1. Workflow Overview

```mermaid
flowchart LR
    A["① Build the Petri net<br/>text files / JSON scenario"] --> B["② Save the net structure<br/>C_pre.csv / C_post.csv / places_info.csv"]
    B --> C["③ Enumerate the state space<br/>forward traversal + backward evaluation"]
    C --> D["④ Build the dataset<br/>PNDataset → dataset file"]
    D --> E["⑤ Train the model<br/>train_agv_fms.py"]
    E --> F["⑥ Outputs<br/>weights / logs / figures"]
```

The core idea of dataset generation: on a given timed Petri net, **enumerate all reachable states**, then use a backward traversal (dynamic programming) to compute **optimal cost labels** for every state (`Q`: state-action values; `h`: optimal cost-to-go; `p`: optimal greedy policy). These labels are packed into a supervised-learning dataset used to train the PNCN model to fit the optimal values.

## 2. Requirements

| Item | Requirement |
|------|-------------|
| OS | Windows 10/11 (64-bit) |
| Python | **3.9.x** (the model binaries are bound to Python 3.9) |
| PyTorch | 2.x (CPU build is enough; GPU optional) |
| Other dependencies | See [requirements.txt](requirements.txt) |

## 3. Installation

```bash
# A virtual environment is recommended
python -m venv venv
venv\Scripts\activate          # Windows

# Install dependencies
pip install -r requirements.txt
pip install graphviz           # required by the data-generation module train_data_generate.py
```

> ⚠️ The `.pyd` files in the `models` package only work on **64-bit Windows + Python 3.9**. Other environments require recompilation (see Section 10).

> 💡 Dataset enumeration is **exhaustive**: the state count grows exponentially with the number of AGVs and the order volume. For a first run, verify the pipeline with a small instance (e.g., the bundled example with 1 AGV and a few orders).

## 4. Quick Start: Building and Calling the Model

### 4.1 Build the model

The unified interface `pncn_api.build_model` is recommended:

```python
from pncn_api import build_model

model = build_model(
    num_classes=2,        # number of output classes (places/transitions)
    in_channel=4,         # input feature channels (place features: m, x, target, delay)
    num_pnc_layers=5,     # number of PNC layers
    hidden_channel=64,    # hidden channel count
    expand_ratio=0.25,    # channel expansion ratio
)
```

You can also use the model classes directly:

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

### 4.2 Forward pass

The signature of `PNCN.forward` is:

```python
output = model(x, C_t_stack, C_stack, C_pre)
```

| Argument | Description |
|----------|-------------|
| `x` | Place feature tensor, shape `[batch, num_places, in_channel]` |
| `C_t_stack` | Transition-place incidence matrix stack |
| `C_stack` | Place-transition incidence matrix stack |
| `C_pre` | Pre-incidence matrix, used for action masking |

### 4.3 Using PNWrapper (recommended for search / RL scenarios)

`PNWrapper` binds the model and the Petri net matrices into a single object:

```python
from pncn_api import PNWrapper

wrapper = PNWrapper(model, C_stack=C_stack, C_t_stack=C_t_stack, C_pre=C_pre)

# Move to the compute device (moves the model and all matrices together)
wrapper = wrapper.to(device)

# Forward: equivalent to model(x, C_t_stack, C_stack, C_pre), output already squeezed
out = wrapper(x)

# Update the Petri net matrices at runtime (e.g., when the net changes during search)
wrapper.set_C(new_C_stack, new_C_t_stack)
```

## 5. Dataset Generation

### 5.1 Step 1: Build the Petri net

There are two ways to obtain a `TimedPNEnv` (timed Petri net environment) instance.

**Option A: Load from text files (recommended for beginners)**

The project ships an example in `data/train_data/test/`, consisting of 7 files:

| File | Content |
|------|---------|
| `c.pre.txt` | Pre-incidence matrix C_pre, shape `[num_places, num_transitions]` |
| `c.post.txt` | Post-incidence matrix C_post, shape `[num_places, num_transitions]` |
| `place_names.txt` | List of place names |
| `transition_names.txt` | List of transition names |
| `m0.txt` | Initial marking m_0 (length = number of places) |
| `m_target.txt` | Target marking m_target (length = number of places) |
| `delay.txt` | Delay of each place (length = number of places) |

Load them as shown in `generate_template.py`:

```python
from pn.timed_pn_env import TimedPNEnv

class CustomizedTimePN(TimedPNEnv):
    def cost_fn(self, m, timesteps, transitions):
        return timesteps        # cost per step = elapsed time

path = "./data/train_data/test"        # directory holding the 7 txt files
pn = CustomizedTimePN.timed_petri_net_input(path)
```

**Option B: Generate from a JSON scenario description**

If the plant road network, process routes, and orders are known, `data_generate/generate_pn.py` can build the entire Petri net automatically (including the road subnet, task subnets, and collision-avoidance control places).

Write a scenario JSON (the field names are Chinese; see the table below):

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

| Field | Description |
|-------|-------------|
| `路网节点` | List of road-network node names (strings) |
| `路网连接` | Road-network adjacency table (write both directions for undirected edges) |
| `工序描述` | Operation sequence of each job type; elements are **machine indices** (0-based, referring to `机器所在节点`) |
| `装载站所在节点` / `卸载站所在节点` | Road-network node of the loading / unloading station |
| `机器所在节点` | Road-network node of each machine (index = machine number) |
| `AGV所在初始节点` | Initial road-network node of each AGV |
| `订单个数` | Number of orders for each job type |
| `机器加工时间` | Processing time of each machine |
| `装卸载时间` | AGV loading/unloading duration |

Generate the net:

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

> `generate_pn_from_json` accepts an optional flag `apf=True` that additionally writes artificial-potential-field (APF) files to `./data/agv_fms/apf/`. These are only needed when running the APF search in `search_agv_fms.py`.

### 5.2 Step 2: Save the net structure

```python
from data_generate.save_pn_as_files import save_pn_as_files

out_dir = "./data/train_data/my_case/case1"
save_pn_as_files(pn=pn, path=out_dir)
```

This produces three files used by the next steps:

| File | Content |
|------|---------|
| `C_pre.csv` | Pre-incidence matrix |
| `C_post.csv` | Post-incidence matrix |
| `places_info.csv` | Per-place name, initial marking `m_0`, target marking `m_target`, and delay `delay` |

### 5.3 Step 3: Enumerate the state space and compute optimal labels

```python
import numpy as np
from data_generate.train_data_generate import train_data_generate

m, x, Q, h, p = train_data_generate(
    init_m=pn.m_0,
    init_x=pn.x,                     # initial time vector, all zeros
    pn=pn,
    is_target=lambda marking: np.all(marking >= pn.m_target),
    target_mute=True,
    path=out_dir,                    # CSVs are written to the same directory
)
```

What happens:

1. **Forward traversal** (`forward_traversal_test`): enumerates all reachable states (marking + time vector) from the initial marking, printing the node and target counts.
2. **Backward traversal** (`backward_traversal`): walks back from the target states and computes the optimal cost-to-go `h` for every state via shortest-path-style dynamic programming, along with the Q value of each transition.

Parameters:

| Parameter | Description |
|-----------|-------------|
| `is_target` | Target predicate; typically "marking has reached m_target" |
| `target_is_leaf` | When `True`, successors of target states are not expanded (default) |
| `target_mute` | When `True`, target-state samples are excluded from the dataset (nothing left to learn there) |
| `path` | Output directory; set to `None` to return arrays without writing files |

Output files (all under `path`):

| File | Shape | Meaning |
|------|-------|---------|
| `m.csv` | `[N, num_places]` | Current marking of each state |
| `x.csv` | `[N, num_places]` | Time already elapsed at each place |
| `Q.csv` | `[N, num_transitions]` | State-action value per transition (negative cost; the closer to `-h`, the better) |
| `h.csv` | `[N, 1]` | Optimal cost-to-go (shortest remaining time to the target) |
| `p.csv` | `[N, num_transitions]` | Optimal greedy policy (`Q == -h` actions set to 1, normalized) |
| `g.csv` | `[N, 1]` | Cost already consumed from the initial marking |

> ⚠️ Enumeration time grows sharply with instance size (progress is printed live). If you run out of memory, reduce the number of orders or shrink the road network.

### 5.4 Step 4: Build and save the dataset

```python
from data_generate.pn_dataset import PNDataset

def obs_parser(obs):
    return obs                   # apply feature normalization / place filtering here if needed

dataset = PNDataset.load_and_process(out_dir, "Q", obs_parser=obs_parser)
dataset.save(out_dir)            # writes a single file <out_dir>/dataset
```

- `label_type` accepts `"Q"`, `"h"`, or `"p"`, matching the three labels from Section 5.3. **The training script expects `"Q"`.**
- The observation tensor has shape `[N, num_places, 4]` with channels:

| Channel | Meaning |
|---------|---------|
| 0 | Current marking `m` |
| 1 | Target marking `m_target` |
| 2 | Elapsed time `x` |
| 3 | Place delay `delay` |

- `dataset.save()` serializes the whole `PNDataset` object with `torch.save`; the training script loads it back with `torch.load`.

### 5.5 Complete example script

The script below chains every dataset-generation step end to end and can be run directly (it mirrors the bundled `generate_template.py`):

```python
import numpy as np
from pathlib import Path

from data_generate.pn_dataset import PNDataset
from data_generate.save_pn_as_files import save_pn_as_files
from data_generate.train_data_generate import train_data_generate
from pn.timed_pn_env import TimedPNEnv

class CustomizedTimePN(TimedPNEnv):
    def cost_fn(self, m, timesteps, transitions):
        return timesteps                     # cost = time

def obs_parser(obs):
    return obs

if __name__ == "__main__":
    path = Path("./data/train_data/my_case")

    # ① Load the Petri net (Option A: text files; or build from JSON instead)
    pn = CustomizedTimePN.timed_petri_net_input(path)

    case_name = "case1"
    # ② Save the net structure
    save_pn_as_files(pn=pn, path=path / case_name)

    # ③ Enumerate states + compute optimal labels
    m, x, Q, h, p = train_data_generate(
        init_m=pn.m_0, init_x=pn.x, pn=pn,
        is_target=lambda marking: np.all(marking >= pn.m_target),
        target_mute=True,
        path=path / case_name,
    )

    # ④ Build and save the dataset
    dataset = PNDataset.load_and_process(path / case_name, "Q", obs_parser=obs_parser)
    dataset.save(path / case_name)
```

## 6. Model Training

### 6.1 Place the dataset

Put the `dataset` file produced in Section 5.4 where the training script can find it. Open `train_agv_fms.py` and edit `Config.dirs`:

```python
dirs = ["./data/train_data/my_case/case1/dataset"]   # multiple datasets may be listed
test_dirs = ["./data/train_data/my_case/case1/dataset"]  # extra test set (optional)
```

### 6.2 Adjust key settings

Common entries of the `Config` class:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `seed` | 90 | Random seed for reproducibility |
| `num_classes` | 2 | Number of output classes |
| `in_channel` | 4 | Input feature channels (matches the 4-channel observation in Section 5.4; do not change) |
| `num_pnc_layers` | 5 | Number of PNC layers |
| `hidden_channel` | 64 | Hidden channel count |
| `expand_ratio` | 0.25 | Channel expansion ratio |
| `batch_size` | 512 | Batch size |
| `epoch` | 5000 | Maximum training epochs |
| `do_train` / `do_test` | True / False | Whether to run training / testing |
| `train_val_ratio` | [0.9, 0.1] | Train/validation split (remainder is the test set) |
| `lr_range` | [1e-3] | Learning rate |
| `weight_decay` | 1e-4 | Weight decay (regularization) |
| `max_patience` | 8192 | Early-stopping patience |
| `loss_fn` | SmoothL1Loss | Loss function |
| `device` | "cuda:0" | **Set to `"cpu"` if no GPU is available** |
| `pretrained_model_path` | None | Pretrained weight path; `None` trains from scratch |

### 6.3 Start training

```bash
python train_agv_fms.py
```

Each dataset is split internally into train/validation/test by `train_val_ratio`; multiple datasets get their own DataLoaders and are trained jointly.

### 6.4 Outputs

| Content | Path |
|---------|------|
| Model weights | `./data/model/supervised_learning/<timestamp>/` |
| Training logs | `./log/vl/<timestamp>_111/` |
| Figures | `./figure/vl/` (set `do_figure_save` to `True`) |

Training stops early after `max_patience` epochs without validation improvement; the best weights are stored in the model output directory.

## 7. Scheduling Search (search_agv_fms.py)

Run the scheduling search with a trained model:

```bash
python search_agv_fms.py
```

This script depends on the `pn` (Petri net environment), `search` (search algorithms), and `value_based_rl` (value-based RL) packages, and requires `gym`.

## 8. Project Structure

```
code/
├── models/                     # Core model package (binary distribution)
│   ├── __init__.py             # Public interface: PNCN, PNWrapper
│   ├── pncn0127.*.pyd          # PNCN main network (binary)
│   ├── attention.*.pyd         # Attention module (binary)
│   ├── mlp.*.pyd               # MLP (binary)
│   └── pn_wrapper.*.pyd        # Petri net wrapper (binary)
├── pncn_api.py                 # Unified public interface layer (signatures & docs only)
├── generate_template.py        # Complete dataset-generation example script
├── train_agv_fms.py            # Supervised-learning training script
├── search_agv_fms.py           # Scheduling search script
├── supervised_learning/        # Training loop, loss, and evaluation
├── pn/                         # Petri net environment (gym)
├── search/                     # Search algorithms
├── data_generate/              # Dataset generation
├── data/                       # Datasets and model weights
├── logger/                     # Logging utilities
└── setup_build.py              # Model package build script (maintainers)
```

## 9. FAQ

**Q1: `ImportError: DLL load failed` or the `.pyd` files fail to load?**
The model binaries are bound to a specific Python version/platform. Make sure you are on **64-bit Windows + Python 3.9**; check with `python -c "import sys; print(sys.version)"`.

**Q2: `ModuleNotFoundError: No module named 'graphviz'`?**
The data-generation module depends on the `graphviz` Python package — run `pip install graphviz`. It is only used to draw the state graph; rendering warnings can be ignored if you do not need the plots.

**Q3: Enumeration is too slow / runs out of memory?**
Reduce the number of orders (`订单个数`), the number of AGVs, or the size of the road network. The state count grows exponentially with instance size.

**Q4: Training reports CUDA unavailable?**
Set `Config.device` to `"cpu"`, or install a CUDA build of PyTorch that matches your GPU (see the [PyTorch website](https://pytorch.org/get-started/locally/)).

**Q5: "Dataset file not found" error?**
Make sure `Config.dirs` points at the `dataset` file produced by `dataset.save()` (directory + `/dataset`, not the directory itself). Datasets can be generated with the `data_generate` module (see Section 5).

**Q6: Which `label_type` should I choose?**
`"Q"` (state-action values) is the default and recommended label for the training script. Use `"h"` / `"p"` only if you want to learn the cost-to-go or the policy distribution alone.

**Q7: Can I inspect or modify the model internals?**
The `models` package protects its internals in binary form and only exposes the calling interface via `pncn_api.py`. Hyperparameters (layer count, channels, etc.) can be adjusted through the interface arguments without touching the internals.

## 10. For Maintainers: Recompiling the Model Package

After modifying the model architecture (restore the source files from the internal backup into `models/`), run from the project root:

```bash
python setup_build.py build_ext --inplace --compiler=mingw32
```

After a successful build, delete the intermediate `.py` and `.c` files under `models/`, keeping only `__init__.py` and the `.pyd` binaries.

## 11. License

This project is for authorized use only. The model architecture is distributed in binary form; reverse engineering or redistribution without permission is prohibited.
