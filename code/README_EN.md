# AGV FMS Intelligent Scheduling System (PNCN Model)

English | [简体中文](README.md)

An AGV (Automated Guided Vehicle) flexible job-shop scheduling project based on the **Petri-net-based Neural Network (PNCN)**. The core `models` package is distributed in **binary form** (`.pyd`): the internal network architecture is unreadable, and only a clean calling interface is exposed.

---

## 1. Requirements

| Item | Requirement |
|------|-------------|
| OS | Windows 10/11 (64-bit) |
| Python | **3.9.x** (the model binary is bound to Python 3.9) |
| PyTorch | 2.x (CPU build is sufficient; GPU optional) |
| Other dependencies | See [requirements.txt](requirements.txt) |

## 2. Installation

```bash
# A virtual environment is recommended
python -m venv venv
venv\Scripts\activate          # Windows

# Install dependencies
pip install -r requirements.txt
```

> ⚠️ The `.pyd` files in the `models` package only work on **64-bit Windows with Python 3.9**. Other environments require recompilation (see Section 8).

## 3. Quick Start

### 3.1 Building the Model

The unified interface `pncn_api.build_model` is recommended:

```python
from pncn_api import build_model

model = build_model(
    num_classes=2,        # Number of output classes (places/transitions)
    in_channel=4,         # Input feature channels (place features: m, x, target, delay)
    num_pnc_layers=5,     # Number of PNC layers
    hidden_channel=64,    # Hidden channel width
    expand_ratio=0.25,    # Channel expansion ratio
)
```

Alternatively, use the model classes directly:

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

### 3.2 Forward Pass

The signature of `PNCN.forward` is:

```python
output = model(x, C_t_stack, C_stack, C_pre)
```

| Argument | Description |
|----------|-------------|
| `x` | Place feature tensor, shape `[batch, num_places, in_channel]` |
| `C_t_stack` | Transition-to-place incidence matrix stack |
| `C_stack` | Place-to-transition incidence matrix stack |
| `C_pre` | Pre-incidence matrix, used for the action mask |

### 3.3 Using PNWrapper (recommended for search / reinforcement learning)

`PNWrapper` binds the model and the Petri net matrices into a single unit:

```python
from pncn_api import PNWrapper

wrapper = PNWrapper(model, C_stack=C_stack, C_t_stack=C_t_stack, C_pre=C_pre)

# Move to the compute device (moves the model and all matrices together)
wrapper = wrapper.to(device)

# Forward: equivalent to model(x, C_t_stack, C_stack, C_pre), output squeezed
out = wrapper(x)

# Update the Petri net matrices on the fly (e.g., when the net changes during search)
wrapper.set_C(new_C_stack, new_C_t_stack)
```

## 4. Training

### 4.1 Preparing Data

Training data are dataset files saved with `torch.save`. They are read from the following paths by default (configurable via `Config.dirs` in `train_agv_fms.py`):

```
./data/train_data/test/train_data_000-666_optimal/dataset
./data/train_data/test/train_data/dataset
./data/train_data/test/train_data_777_optimal/dataset
```

### 4.2 Launching Training

```bash
python train_agv_fms.py
```

Key configuration options (the `Config` class in `train_agv_fms.py`):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `seed` | 90 | Random seed for reproducibility |
| `num_classes` | 2 | Number of output classes |
| `in_channel` | 4 | Input feature dimension |
| `num_pnc_layers` | 5 | Number of PNC layers |
| `hidden_channel` | 64 | Hidden channel width |
| `expand_ratio` | 0.25 | Channel expansion ratio |
| `batch_size` | 512 | Training batch size |
| `epoch` | 5000 | Number of training epochs |
| `train_val_ratio` | [0.9, 0.1] | Train/val split ratio; the rest is used for testing |
| `lr_range` | [1e-3] | Learning rate |
| `weight_decay` | 1e-4 | Weight decay (regularization) |
| `max_patience` | 8192 | Early-stopping patience |
| `loss_fn` | SmoothL1Loss | Loss function |
| `device` | "cuda:0" | Compute device; **set to `"cpu"` if no GPU** |
| `pretrained_model_path` | None | Pretrained model path; `None` trains from scratch |

### 4.3 Outputs

- Model weights: `./data/model/supervised_learning/<timestamp>/`
- Training logs: `./log/vl/<timestamp>_111/`
- Figures: `./figure/vl/`

## 5. Scheduling Search (search_agv_fms.py)

Runs scheduling search with a trained model:

```bash
python search_agv_fms.py
```

This script depends on three packages — `pn` (Petri net environment), `search` (search algorithms), and `value_based_rl` (value-based RL module) — and requires the `gym` library.

## 6. Project Structure

```
code/
├── models/                     # Core model package (binary distribution)
│   ├── __init__.py             # Public interface: PNCN, PNWrapper
│   ├── pncn0127.*.pyd          # PNCN main network (binary)
│   ├── attention.*.pyd         # Attention modules (binary)
│   ├── mlp.*.pyd               # MLP modules (binary)
│   └── pn_wrapper.*.pyd        # Petri net wrapper (binary)
├── pncn_api.py                 # Unified public interface (signatures and docs only)
├── train_agv_fms.py            # Supervised training script
├── search_agv_fms.py           # Scheduling search script
├── supervised_learning/        # Training loop, loss and evaluation
├── pn/                         # Petri net environment (gym)
├── search/                     # Search algorithms
├── data_generate/              # Data generation
├── data/                       # Datasets and model weights
├── logger/                     # Logging utilities
└── setup_build.py              # Model package build script (maintainers)
```

## 7. FAQ

**Q1: `ImportError: DLL load failed` or the `.pyd` fails to load?**
The model binary is bound to a specific Python version and platform. Make sure you are on **64-bit Windows with Python 3.9**; verify with `python -c "import sys; print(sys.version)"`.

**Q2: Training reports that CUDA is unavailable?**
Set `Config.device` to `"cpu"`, or install a CUDA-enabled PyTorch build matching your GPU (see the [PyTorch website](https://pytorch.org/get-started/locally/)).

**Q3: Dataset files not found?**
Check that the paths in `Config.dirs` match where the data actually reside; datasets can be generated with the `data_generate` module.

**Q4: Can I view or modify the internal model architecture?**
The `models` package protects its implementation in binary form and exposes its functionality only through `pncn_api.py`. Hyperparameters (layers, channels, etc.) can be tuned via interface arguments without touching internal code.

## 8. For Maintainers: Recompiling the Model Package

After modifying the model (source files must be restored from the internal backup into `models/`), run from the project root:

```bash
python setup_build.py build_ext --inplace --compiler=mingw32
```

Once the build succeeds, delete the `.py` and `.c` intermediate files under `models/`, keeping only `__init__.py` and the `.pyd` files.

## 9. License

This project is for authorized use only. The model architecture is distributed in binary form; reverse engineering or redistribution without permission is prohibited.
