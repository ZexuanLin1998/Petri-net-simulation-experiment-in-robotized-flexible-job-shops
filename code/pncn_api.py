"""PNCN 模型对外接口。

本文件是 models 封装包的唯一公开入口，只包含调用签名，不含任何网络结构实现。
models 包内部的全部计算逻辑以二进制形式分发，不可读。

用法：
    from pncn_api import build_model
    model = build_model(num_classes=..., in_channel=..., num_pnc_layers=...,
                        hidden_channel=..., expand_ratio=...)
"""

import torch
import torch.nn.functional as F

from models import PNCN, PNWrapper

__all__ = ["build_model", "PNCN", "PNWrapper"]


def build_model(num_classes, in_channel, num_pnc_layers, hidden_channel, expand_ratio,
                out_channel=1, act=None):
    """构建 PNCN 模型。

    参数
    ----
    num_classes : int
        输出库所（变迁）类别数。
    in_channel : int
        输入特征通道数（库所特征维度：m、x、target、delay 等）。
    num_pnc_layers : int
        PNC 层数。
    hidden_channel : int
        隐藏层通道数。
    expand_ratio : float
        各层通道扩展比例。
    out_channel : int, 可选
        输出通道数，默认 1。
    act : callable, 可选
        激活函数，默认 leaky_relu。

    返回
    ----
    torch.nn.Module
        可直接用于训练 / 推理的模型实例。
    """
    return PNCN(
        num_classes=num_classes,
        in_channel=in_channel,
        num_pnc_layers=num_pnc_layers,
        hidden_channel=hidden_channel,
        expand_ratio=expand_ratio,
        out_channel=out_channel,
        act=act if act is not None else F.leaky_relu,
    )
