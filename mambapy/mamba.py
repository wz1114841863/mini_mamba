import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from dataclasses import dataclass
from typing import Union

from mambapy.pscan import pscan

"""

This file closely follows the mamba_simple.py from the official Mamba implementation, and the mamba-minimal by @johnma2006.
The major differences are :
-the convolution is done with torch.nn.Conv1d
-the selective scan is done in PyTorch

A sequential version of the selective scan is also available for comparison. Also, it is possible to use the official Mamba implementation.

This is the structure of the torch modules :
- A Mamba model is composed of several layers, which are ResidualBlock.
- A ResidualBlock is composed of a MambaBlock, a normalization, and a residual connection : ResidualBlock(x) = mamba(norm(x)) + x
- This leaves us with the MambaBlock : its input x is (B, L, D) and its outputs y is also (B, L, D) (B=batch size, L=seq len, D=model dim).
First, we expand x into (B, L, 2*ED) (where E is usually 2) and split it into x and z, each (B, L, ED).
Then, we apply the short 1d conv to x, followed by an activation function (silu), then the SSM.
We then multiply it by silu(z).
See Figure 3 of the paper (page 8) for a visual representation of a MambaBlock.

"""


@dataclass
class MambaConfig:
    """配置项说明
    架构参数:
        d_model: 模型维度. 模型中传达的向量长度
        n_layers: Mamba层数
        expand_factor: 扩展因子

    SSM 参数:
        d_state: SSM状态维度, 论文中对应N, Mamba隐藏状态的大小, 可以理解为"记忆容量"
        d_conv: 一维卷积核的大小, 在SSM处理序列之前, 先通过一个短卷积来混合局部信息
        dt_rank: 时间步参数, 对应于论文中的delta, 模型根据当前输入动态生成delta

    Delta 初始化参数:
        dt_min: delta的最小值
        dt_max: delta的最大值
        dt_init: delta的初始化方法, "random"或"constant"
        dt_scale: delta初始化的缩放因子
        dt_init_floor: delta初始化的下限

    其他参数:
        rms_norm_eps: RMSNorm的epsilon值, 用于数值稳定性
        base_std: 基础标准差, 用于参数初始化

        bias: 是否在线性层中使用偏置
        conv_bias: 是否在卷积层中使用偏置
        inner_layernorms: 是否对内部激活应用LayerNorm

        mup:
        mup_base_width:

        pscan: 训练时是否使用并行扫描模式
        use_cuda: 训练时是否使用官方的CUDA实现

    """

    d_model: int  # D, the model dimension
    n_layers: int  # number of Mamba layers
    dt_rank: Union[int, str] = "auto"  # delta rank
    d_state: int = 16  # N in paper/comments, SSM state dimension
    expand_factor: int = 2  # E in paper/comments, scaling factor
    d_conv: int = 4  # kernel size of the depthwise conv

    dt_min: float = 0.001
    dt_max: float = 0.1
    dt_init: str = "random"  # "random" or "constant"
    dt_scale: float = 1.0
    dt_init_floor = 1e-4

    rms_norm_eps: float = 1e-5
    base_std: float = 0.02

    bias: bool = False
    conv_bias: bool = True
    inner_layernorms: bool = False  # apply layernorms to internal activations

    mup: bool = False
    mup_base_width: float = 128  # width=d_model

    pscan: bool = True  # use parallel scan mode or sequential mode when training
    use_cuda: bool = (
        False  # use official CUDA implementation when training (not compatible with (b)float16)
    )

    def __post_init__(self):
        """Post-initialization processing"""
        self.d_inner = self.expand_factor * self.d_model  # E*D = ED in comments

        if self.dt_rank == "auto":
            self.dt_rank = math.ceil(self.d_model / 16)

        # muP
        if self.mup:
            self.mup_width_mult = self.d_model / self.mup_base_width


class Mamba(nn.Module):
    def __init__(self, config: MambaConfig):
        super().__init__()

        self.config = config

        self.layers = nn.ModuleList(
            [ResidualBlock(config) for _ in range(config.n_layers)]
        )

    def forward(self, x):
        # x : (B, L, D)

        # y : (B, L, D)

        for layer in self.layers:
            x = layer(x)

        return x

    def step(self, x, caches):
        # x : (B, L, D)
        # caches : [cache(layer) for all layers],
        #     cache : (h((B, ED, N), inputs((B, ED, d_conv-1))

        # y : (B, L, D)
        # caches : [cache(layer) for all layers],
        #     cache : (h((B, ED, N), inputs((B, ED, d_conv-1))

        for i, layer in enumerate(self.layers):
            x, caches[i] = layer.step(x, caches[i])

        return x, caches


class ResidualBlock(nn.Module):
    """前置归一化 + MambaBlock + 残差连接"""

    def __init__(self, config: MambaConfig):
        super().__init__()

        self.mixer = MambaBlock(config)
        self.norm = RMSNorm(config.d_model, config.rms_norm_eps, config.mup)

    def forward(self, x):
        # x : (B, L, D)

        # output : (B, L, D)

        output = self.mixer(self.norm(x)) + x
        return output

    def step(self, x, cache):
        # x : (B, D)
        # cache : (h, inputs)
        # h : (B, ED, N)
        # inputs: (B, ED, d_conv-1)

        # output : (B, D)
        # cache : (h, inputs)

        output, cache = self.mixer.step(self.norm(x), cache)
        output = output + x
        return output, cache


class MambaBlock(nn.Module):
    """Mamba Block: 选择性状态空间模型 + 门控路径"""

    def __init__(self, config: MambaConfig):
        super().__init__()

        self.config = config

        # projects block input from D to 2*ED (two branches)
        # 两条分支: 主处理分支 + 门控分支
        self.in_proj = nn.Linear(config.d_model, 2 * config.d_inner, bias=config.bias)

        # 深度逐点卷积, 用于在时间维度上混合局部信息
        self.conv1d = nn.Conv1d(
            in_channels=config.d_inner,
            out_channels=config.d_inner,
            kernel_size=config.d_conv,
            bias=config.conv_bias,
            groups=config.d_inner,
            padding=config.d_conv - 1,
        )

        # projects x to input-dependent delta, B, C
        # 接收X分支处理后的数据, 维度为ED, 为一个时间步(token)动态生成 delta, B, C
        # 传统的SSM参数是固定的, 但Mamba通过神经网络动态生成这些参数, 使得模型能够根据输入序列的不同部分调整其状态空间行为
        # 其中,dt_rank 控制 delta 的复杂度和表达能力, d_state 是B, C的维度, 影响模型的记忆容量
        self.x_proj = nn.Linear(
            config.d_inner, config.dt_rank + 2 * config.d_state, bias=False
        )

        # projects delta from dt_rank to d_inner
        # x_proj生成的delta是一个低秩的版本, 这个线性层负责将其放大回d_inner维度
        # 通过低秩分解减少参数量, 同时保持模型的表达能力
        self.dt_proj = nn.Linear(config.dt_rank, config.d_inner, bias=True)

        # dt initialization
        # dt weights
        dt_init_std = config.dt_rank**-0.5 * config.dt_scale
        if config.dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif config.dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        # delta bias
        dt = torch.exp(
            torch.rand(config.d_inner)
            * (math.log(config.dt_max) - math.log(config.dt_min))
            + math.log(config.dt_min)
        ).clamp(min=config.dt_init_floor)
        inv_dt = dt + torch.log(
            -torch.expm1(-dt)
        )  # inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        # self.dt_proj.bias._no_reinit = True # initialization would set all Linear.bias to zero, need to mark this one as _no_reinit
        # todo : explain why removed

        # S4D real initialization
        # B, C是动态生成的, 但是A和D是训练得到的
        # A和D是可学习, 但数据无关的参数

        # A被存贮在log空间以确保稳定性
        # 使用时通过-torch.exp(self.A_log) 來计算.
        # Mamba1中A是一个对角矩阵,意味着它的参数训练完之后就是恒定的,
        # 而且状态之间的向量更新彼此互不影响,同时乘以放缩系数Δ
        A = torch.arange(1, config.d_state + 1, dtype=torch.float32).repeat(
            config.d_inner, 1
        )  # A: (config.d_inner, config.d_state)
        self.A_log = nn.Parameter(
            torch.log(A)
        )  # why store A in log ? to keep A < 0 (cf -torch.exp(...)) ? for gradient stability ?
        self.A_log._no_weight_decay = True

        # D是一个直接乘在输入x上的跳跃连接参数
        self.D = nn.Parameter(torch.ones(config.d_inner))
        self.D._no_weight_decay = True

        # projects block output from ED back to D
        # 将MambaBlock的输出从ED维度投影回D维度, 以匹配模型的整体维度要求
        self.out_proj = nn.Linear(config.d_inner, config.d_model, bias=config.bias)

        # used in jamba
        if self.config.inner_layernorms:
            self.dt_layernorm = RMSNorm(
                self.config.dt_rank, config.rms_norm_eps, config.mup
            )
            self.B_layernorm = RMSNorm(
                self.config.d_state, config.rms_norm_eps, config.mup
            )
            self.C_layernorm = RMSNorm(
                self.config.d_state, config.rms_norm_eps, config.mup
            )
        else:
            self.dt_layernorm = None
            self.B_layernorm = None
            self.C_layernorm = None

        if self.config.use_cuda:
            try:
                from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

                self.selective_scan_cuda = selective_scan_fn
            except ImportError:
                print("Failed to import mamba_ssm. Falling back to mamba.py.")
                self.config.use_cuda = False

    def _apply_layernorms(self, dt, B, C):
        if self.dt_layernorm is not None:
            dt = self.dt_layernorm(dt)
        if self.B_layernorm is not None:
            B = self.B_layernorm(B)
        if self.C_layernorm is not None:
            C = self.C_layernorm(C)
        return dt, B, C

    def forward(self, x):
        # x : (B, L, D), B=batch size, L=seq len, D=model dim

        # y : (B, L, D), B=batch size, L=seq len, D=model dim

        _, L, _ = x.shape

        xz = self.in_proj(x)  # (B, L, D) -> (B, L, 2*ED)
        x, z = xz.chunk(2, dim=-1)  # -> X: (B, L, ED), z: (B, L, ED)

        # x branch
        x = x.transpose(1, 2)  # (B, L, ED) -> (B, ED, L)
        x = self.conv1d(x)[  # 需要(B, Channels, L)的格式
            :, :, :L
        ]  # depthwise convolution over time, with a short filter
        x = x.transpose(1, 2)  # (B, L, ED)

        x = F.silu(x)  # silu(x) = x * sigmoid(x)
        y = self.ssm(x, z)

        if self.config.use_cuda:
            output = self.out_proj(y)  # (B, L, D)
            return output  # the rest of the operations are done in the ssm function (fused with the CUDA pscan)

        # z branch
        z = F.silu(z)

        output = y * z  # (B, L, ED), 不是残差连接, 是逐元素相乘, 抑制不重要的部分
        output = self.out_proj(output)  # (B, L, ED) -> (B, L, D)

        return output

    def ssm(self, x, z):
        # x : (B, L, ED)

        # y : (B, L, ED)

        # 准备 SSM 参数
        A = -torch.exp(self.A_log.float())  # (ED, N)
        D = self.D.float()

        deltaBC = self.x_proj(x)  # (B, L, dt_rank+2*N)
        delta, B, C = torch.split(
            deltaBC,
            [self.config.dt_rank, self.config.d_state, self.config.d_state],
            dim=-1,
        )  # (B, L, dt_rank), (B, L, N), (B, L, N)
        delta, B, C = self._apply_layernorms(delta, B, C)
        # 将 delta 从低秩表示转换为完整维度
        delta = self.dt_proj.weight @ delta.transpose(
            1, 2
        )  # (ED, dt_rank) @ (B, L, dt_rank) -> (B, ED, L)
        # here we just apply the matrix mul operation of delta = softplus(dt_proj(delta))
        # the rest will be applied later (fused if using cuda)

        # choose which selective_scan function to use, according to config
        if self.config.use_cuda:
            # these are unfortunately needed for the selective_scan_cuda function
            x = x.transpose(1, 2)
            B = B.transpose(1, 2)
            C = C.transpose(1, 2)
            z = z.transpose(1, 2)

            # "softplus" + "bias" + "y * silu(z)" operations are fused
            y = self.selective_scan_cuda(
                x,
                delta,
                A,
                B,
                C,
                D,
                z=z,
                delta_softplus=True,
                delta_bias=self.dt_proj.bias.float(),
            )
            y = y.transpose(1, 2)  # (B, L, ED)

        else:
            delta = delta.transpose(1, 2)
            delta = F.softplus(delta + self.dt_proj.bias)

            if self.config.pscan:
                y = self.selective_scan(x, delta, A, B, C, D)
            else:
                y = self.selective_scan_seq(x, delta, A, B, C, D)

        return y

    def selective_scan(self, x, delta, A, B, C, D):
        # x : (B, L, ED)
        # Δ : (B, L, ED)
        # A : (ED, N)
        # B : (B, L, N)
        # C : (B, L, N)
        # D : (ED)

        # y : (B, L, ED)

        # 计算离散化的A, exp(Δ * A)
        deltaA = torch.exp(delta.unsqueeze(-1) * A)  # (B, L, ED, N)
        # 计算离散化的B, Δ * B
        deltaB = delta.unsqueeze(-1) * B.unsqueeze(2)  # (B, L, ED, N)

        BX = deltaB * (x.unsqueeze(-1))  # (B, L, ED, N)

        hs = pscan(deltaA, BX)

        # 用C将隐藏状态映射回输出空间
        y = (hs @ C.unsqueeze(-1)).squeeze(
            3
        )  # (B, L, ED, N) @ (B, L, N, 1) -> (B, L, ED, 1)

        # 最终加上跳跃连接部分
        y = y + D * x

        return y

    def selective_scan_seq(self, x, delta, A, B, C, D):
        """使用序列方式实现选择性扫描 (非并行)
        参数:
            x : (B, L, ED), 经过卷积和激活的输入序列
            delta : (B, L, ED), 动态生成的时间步参数, 控制A和B的离散化
            A : (ED, N), SSM的状态转移矩阵, 控制遗忘
            B : (B, L, N), SSM的输入矩阵, 控制输入如何影响隐藏状态
            C : (B, L, N), SSM的输出矩阵, 控制隐藏状态如何映射到输出
            D : (ED), 跳跃连接参数, 直接乘在输入x上

            y : (B, L, ED), SSM的输出序列
        """
        # x : (B, L, ED)
        # Δ : (B, L, ED)
        # A : (ED, N)
        # B : (B, L, N)
        # C : (B, L, N)
        # D : (ED)

        # y : (B, L, ED)

        _, L, _ = x.shape

        deltaA = torch.exp(delta.unsqueeze(-1) * A)  # (B, L, ED, N)
        deltaB = delta.unsqueeze(-1) * B.unsqueeze(2)  # (B, L, ED, N)

        BX = deltaB * (x.unsqueeze(-1))  # (B, L, ED, N)

        # h是模型的隐藏状态, 初始化为0, 即记忆为空
        h = torch.zeros(
            x.size(0), self.config.d_inner, self.config.d_state, device=deltaA.device
        )  # (B, ED, N)
        hs = []

        for t in range(0, L):
            # 状态更新公式: h_t = Ā_t * h_{t-1} + B̄_t * x_t
            h = deltaA[:, t] * h + BX[:, t]
            hs.append(h)

        # 收集并堆叠所有时间步的隐藏状态
        hs = torch.stack(hs, dim=1)  # (B, L, ED, N)

        # 用C将隐藏状态映射回输出空间
        y = (hs @ C.unsqueeze(-1)).squeeze(
            3
        )  # (B, L, ED, N) @ (B, L, N, 1) -> (B, L, ED, 1)

        # 最终加上跳跃连接部分
        y = y + D * x

        return y

    # -------------------------- inference -------------------------- #
    """
    Concerning auto-regressive inference

    The cool part of using Mamba : inference is constant wrt to sequence length
    We just have to keep in cache, for each layer, two things :
    - the hidden state h (which is (B, ED, N)), as you typically would when doing inference with a RNN
    - the last d_conv-1 inputs of the layer, to be able to compute the 1D conv which is a convolution over the time dimension
      (d_conv is fixed so this doesn't incur a growing cache as we progress on generating the sequence)
      (and d_conv is usually very small, like 4, so we just have to "remember" the last 3 inputs)

    Concretely, these two quantities are put inside a cache tuple, and are named h and inputs respectively.
    h is (B, ED, N), and inputs is (B, ED, d_conv-1)
    The MambaBlock.step() receives this cache, and, along with outputing the output, alos outputs the updated cache for the next call.

    The cache object is initialized as follows : (None, torch.zeros()).
    When h is None, the selective scan function detects it and start with h=0.
    The torch.zeros() isn't a problem (it's same as just feeding the input, because the conv1d is padded)

    As we need one such cache variable per layer, we store a caches object, which is simply a list of cache object. (See mamba_lm.py)

    关于自回归推理

    使用Mamba的酷炫之处在于: 推理过程与序列长度无关
    我们只需为每个层在缓存中保留两项内容:
    - 隐藏状态h(即(B, ED, N)),这与进行RNN推理时的常规操作一致
        - 该层最后 d_conv-1 个输入,用于计算时间维度的卷积(即1D卷积)
        (d_conv是固定值,因此序列生成过程中缓存不会膨胀)
        (且d_conv通常极小,如4,故只需"记住"最后3个输入)

        具体而言,这两项数据被封装在缓存元组中,分别命名为h和inputs.
        h的结构为(B, ED, N),inputs的结构为(B, ED, d_conv-1)
        MambaBlock.step()接收该缓存,在输出结果的同时,也会输出更新后的缓存以供下次调用.

        缓存对象初始化方式如下:(None, torch.zeros()).
        当h为None时,选择性扫描函数会检测到该情况并以h=0开始计算.
        torch.zeros()不会造成问题(其效果等同于直接输入数据,因为convolution1d会自动填充).

    由于每层都需要一个缓存变量,我们存储了一个 caches 对象,该对象本质上是缓存对象的列表.(详见 mamba_lm.py)
    """

    def step(self, x, cache):
        """自回归推理一步
        参数:
            x : (B, D), 当前时间步的输入, 没有L维度, 当前时间步只有一个token
            cache : (h, inputs)
                h : (B, ED, N), SSM的隐藏状态
                inputs : (B, ED, d_conv-1), 用于卷积的过去输入缓存

            output : (B, D), 当前时间步的输出
            cache : (h, inputs), 更新后的缓存
        """
        # x : (B, D)
        # cache : (h, inputs)
        # h : (B, ED, N)
        # inputs : (B, ED, d_conv-1)

        # y : (B, D)
        # cache : (h, inputs)
        # 长期记忆h 和 短期记忆inputs
        h, inputs = cache

        # 与forward一样, 分为两条分支
        xz = self.in_proj(x)  # (B, 2*ED)
        x, z = xz.chunk(2, dim=1)  # (B, ED), (B, ED)

        # x branch
        # 将inputs和当前输入x拼接, 以便进行卷积
        x_cache = x.unsqueeze(2)
        x = self.conv1d(torch.cat([inputs, x_cache], dim=2))[
            :, :, self.config.d_conv - 1
        ]  # (B, ED)

        x = F.silu(x)
        y, h = self.ssm_step(x, h)

        # z branch
        z = F.silu(z)

        output = y * z
        output = self.out_proj(output)  # (B, D)

        # prepare cache for next call
        inputs = torch.cat([inputs[:, :, 1:], x_cache], dim=2)  # (B, ED, d_conv-1)
        cache = (h, inputs)

        return output, cache

    def ssm_step(self, x, h):
        """根据当前输入和隐藏状态进行SSM一步更新"""
        # x : (B, ED)
        # h : (B, ED, N)

        # y : (B, ED)
        # h : (B, ED, N)

        A = -torch.exp(
            self.A_log.float()
        )  # (ED, N) # todo : ne pas le faire tout le temps, puisque c'est indépendant de la timestep
        D = self.D.float()

        deltaBC = self.x_proj(x)  # (B, dt_rank+2*N)

        delta, B, C = torch.split(
            deltaBC,
            [self.config.dt_rank, self.config.d_state, self.config.d_state],
            dim=-1,
        )  # (B, dt_rank), (B, N), (B, N)
        delta, B, C = self._apply_layernorms(delta, B, C)
        delta = F.softplus(self.dt_proj(delta))  # (B, ED)

        deltaA = torch.exp(delta.unsqueeze(-1) * A)  # (B, ED, N)
        deltaB = delta.unsqueeze(-1) * B.unsqueeze(1)  # (B, ED, N)

        BX = deltaB * (x.unsqueeze(-1))  # (B, ED, N)

        if h is None:
            h = torch.zeros(
                x.size(0),
                self.config.d_inner,
                self.config.d_state,
                device=deltaA.device,
            )  # (B, ED, N)

        h = deltaA * h + BX  # (B, ED, N)

        y = (h @ C.unsqueeze(-1)).squeeze(2)  # (B, ED, N) @ (B, N, 1) -> (B, ED, 1)

        y = y + D * x

        return y, h


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization
    一种比LayerNorm更简单的归一化方法,只使用均方根来归一化输入.
    只对数据进行缩放, 不进行中心化.即, 不关心均值, 只关心标准差.
    """

    def __init__(self, d_model: int, eps: float = 1e-5, use_mup: bool = False):
        super().__init__()

        self.use_mup = use_mup
        self.eps = eps

        # https://arxiv.org/abs/2404.05728, RMSNorm gains prevents muTransfer (section 4.2.3)
        if not use_mup:
            # 可学习的缩放参数
            self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        """
        1. 对输入向量X的每个元素求平方
        2. 计算平方的均值
        3. 对均值加上一个小的常数epsilon以防止除
        4. 计算均值的平方根(即均方根)
        5. 用输入向量X除以均方根, 实现归一化
        """
        output = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

        if not self.use_mup:
            return output * self.weight
        else:
            return output


if __name__ == "__main__":
    pass
