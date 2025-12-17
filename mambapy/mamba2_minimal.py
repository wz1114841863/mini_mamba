"""
mamba2-minimal
==============

A minimal, single-file implementation of the Mamba-2 model in PyTorch.

> **Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality**
> Authors: Tri Dao, Albert Gu
> Paper: https://arxiv.org/abs/2405.21060
"""

import json
import torch
import torch.nn.functional as F

from dataclasses import dataclass
from typing import Iterable, NamedTuple, TypeAlias, cast
from einops import rearrange, repeat
from torch import LongTensor, Tensor, nn

Device: TypeAlias = str | torch.device | None


@dataclass
class Mamba2Config:
    d_model: int  # model dimension (D)
    n_layer: int = 24  # number of Mamba-2 layers in the language model
    d_state: int = 128  # state dimension (N)
    d_conv: int = 4  # convolution kernel size
    expand: int = 2  # expansion factor (E)
    headdim: int = 64  # head dimension (P)
    chunk_size: int = 64  # matrix partition size (Q)
    vocab_size: int = 50277
    pad_vocab_size_multiple: int = 16

    def __post_init__(self):
        self.d_inner = self.expand * self.d_model
        assert self.d_inner % self.headdim == 0
        self.nheads = self.d_inner // self.headdim
        if self.vocab_size % self.pad_vocab_size_multiple != 0:
            self.vocab_size += (
                self.pad_vocab_size_multiple
                - self.vocab_size % self.pad_vocab_size_multiple
            )


class InferenceCache(NamedTuple):
    # batch: 批次大小
    # d_conv: 卷积核大小, 默认为4
    # d_inner + 2 * d_state: xBC的维度大小
    conv_state: Tensor  # (batch, d_inner + 2 * d_state, d_conv)

    # nheads: 注意力头数量
    # headdim: 每个注意力头的维度大小
    # d_state: 状态维度大小
    # Mamba-2中, 对于每一个head, 状态是一个P * N的矩阵
    ssm_state: Tensor  # (batch, nheads, headdim, d_state)

    @staticmethod
    def alloc(batch_size: int, args: Mamba2Config, device: Device = None):
        # 用于初始化全零的推理缓存
        return InferenceCache(
            torch.zeros(
                batch_size, args.d_inner + 2 * args.d_state, args.d_conv, device=device
            ),
            torch.zeros(
                batch_size, args.nheads, args.headdim, args.d_state, device=device
            ),
        )


class Mamba2LMHeadModel(nn.Module):
    def __init__(self, args: Mamba2Config, device: Device = None):
        super().__init__()
        self.args = args
        self.device = device

        self.backbone = nn.ModuleDict(
            dict(
                # 词嵌入层: 将Token ID映射到d_model维度的向量(vocab -> D)
                embedding=nn.Embedding(args.vocab_size, args.d_model, device=device),
                # 堆叠的Mamba-2层
                layers=nn.ModuleList(
                    [
                        nn.ModuleDict(
                            dict(
                                # 每一层包含一个 Mamba2 Mixer 和一个 RMSNorm
                                mixer=Mamba2(args, device=device),
                                norm=RMSNorm(args.d_model, device=device),
                            )
                        )
                        for _ in range(args.n_layer)
                    ]
                ),
                # 最后的归一化层
                norm_f=RMSNorm(args.d_model, device=device),
            )
        )
        # 语言模型头: 将d_model维度的向量映射回词汇表大小的logits (D -> vocab)
        self.lm_head = nn.Linear(
            args.d_model, args.vocab_size, bias=False, device=device
        )
        # 权重绑定: 共享嵌入层和输出层的权重
        self.lm_head.weight = self.backbone.embedding.weight

    @staticmethod
    def from_pretrained(huggingface_model_id: str, device: Device = None):
        from transformers.utils import CONFIG_NAME, WEIGHTS_NAME
        from transformers.utils.hub import cached_file

        # 加载配置文件和权重文件
        config_path = cached_file(huggingface_model_id, CONFIG_NAME)
        assert config_path, "Failed to get huggingface config file"
        state_dict_path = cached_file(huggingface_model_id, WEIGHTS_NAME)
        assert state_dict_path, "Failed to get huggingface state dict file"

        config = json.load(open(config_path))
        args = Mamba2Config(
            d_model=config["d_model"],
            n_layer=config["n_layer"],
            vocab_size=config["vocab_size"],
            pad_vocab_size_multiple=config["pad_vocab_size_multiple"],
        )

        # 加载模型权重
        map_location = "cpu" if device is None else device
        state_dict = torch.load(
            state_dict_path, weights_only=True, map_location=map_location, mmap=True
        )
        # 初始化模型并加载权重
        model = Mamba2LMHeadModel(args, device=device)
        model.load_state_dict(state_dict)
        model.eval()
        return model

    def forward(
        self, input_ids: LongTensor, h: list[InferenceCache] | list[None] | None = None
    ) -> tuple[LongTensor, list[InferenceCache]]:
        """
        Arguments
            input_ids: (batch, seqlen) tokens from `EleutherAI/gpt-neox-20b` tokenizer
            h: hidden states for inference step. If present the constant-time
               (wrt sequence length) inference path will be taken, input_ids
               should have shape (batch, 1) containing the next batch of prompt
               token.
            input_ids: 输入的 Token IDs.
            h: 隐藏状态缓存.
               - 如果为 None,说明是并行的 Prefill 阶段(处理整个 Prompt).
               - 如果不为 None,说明是逐 Token 的生成阶段.

        Return (logits, h)
            logits: (batch, seqlen, vocab_size)
            h: updated inference cache after processing `input_ids`
        """
        seqlen = input_ids.shape[1]

        if h is None:
            # 如果没有提供缓存, 初始化一个空列表, 以便后续代码统一处理
            h = [None for _ in range(self.args.n_layer)]

        # 词嵌入查找
        x = self.backbone.embedding(input_ids)

        # 逐层处理输入
        for i, layer in enumerate(self.backbone.layers):
            # Pre-Norm 结构:先 Norm,再进 Mixer
            # layer.mixer 会根据 h[i] 是否为 None 自动选择
            #   并行模式 (SSD) 或 递归模式 (Step)
            y, h[i] = layer.mixer(layer.norm(x), h[i])
            # 残差连接
            x = y + x

        # 最终归一化和线性变换到词汇表大小
        x = self.backbone.norm_f(x)
        logits = self.lm_head(x)

        # 返回 logits 和更新后的缓存
        return logits[:, :seqlen], cast(list[InferenceCache], h)

    def generate(
        self,
        input_ids: LongTensor,
        max_new_length: int = 20,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 1.0,
        eos_token_id: int = 0,
    ) -> Iterable[tuple[int, list[InferenceCache]]]:
        # 分离 Prompt (prefix) 和 最后一个 Token (tokens)
        # prefix 用于构建历史状态,tokens 是生成的起点
        prefix, tokens = input_ids[:-1], input_ids[-1:].unsqueeze(0)

        # Process prompt
        # The input sequence to forward (non-inference path) must have length multiple that of chunk_size.
        # We split out excess tokens so that n_chunked tokens can be processed by one forward call and
        # process the rest in multiple inference steps.
        # 处理 Prompt 部分
        # 计算可以被 chunk_size 整除的最大长度.
        # 为什么要这样做?因为 SSD 算法要求序列长度必须是 chunk_size 的整数倍才能并行.
        n_chunked = (prefix.shape[0] // self.args.chunk_size) * self.args.chunk_size

        # 并行处理主要部分
        if n_chunked > 0:
            # 直接调用 self(),不传 h.
            # 这会触发 Mamba2.forward 中的并行 SSD 算法.
            # 这一步非常快,一次性算完 n_chunked 个 Token 的状态.
            _, h = self(prefix[:n_chunked].unsqueeze(0), None)
        else:
            # 如果 Prompt 太短(连一个 chunk 都不到),初始化空状态
            h = [
                InferenceCache.alloc(1, self.args, device=self.device)
                for _ in range(self.args.n_layer)
            ]

        # 串行处理剩余部分
        # 对于剩下的一小截(不足一个 chunk_size 的部分),只能逐个 Token 处理
        # 以便精确更新状态 h.
        for i in range(n_chunked, prefix.shape[0]):
            _, h = self(prefix[i : i + 1].unsqueeze(0), h)

        # Generate
        for _ in range(max_new_length):
            with torch.no_grad():
                # 传入当前 Token 和历史状态 h
                # 这一步调用的是self.forward 和 底层的Mamba2.step (O(1) 复杂度)
                out, h = self(tokens, h)
            # 取最后一个时间步的 logits
            logits = out[0, -1]

            # 以下是标准的采样逻辑
            if temperature != 1.0:
                logits = logits / temperature
            if top_k > 0:
                # 保留 top_k 个最高概率的 token, 其余设为 -inf
                indices_to_remove = logits < torch.topk(logits, k=top_k)[0][-1]
                logits[indices_to_remove] = -torch.inf
            if top_p < 1.0:
                # Nucleus sampling: 保留累计概率达到 top_p 的 token
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cum_probs > 0.5
                # 移位确保至少保留一个 token
                sorted_indices_to_remove[1:] = sorted_indices_to_remove[:-1].clone()
                sorted_indices_to_remove[0] = False
                indices_to_remove = sorted_indices[sorted_indices_to_remove]
                logits[indices_to_remove] = -torch.inf
            # Softmax 转概率并采样下一个 token
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            # 如果采样到 EOS token, 则停止生成
            if next_token.item() == eos_token_id:
                return
            # 准备下一个时间步的输入
            tokens = next_token.unsqueeze(0)
            # yield 结果, 实现流式输出
            yield cast(int, next_token.item()), h


class Mamba2(nn.Module):
    def __init__(self, args: Mamba2Config, device: Device = None):
        super().__init__()
        self.args = args
        self.device = device

        # 超级投影层
        # Order: (z, x, B, C, dt)
        # d_in_proj 计算逻辑:
        #   2 * d_inner: 对应 (z, x) 的部分,维度都是 E*D
        #   2 * d_state: 对应 (B, C) 的部分,维度是 N (Head共有)
        #   nheads:      对应 (dt) 的部分,每个 Head 一个步长
        d_in_proj = 2 * args.d_inner + 2 * args.d_state + args.nheads
        self.in_proj = nn.Linear(args.d_model, d_in_proj, bias=False, device=device)

        # 局部卷积
        # 在进入 SSM 状态方程之前,先对输入进行简单的局部混合.
        # 这防止了 SSM 对 token 过于独立的依赖,增强了局部特征提取能力.
        conv_dim = args.d_inner + 2 * args.d_state  # 卷积只作用于 xBC 部分
        self.conv1d = nn.Conv1d(
            in_channels=conv_dim,
            out_channels=conv_dim,
            kernel_size=args.d_conv,
            groups=conv_dim,  # Depthwise 卷积,每个通道独立计算,参数量少
            padding=args.d_conv - 1,
            device=device,
        )

        # dt_bias: 步长Delta的偏置, 初始化会对长距离依赖有很大影响
        self.dt_bias = nn.Parameter(torch.empty(args.nheads, device=device))

        # A_log: 状态转移矩阵 A.
        # 注意:这里存的是 Log 形式,是为了保证 A = -exp(A_log) 始终为负数.
        # 在控制理论中,A 为负数保证了系统是稳定的(状态会随时间衰减,而不是爆炸).
        self.A_log = nn.Parameter(torch.empty(args.nheads, device=device))

        # D: 跳跃连接 (Skip Connection),类似于残差,允许信号不经过 SSM 直接通过.
        self.D = nn.Parameter(torch.empty(args.nheads, device=device))

        # 输出层
        # 对 SSM 输出进行归一化和线性变换回 d_model 维度
        self.norm = RMSNorm(args.d_inner, device=device)
        self.out_proj = nn.Linear(args.d_inner, args.d_model, bias=False, device=device)

    def forward(self, u: Tensor, h: InferenceCache | None = None):
        """
        Arguments
            u: (batch, seqlen, d_model) input. seqlen should be a multiple of chunk_size.
            h: hidden states for inference step. Initialized to 0s if not present.

        Return (y, h)
            y: (batch, seqlen, d_model) output
            h: updated inference cache after processing `u`
        """
        # 如果提供了隐藏状态 h, 则进入逐步推理模式
        # 否则可能是训练或并行的 Prefill 模式
        if h:
            return self.step(u, h)

        # 获取参数A
        A = -torch.exp(self.A_log)  # (nheads,), 确保为负

        # 超级投影 + 切分
        zxbcdt = self.in_proj(u)  # (batch, seqlen, d_in_proj)

        # 切分出 z(门控), xBC(SSM输入), dt(步长)
        # 注意 x, B, C 暂时还在一块,因为它们都要过卷积
        z, xBC, dt = torch.split(
            zxbcdt,
            [
                self.args.d_inner,
                self.args.d_inner + 2 * self.args.d_state,
                self.args.nheads,
            ],
            dim=-1,
        )

        # 处理步长 dt
        # softplus 保证步长必须为正数 (时间不能倒流)
        dt = F.softplus(dt + self.dt_bias)  # (batch, seqlen, nheads)

        # 局部卷积
        # Pad or truncate xBC seqlen to d_conv
        # 这一步有点繁琐,因为 PyTorch 的 Conv1d 需要 (Batch, Channel, Seq) 格式
        # 而这里是 (Batch, Seq, Channel),所以需要 transpose 转置两次.
        # padding 逻辑:为了确保因果性(不能看未来),需要特殊的 padding 处理.
        conv_state = F.pad(
            rearrange(xBC, "b l d -> b d l"), (self.args.d_conv - u.shape[1], 0)
        )

        xBC = silu(
            self.conv1d(xBC.transpose(1, 2)).transpose(1, 2)[:, : u.shape[1], :]
        )  # (batch, seqlen, d_inner + 2 * d_state))

        # 切分 x, B, C 并重排为 Multi-head 格式
        # 这是 Mamba-2 的关键:将特征维度拆分为 (Heads, HeadDim)
        x, B, C = torch.split(
            xBC, [self.args.d_inner, self.args.d_state, self.args.d_state], dim=-1
        )
        x = rearrange(x, "b l (h p) -> b l h p", p=self.args.headdim)

        # 调用 SSD 核心算法
        # 输入经过 dt 缩放:这是 SSM 的离散化过程 (Discretization)
        # 连续系统 -> 离散系统:x_bar = x * dt
        y, ssm_state = ssd(
            x * dt.unsqueeze(-1),
            A * dt,
            # B 和 C 需要广播 (Broadcast) 以匹配 Head 维度
            # 在 Mamba-2 中,同一个 Head 的不同通道共享 B 和 C 的动力学
            rearrange(B, "b l n -> b l 1 n"),
            rearrange(C, "b l n -> b l 1 n"),
            self.args.chunk_size,
            device=self.device,
        )

        # 后处理
        # 加上 D 分支 (类似 ResNet 的残差,这里是 SSM 内部的直通梯)
        y = y + x * self.D.unsqueeze(-1)
        y = rearrange(y, "b l h p -> b l (h p)")  # 拼回大向量
        y = self.norm(y, z)  # 利用 z 进行门控 (Gated) 归一化
        y = self.out_proj(y)  # 投影回 d_model

        # 构建新的隐藏状态缓存
        h = InferenceCache(conv_state, ssm_state)
        return y, h

    def step(self, u: Tensor, h: InferenceCache) -> tuple[Tensor, InferenceCache]:
        """Take a single inference step for the current input and hidden state

        Unlike attention-based models, RNN-based models (eg Mamba) does not need
        to look back at all the past tokens to generate a new token. Instead a
        hidden state (initialized to 0s initially) is updated for each input and
        passed to the next inference step. This means that the total inference
        time is linear with respect to the sequence length instead of quadratic
        in attention's case.

        Arguments
            u: (batch, 1, d_model)
            h: initial/running hidden state

        Return (y, h)
            y: (batch, 1, d_model)
            h: updated hidden state
        """
        assert u.shape[1] == 1, "Only one token can be decoded per inference step"

        # 投影与切分
        zxbcdt = self.in_proj(u.squeeze(1))  # (batch, d_in_proj)
        z, xBC, dt = torch.split(
            zxbcdt,
            [
                self.args.d_inner,
                self.args.d_inner + 2 * self.args.d_state,
                self.args.nheads,
            ],
            dim=-1,
        )

        # 手动执行卷积
        # 因为只有一个 Token,不能直接调 Conv1d(它需要序列).
        # 我们必须手动操作缓存 conv_state.
        # Advance convolution input
        # 滚动缓存:像传送带一样,把旧数据挤出去,新数据 xBC 放进来
        h.conv_state.copy_(torch.roll(h.conv_state, shifts=-1, dims=-1))
        h.conv_state[:, :, -1] = xBC

        # Convolution step
        # 卷积计算:点积求和 + 偏置 + 激活
        # 这本质上就是计算 convolution 在最后一个位置的值
        xBC = torch.sum(
            h.conv_state * rearrange(self.conv1d.weight, "d 1 w -> d w"), dim=-1
        )
        xBC += self.conv1d.bias
        xBC = silu(xBC)

        # 切分 x, B, C
        x, B, C = torch.split(
            xBC, [self.args.d_inner, self.args.d_state, self.args.d_state], dim=-1
        )
        # 离散化 SSM 步进
        # 这是 RNN 的核心公式:h_t = A_bar * h_{t-1} + B_bar * x_t
        A = -torch.exp(self.A_log)  # (nheads,)

        # SSM step
        dt = F.softplus(dt + self.dt_bias)  # (batch, nheads)
        # 计算离散化的 A (dA) 和 B (dBx)
        # dA = exp(A * dt) -> 状态衰减系数
        dA = torch.exp(dt * A)  # (batch, nheads)
        # 准备 x 的多头维度
        x = rearrange(x, "b (h p) -> b h p", p=self.args.headdim)
        # 计算当前的输入项:dBx = B * x * dt
        # einsum 解释:
        #   bh (dt) * bn (B) * bhp (x) -> bhpn (输入增量矩阵)
        #   这就是为什么 ssm_state 是 (Batch, Head, P, N) 维度的原因
        dBx = torch.einsum("bh, bn, bhp -> bhpn", dt, B, x)

        # 更新 SSM 状态
        # 新状态 = 旧状态 * 衰减 + 输入增量
        # 原地更新 copy_ 以节省内存分配开销
        h.ssm_state.copy_(h.ssm_state * rearrange(dA, "b h -> b h 1 1") + dBx)
        # y = C * h_t
        # einsum 解释: bhpn (状态) * bn (C) -> bhp (输出)
        y = torch.einsum("bhpn, bn -> bhp", h.ssm_state, C)
        # 加上 D 分支
        y = y + rearrange(self.D, "h -> h 1") * x
        # 输出投影
        y = rearrange(y, "b h p -> b (h p)")
        y = self.norm(y, z)
        y = self.out_proj(y)

        return y.unsqueeze(1), h


def segsum(x: Tensor, device: Device = None) -> Tensor:
    """Stable segment sum calculation.
    计算"任意两点之间A参数的累加和", 并将结果整理成一个下三角矩阵.
    `segsum` 是一个**辅助数学工具函数**. 它利用 GPU 擅长的并行 `cumsum` 操作,将原本需要递归计算的"随时间衰减系数",一次性转化为了一个二维的"相互作用矩阵".这使得 Mamba-2 能够利用矩阵乘法(Tensor Cores)来并行计算整个序列的状态
    `exp(segsum(A))` produces a 1-semiseparable matrix, which is equivalent to a scalar SSM.

    Source: https://github.com/state-spaces/mamba/blob/219f03c840d5a44e7d42e4e728134834fddccf45/mamba_ssm/modules/ssd_minimal.py#L23-L32
    """
    T = x.size(-1)
    # 扩展维度 (Repeat)
    # 把向量 x 复制 T 次,变成一个 T*T 的矩阵.
    # 此时每一列都是 [a0, a1, a2]
    # 形状: (Batch, T, T)
    x = repeat(x, "... d -> ... d e", e=T)
    # 构造下三角掩码 (Masking - Step 1)
    # mask: 保留对角线以下的区域 (diagonal=-1 表示不含主对角线)
    # 这是为了因果性,且通常 segsum 定义是不包含起点的.
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=device), diagonal=-1)
    # 填零 (Fill 0)
    # 不在 mask 里的地方填 0.
    # 矩阵变为:
    # [[ 0,  0,  0],
    #  [a0,  0,  0],
    #  [a0, a1,  0]]  <-- 注意这里实际上取决于 repeat 的方向和 cumsum 的维度,
    #                     但在概念上它准备对其进行列向累加
    x = x.masked_fill(~mask, 0)

    # 累加求和 (Cumsum)
    # 沿着 dim=-2 (也就是列方向/时间方向) 累加.
    # 这步计算出了从 j 到 i 的所有 a 的和
    x_segsum = torch.cumsum(x, dim=-2)

    # 再次掩码与填充负无穷 (Fill -inf)
    # 这次包含主对角线 (diagonal=0).
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=device), diagonal=0)

    # 将上三角区域填为 -inf.
    # 为什么是 -inf?因为下一步要做 exp.
    # exp(-inf) = 0.这意味着"未来的输入对过去没有影响"(因果性)
    x_segsum = x_segsum.masked_fill(~mask, -torch.inf)
    return x_segsum


def ssd(x, A, B, C, chunk_size, initial_states=None, device: Device = None):
    """Structed State Space Duality (SSD) - the core of Mamba-2

    This is almost the exact same minimal SSD code from the blog post.

    Arguments
        x: (batch, seqlen, n_heads, d_head)
        A: (batch, seqlen, n_heads)
        B: (batch, seqlen, n_heads, d_state)
        C: (batch, seqlen, n_heads, d_state)

    Return
        y: (batch, seqlen, n_heads, d_head)

    Source
     1. https://tridao.me/blog/2024/mamba2-part3-algorithm/
     2. https://github.com/state-spaces/mamba/blob/219f03c840d5a44e7d42e4e728134834fddccf45/mamba_ssm/modules/ssd_minimal.py#L34-L78
    """
    assert x.shape[1] % chunk_size == 0

    # Rearrange into chunks
    x, A, B, C = [
        rearrange(m, "b (c l) ... -> b c l ...", l=chunk_size) for m in (x, A, B, C)
    ]

    A = rearrange(A, "b c l h -> b h c l")
    A_cumsum = torch.cumsum(A, dim=-1)

    # 1. Compute the output for each intra-chunk (diagonal blocks)
    # 计算块内的衰减矩阵 L (Mask)
    # 这就是前面segsum,结果是一个下三角矩阵
    L = torch.exp(segsum(A, device=device))

    # 计算块内输出 Y_diag = C * (L * B * x)
    # 这里的 einsum 实际上是在做类似 Attention 的操作:
    # Query(C) * Mask(L) * Key(B) * Value(x)
    Y_diag = torch.einsum("bclhn, bcshn, bhcls, bcshp -> bclhp", C, B, L, x)

    # 2. Compute the state for each intra-chunk
    # 计算当前块产生的最终状态
    # 也就是计算:如果在该块刚开始时状态为0, 读完这64个token后,状态变成了什么?
    # (right term of low-rank factorization of off-diagonal blocks; B terms)
    decay_states = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum)
    states = torch.einsum("bclhn, bhcl, bclhp -> bchpn", B, decay_states, x)

    # 3. Compute the inter-chunk SSM recurrence; produces correct SSM states at chunk boundaries
    # (middle term of factorization of off-diag blocks; A terms)
    # 真正的 SSM 递归
    # 这部分是串行的(或者叫扫描 scan)
    # new_state = old_state * chunk_decay + current_chunk_contribution
    # 这一步把孤立的块串联了起来
    if initial_states is None:
        initial_states = torch.zeros_like(states[:, :1])
    states = torch.cat([initial_states, states], dim=1)
    decay_chunk = torch.exp(segsum(F.pad(A_cumsum[:, :, :, -1], (1, 0)), device=device))
    new_states = torch.einsum("bhzc, bchpn -> bzhpn", decay_chunk, states)
    states, final_state = new_states[:, :-1], new_states[:, -1]

    # 4. Compute state -> output conversion per chunk
    # (left term of low-rank factorization of off-diagonal blocks; C terms)
    # Y_off = C * State * Decay
    # 把上一个块传过来的状态,通过 C 投影出来,并加上衰减,叠加到当前输出上
    state_decay_out = torch.exp(A_cumsum)
    Y_off = torch.einsum("bclhn, bchpn, bhcl -> bclhp", C, states, state_decay_out)

    # Add output of intra-chunk and inter-chunk terms (diagonal and off-diagonal blocks)
    # 最终结果 = 块内结果 + 历史影响
    Y = rearrange(Y_diag + Y_off, "b c l h p -> b (c l) h p")

    return Y, final_state


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5, device: Device = None):
        """Gated Root Mean Square Layer Normalization

        Paper: https://arxiv.org/abs/1910.07467
        """
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d, device=device))

    def forward(self, x, z=None):
        if z is not None:
            x = x * silu(z)
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def silu(x):
    """Applies the Sigmoid Linear Unit (SiLU), element-wise.

    Define this manually since torch's version doesn't seem to work on MPS.
    """
    return x * F.sigmoid(x)
