import torch
import torch.nn.functional as F
from einops import rearrange, repeat


def segsum(x):
    """
    朴素的段累加和计算 (Naive segment sum calculation).

    计算 "任意两点之间参数的累加和".
    输入 x 的形状应为 [..., T],函数会在最后一个维度 (时间维度 T) 上进行计算.
    输出形状为 [..., T, T],其中 output[..., i, j] 表示从 j 到 i 的累加和.
    """
    T = x.size(-1)
    # 在最后一个维度上计算前缀和
    x_cumsum = torch.cumsum(x, dim=-1)

    # 利用广播机制计算段累加: cumsum[i] - cumsum[j]
    # x_segsum[i, j] = sum(x[j+1...i])
    x_segsum = x_cumsum[..., :, None] - x_cumsum[..., None, :]

    # 构造下三角掩码 (Mask)
    # diagonal=0 表示包含对角线,因为我们需要计算从 j 到 i 的路径
    mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=0)

    # 将上三角区域填充为 -inf
    # 这样在做 exp() 时会变成 0,保证因果性 (未来的输入不影响过去)
    x_segsum = x_segsum.masked_fill(~mask, -float("inf"))
    return x_segsum


def ssd(x, A, B, C, chunk_size, initial_states=None):
    """
    结构化状态空间对偶 (Structured State Space Duality, SSD) - 用于调试的最小实现

    参数:
        x: 输入数据 [B, L, H, P]
        A: 状态转移参数 [H] (这里为了简化,假设 A 是时间不变量且未离散化,或者已包含了 dt)
        B: 输入矩阵 [B, L, G, N]
        C: 输出矩阵 [B, L, G, N]
        chunk_size: 块大小 (Q)
        initial_states: 初始状态 (可选)
    """
    # 获取维度信息
    B_batch, L, H, P = x.shape
    _, _, G, N = B.shape

    assert G == 1, "为了调试简单起见,我们假设 n_groups=1"
    assert L % chunk_size == 0, "序列长度必须能被 chunk_size 整除"

    print(f"\n--- SSD 算法开始 ---")
    print(f"输入形状: x={x.shape}, A={A.shape}, B={B.shape}, C={C.shape}")
    print(f"超参数: L={L}, chunk_size(Q)={chunk_size}, H={H}, P={P}, N={N}")

    # 1. 重排为块 (Rearrange into chunks)
    # 将序列长度 L 切分为 C_num 个长度为 Q 的块
    # [B, L, H, P] -> [B, C_num, Q, H, P]
    x_chunked = rearrange(x, "b (c q) h p -> b c q h p", q=chunk_size)
    B_chunked = rearrange(B, "b (c q) g n -> b c q g n", q=chunk_size)
    C_chunked = rearrange(C, "b (c q) g n -> b c q g n", q=chunk_size)

    C_num = L // chunk_size
    print(f"\n1. 切分后的 x 形状: {x_chunked.shape} (块数量 C_num={C_num})")

    # 2. 块内计算 (Intra-chunk computation)
    # 目标: 计算每个块内部的注意力图 (即衰减矩阵 L_seg)
    # 形状变换: [H] -> [B, C_num, H, Q]
    A_chunked_for_segsum = repeat(A, "h -> b c h q", b=B_batch, c=C_num, q=chunk_size)

    # 计算段累加和 (对数域的衰减矩阵)
    # 输入: [B, C_num, H, Q], 输出: [B, C_num, H, Q, Q]
    L_seg_log = segsum(A_chunked_for_segsum)
    L_seg = torch.exp(L_seg_log)  # 从对数域转回线性域

    print(f"2. 块内衰减矩阵 L_seg 形状: {L_seg.shape}")
    print(f"   示例 L_seg (第0块, 第0头):\n{L_seg[0, 0, 0]}")

    # 计算块内输出 Y_diag (类似 Attention 的 V @ Attention_Matrix)
    # einsum 维度解析:
    # b: batch, c: chunk, h: head
    # q: 输出时间步 (Q), r: 输入时间步 (Q)
    # n: 状态维度, p: 特征维度
    # 公式: C(q,n) * B(r,n) * L(q,r) * x(r,p) -> Output(q,p)
    Y_diag = torch.einsum(
        "bcqhn, bcrhn, bchqr, bcrhp -> bcqhp", C_chunked, B_chunked, L_seg, x_chunked
    )
    print(f"   Y_diag (块内计算输出) 形状: {Y_diag.shape}")

    # 3. 块间递归 (Inter-chunk recurrence)
    # 目标: 计算每个块产生的最终状态,并传递给下一个块

    # 3.1 计算每个块产生的新状态 (State summary)
    # 我们需要的是一个块内从开头到结尾的累积衰减.
    # 这对应于 L_seg_log 矩阵中,最后一行 (q=chunk_size-1) 的值.
    # 取出 [..., Q-1, :] 切片,形状变为 [B, C_num, H, Q]
    decay_states_log = L_seg_log[..., chunk_size - 1, :]
    decay_states = torch.exp(decay_states_log)  # [B, C_num, H, Q]

    # 计算每个块产生的新状态
    # 公式: B * decay * x -> State
    states = torch.einsum(
        "bcrhn, bchr, bcrhp -> bchpn", B_chunked, decay_states, x_chunked
    )
    print(f"\n3. 每个块产生的新状态 (states) 形状: {states.shape}")
    print(f"   示例状态 (第0块):\n{states[0, 0, 0]}")

    # 3.2 递归传递状态 (The actual recurrence scan)
    # 计算跨越整个块的总衰减因子 (Chunk decay).
    # 这等于 A 在整个块长度 Q 上的累加和的指数.
    # A_chunked_for_segsum 是 [B, C, H, Q],在最后一个维度 Q 上求和.
    decay_chunk = torch.exp(torch.sum(A_chunked_for_segsum, dim=-1))  # [B, C_num, H]

    new_states = torch.zeros_like(states)
    if initial_states is None:
        initial_states = torch.zeros_like(states[:, 0])

    # 核心递归循环: h_t = A_chunk * h_{t-1} + state_t
    current_state = initial_states
    for i in range(C_num):
        # decay_chunk(b,h) * current_state(b,h,p,n) -> (b,h,p,n)
        new_states[:, i] = (
            torch.einsum("bh, bhpn -> bhpn", decay_chunk[:, i], current_state)
            + states[:, i]
        )
        current_state = new_states[:, i]
        print(f"   递归步骤 {i}: 状态已更新.")
        if i == 0:
            print(f"     第0块输出的状态 (h_1):\n{current_state[0,0]}")

    print(f"   最终所有块间状态 (new_states) 形状: {new_states.shape}")

    # 4. 状态到输出的转换 (State-to-Output conversion)
    # 目标: 将历史状态 (new_states) 投影回当前块的每个时间步

    # 计算历史状态对当前块内每个时刻的影响衰减.
    # 这对应于 L_seg_log 矩阵中,第一列 (r=0) 的值,代表从块起始时刻到当前时刻 q 的衰减.
    # 取出 [..., :, 0] 切片,形状变为 [B, C_num, H, Q]
    state_decay_out_log = L_seg_log[..., :, 0]
    state_decay_out = torch.exp(state_decay_out_log)  # [B, C_num, H, Q]

    # Y_off = C * state * decay
    # 将上一个块传过来的状态,通过 C 投影出来,并加上衰减,叠加到当前输出上
    Y_off = torch.einsum(
        "bcqhn, bchpn, bchq -> bcqhp", C_chunked, new_states, state_decay_out
    )
    print(f"\n4. Y_off (历史状态对输出的贡献) 形状: {Y_off.shape}")

    # 5. 最终组合 (Final combination)
    # 最终结果 = 块内结果 (Diagonal) + 历史影响 (Off-diagonal)
    Y = Y_diag + Y_off

    # 重排回原始序列形状
    # [B, C_num, Q, H, P] -> [B, L, H, P]
    Y = rearrange(Y, "b c q h p -> b (c q) h p")

    print(f"\n--- SSD 算法结束 ---")
    print(f"最终输出 Y 形状: {Y.shape}")

    return Y, current_state


# 构造调试数据
torch.manual_seed(42)  # 固定随机种子,保证结果可复现

# 参数符号	全称	            含义与作用	                                 维度关系/备注
# L	       Sequence Length	   输入序列的总长度 (时间步数).
# H	       Number of Heads	   多头机制的头数.输入数据被分为 H 个独立的流.
# P	       Head Dimension	   每个头的隐藏特征维度	                         Dinner ​= H × P
# N	       State Dimension	   每个头的每个特征通道对应的隐状态特征大小.	   状态张量形状通常包含 ...H, P, N
# Q	       Chunk Size	       SD 算法中进行并行矩阵计算的时间块长度.	      序列被分为 L/Q 个块
# G	       Number of Groups	   SM 动态参数 (B,C) 的共享组数.用于减少参数量.	  G 整除 H.B,C 形状包含 G 而非 H
# Hyperparameters
B = 1  # Batch size
L = 6  # Sequence length
H = 1  # Number of heads
P = 2  # Head dimension
N = 2  # State dimension
Q = 3  # Chunk size (L=6, Q=3 -> 2 chunks)
G = 1  # n_groups (simplified)

print(f"Creating dummy data with: B={B}, L={L}, H={H}, P={P}, N={N}, Q={Q}\n")

# Inputs (使用简单的整数以便观察)
# x: [1, 6, 1, 2]
x = torch.arange(L * P, dtype=torch.float32).reshape(B, L, H, P)
# x 的内容类似:
# [[[ 0.,  1.]], [[ 2.,  3.]], [[ 4.,  5.]],  <- Chunk 1
#  [[ 6.,  7.]], [[ 8.,  9.]], [[10., 11.]]]  <- Chunk 2
print("Input x (first 3 steps):\n", x[0, :3, 0, :])

# SSM Parameters (随机初始化,A 保持为负以稳定)
A = -torch.rand(H, dtype=torch.float32)  # [H] -> [-0.x]
B_param = torch.randn(B, L, G, N)  # [B, L, G, N]
C_param = torch.randn(B, L, G, N)  # [B, L, G, N]
dt = torch.rand(B, L, H)  # [B, L, H] -> [0.x]

# 为了简化 SSD 的输入要求,我们先对 B, C, A 做一些预处理
# 在 Mamba2Block 中,A 是 A_log,B, C 是线性层输出.
# 这里我们直接模拟 SSD 接收到的离散化后的输入.
# 假设输入的 B, C 已经是离散化好的 (dt * B_raw)
# 假设输入的 A 已经是离散化好的 (dt * A_log) 的对数形式
# 为了让 debug 更直观,我们让 A 的衰减非常小 (接近 0),这样状态传递更明显
A_debug = torch.tensor([-0.01] * H, dtype=torch.float32)

print("\nRunning SSD with debug data...")

# 运行 SSD
Y_out, final_state = ssd(x, A_debug, B_param, C_param, Q)

print("\n--- Final Check ---")
# 检查输出形状是否与输入 x 一致
print(f"Input x shape:  {x.shape}")
print(f"Output Y shape: {Y_out.shape}")
assert x.shape == Y_out.shape

# 打印前几个输出值看看样子
print("\nOutput Y (first 3 steps):\n", Y_out[0, :3, 0, :])
print("\nFinal SSM State (h_L):\n", final_state[0, 0, :])

print("\nDebugging finished successfully!")
