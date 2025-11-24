import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, use_mup: bool = False):
        super().__init__()
        self.use_mup = use_mup
        self.eps = eps

        # 在常規使用中,use_mup 為 False,所以 weight 會被創建
        if not use_mup:
            self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        # 公式核心:x * (1 / sqrt(mean(x^2) + eps))
        output = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

        if not self.use_mup:
            return output * self.weight
        else:
            return output


if __name__ == "__main__":
    # --- 初始化 ---
    batch_size = 1
    seq_len = 2
    d_model = 4  # 模型維度

    # 創建一個 RMSNorm 實例
    rms_norm = RMSNorm(d_model=d_model)

    # 創建一個隨機的輸入張量 (tensor)
    # 模擬一個批次為1,序列長度為2,每個詞向量維度為4的輸入
    x = torch.tensor(
        [[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]], dtype=torch.float32
    )

    print("--- 輸入 ---")
    print("原始輸入 x:\n", x)
    print("x 的形狀:", x.shape)
    print("\n")

    # --- 使用 RMSNorm 模组计算 ---
    output = rms_norm(x)
    print("--- RMSNorm 模組輸出 ---")
    print("歸一化後的 output:\n", output)
    print("output 的形狀:", output.shape)
    print("\n")

    # --- 手動分步計算以進行驗證 ---
    print("--- 手動計算驗證 ---")
    # 步驟 1: 計算 x 的平方
    x_squared = x.pow(2)
    print("1. x 的平方:\n", x_squared)

    # 步驟 2: 沿著最後一個維度 (-1) 計算均值
    # keepdim=True 確保結果的維度是 (1, 2, 1) 而不是 (1, 2),以便後續廣播
    mean_squared = x_squared.mean(-1, keepdim=True)
    print("2. 平方的均值 (mean):\n", mean_squared)

    # 步驟 3: 加上 eps
    mean_squared_eps = mean_squared + rms_norm.eps
    print("3. 加上 eps:\n", mean_squared_eps)

    # 步驟 4: 計算均方根的倒數 (reciprocal of the square root)
    rsqrt_val = torch.rsqrt(mean_squared_eps)
    print("4. 均方根的倒數 (rsqrt):\n", rsqrt_val)

    # 步驟 5: 將原始 x 乘以 rsqrt
    manual_output_no_weight = x * rsqrt_val
    print("5. x * rsqrt (無權重):\n", manual_output_no_weight)

    # 步驟 6: 乘以可學習的 weight (初始值為 [1., 1., 1., 1.])
    manual_output_with_weight = manual_output_no_weight * rms_norm.weight
    print("6. 乘以 weight:\n", manual_output_with_weight)
    print("\n")

    # --- 最終驗證 ---
    are_close = torch.allclose(output, manual_output_with_weight)
    print(f"模組輸出和手動計算結果是否一致? -> {are_close}")
