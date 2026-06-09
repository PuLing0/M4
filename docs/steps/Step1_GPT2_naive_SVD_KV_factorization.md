# Step1 - GPT-2 naive SVD KV Factorization

## 1. Step 目标

本步骤实现 GPT-2 的最小版 MHA → MLA-like conversion：

> 对 GPT-2 每层的 Key/Value projection 做 naive truncated SVD，将原始完整 KV 投影改写成 latent-KV 形式。

原始 GPT-2 每层 attention：

\[
Q = hW_Q + b_Q
\]

\[
K = hW_K + b_K
\]

\[
V = hW_V + b_V
\]

Step1 只转换 K/V，不改 Q：

\[
Q = hW_Q + b_Q
\]

\[
c^{KV}=hD^{KV}
\]

\[
K=c^{KV}U^K+b_K
\]

\[
V=c^{KV}U^V+b_V
\]

核心近似为：

\[
[W_K,W_V] \approx D^{KV}[U^K,U^V]
\]

本步骤不处理：

- RoPE；
- NoPE；
- shared \(k^R\)；
- Q low-rank；
- MLA-to-MLA merging。

GPT-2 没有 RoPE，因此本步骤只用于验证 low-rank latent KV conversion 的基础逻辑。

---

## 2. 输入与输出

### 2.1 输入模型

本地 GPT-2 路径：

```text
/Users/sijuzheng/research/project/model_merging/model/gpt2
```

已验证模型信息：

```text
model_type: gpt2
params: 124,439,808
layers: 12
hidden_size: 768
heads: 12
```

### 2.2 输出目录

建议输出到：

```text
/Users/sijuzheng/research/project/model_merging/project/outputs/gpt2_svd_rank{r}/
```

例如 rank=128：

```text
/Users/sijuzheng/research/project/model_merging/project/outputs/gpt2_svd_rank128/
```

### 2.3 每层输出内容

对每层保存：

```python
{
    "D_kv": D_kv,      # [768, r]
    "U_k": U_k,        # [r, 768]
    "U_v": U_v,        # [r, 768]
    "b_k": b_k,        # [768]
    "b_v": b_v,        # [768]
    "rank": r,
    "err_kv": err_kv,
    "err_k": err_k,
    "err_v": err_v,
}
```

并保存一个整体误差文件：

```text
reconstruction_errors.json
```

---

## 3. GPT-2 中如何提取 \(W_K,W_V\)

HuggingFace GPT-2 的每层 attention 使用合并 QKV projection：

```python
block.attn.c_attn
```

其中：

```python
block.attn.c_attn.weight.shape == [hidden_size, 3 * hidden_size]
block.attn.c_attn.bias.shape   == [3 * hidden_size]
```

GPT-2 small 中：

```text
hidden_size = 768
c_attn.weight.shape = [768, 2304]
c_attn.bias.shape   = [2304]
```

切分方式：

```python
W_qkv = block.attn.c_attn.weight.data
b_qkv = block.attn.c_attn.bias.data

W_q, W_k, W_v = W_qkv.split(hidden_size, dim=1)
b_q, b_k, b_v = b_qkv.split(hidden_size, dim=0)
```

得到：

```text
W_q: [768, 768]
W_k: [768, 768]
W_v: [768, 768]

b_q: [768]
b_k: [768]
b_v: [768]
```

Step1 中只使用：

```text
W_k, W_v, b_k, b_v
```

---

## 4. 拼接 \(W_K,W_V\)

因为 MLA-style latent \(c^{KV}\) 同时用于恢复 K 和 V，所以需要联合压缩 K/V。

拼接：

\[
W_{KV}=[W_K,W_V]
\]

代码：

```python
W_kv = torch.cat([W_k, W_v], dim=1)
```

形状：

```text
W_kv: [768, 1536]
```

---

## 5. 对 \(W_{KV}\) 做 naive truncated SVD

### 5.1 完整 SVD

执行：

```python
U, S, Vh = torch.linalg.svd(W_kv, full_matrices=False)
```

数学形式：

\[
W_{KV}=U\Sigma V^T
\]

形状：

```text
U:  [768, 768]
S:  [768]
Vh: [768, 1536]
```

PyTorch 的 `torch.linalg.svd` 返回的 `S` 默认按降序排列：

\[
\sigma_1 \ge \sigma_2 \ge \cdots \ge \sigma_{768}
\]

可以用下面代码验证：

```python
assert torch.all(S[:-1] >= S[1:])
```

### 5.2 截取 rank \(r\)

例如：

```python
r = 128
```

截取前 \(r\) 个最大奇异值及对应向量：

```python
U_r = U[:, :r]
S_r = S[:r]
Vh_r = Vh[:r, :]
```

形状：

```text
U_r:  [768, r]
S_r:  [r]
Vh_r: [r, 1536]
```

该截断结果是所有 rank-\(r\) 矩阵中，对 \(W_{KV}\) 的 Frobenius norm 重构误差最小的近似：

\[
U_r\Sigma_rV_r^T
=
\arg\min_{rank(\hat W)\le r}\|W_{KV}-\hat W\|_F
\]

注意：这里的最优只针对 weight reconstruction error，不保证 perplexity 或 activation error 最优。

---

## 6. 构造 \(D^{KV}\) 和 \(U^{KV}\)

使用奇异值平方根将尺度平均分配给 down projection 和 up projection：

\[
D^{KV}=U_r\Sigma_r^{1/2}
\]

\[
U^{KV}=\Sigma_r^{1/2}V_r^T
\]

代码：

```python
sqrt_S = torch.sqrt(S_r)

D_kv = U_r * sqrt_S.unsqueeze(0)       # [768, r]
U_kv = sqrt_S.unsqueeze(1) * Vh_r      # [r, 1536]
```

这里：

- `sqrt_S.unsqueeze(0)` 形状为 `[1, r]`，用于给 `U_r` 的每一列乘对应的 \(\sqrt{\sigma_i}\)；
- `sqrt_S.unsqueeze(1)` 形状为 `[r, 1]`，用于给 `Vh_r` 的每一行乘对应的 \(\sqrt{\sigma_i}\)。

这样有：

\[
D^{KV}U^{KV}=U_r\Sigma_rV_r^T
\]

---

## 7. 拆分 \(U^{KV}\) 为 \(U^K,U^V\)

由于：

\[
U^{KV}
\]

对应的是拼接后的 K/V 输出，需要拆成 K 和 V 两部分：

```python
U_k = U_kv[:, :hidden_size]
U_v = U_kv[:, hidden_size:]
```

形状：

```text
U_k: [r, 768]
U_v: [r, 768]
```

数学上：

\[
W_K \approx D^{KV}U^K
\]

\[
W_V \approx D^{KV}U^V
\]

---

## 8. Bias 处理

原始 GPT-2：

\[
K=hW_K+b_K
\]

\[
V=hW_V+b_V
\]

转换后采用最简单处理：

\[
c^{KV}=hD^{KV}
\]

\[
K=c^{KV}U^K+b_K
\]

\[
V=c^{KV}U^V+b_V
\]

也就是：

- \(D^{KV}\) 不带 bias；
- \(U^K,U^V\) 后面继续使用原始 \(b_K,b_V\)。

代码：

```python
b_kv = torch.cat([b_k, b_v], dim=0)  # optional
```

保存时可以分别保存：

```python
b_k
b_v
```

---

## 9. Reconstruction error 计算

### 9.1 整体 KV 重构误差

\[
\epsilon_{KV}
=
\frac{\|W_{KV}-D^{KV}U^{KV}\|_F}{\|W_{KV}\|_F}
\]

代码：

```python
W_hat = D_kv @ U_kv
err_kv = torch.norm(W_kv - W_hat, p="fro") / torch.norm(W_kv, p="fro")
```

### 9.2 K/V 分别重构误差

\[
\epsilon_K
=
\frac{\|W_K-D^{KV}U^K\|_F}{\|W_K\|_F}
\]

\[
\epsilon_V
=
\frac{\|W_V-D^{KV}U^V\|_F}{\|W_V\|_F}
\]

代码：

```python
W_k_hat = D_kv @ U_k
W_v_hat = D_kv @ U_v

err_k = torch.norm(W_k - W_k_hat, p="fro") / torch.norm(W_k, p="fro")
err_v = torch.norm(W_v - W_v_hat, p="fro") / torch.norm(W_v, p="fro")
```

记录 K/V 分别误差很重要，因为 joint SVD 可能更偏向 K 或 V 中 norm 更大的部分。

---

## 10. 推荐尝试的 rank

GPT-2 中原始每层 K/V 拼接维度为 1536。latent rank 为 \(r\) 时，理论 cache ratio 为：

\[
\frac{r}{1536}
\]

建议尝试：

```text
r = 64, 128, 192, 256, 384, 512, 768
```

对应理论 cache ratio：

| rank | cache ratio |
|---:|---:|
| 64 | 4.17% |
| 128 | 8.33% |
| 192 | 12.50% |
| 256 | 16.67% |
| 384 | 25.00% |
| 512 | 33.33% |
| 768 | 50.00% |

rank 越大，重构误差越小，但 cache 压缩越弱。

---

## 11. 建议脚本实现

建议在项目中创建：

```text
/Users/sijuzheng/research/project/model_merging/project/scripts/step1_gpt2_naive_svd_kv.py
```

脚本功能：

1. 加载本地 GPT-2；
2. 遍历 12 层；
3. 从 `block.attn.c_attn` 提取 `W_k,W_v,b_k,b_v`；
4. 拼接 `W_kv`；
5. 对 `W_kv` 做 SVD；
6. 截取指定 rank；
7. 构造 `D_kv,U_k,U_v`；
8. 计算 `err_kv,err_k,err_v`；
9. 保存每层参数；
10. 保存 JSON 误差表。

---

## 12. 参考伪代码

```python
from pathlib import Path
import json
import torch
from transformers import AutoModelForCausalLM

model_path = "/Users/sijuzheng/research/project/model_merging/model/gpt2"
out_dir = Path("/Users/sijuzheng/research/project/model_merging/project/outputs/gpt2_svd_rank128")
out_dir.mkdir(parents=True, exist_ok=True)

rank = 128
model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True)
model.eval()

hidden_size = model.config.n_embd
errors = []

for layer_idx, block in enumerate(model.transformer.h):
    W_qkv = block.attn.c_attn.weight.detach().float()
    b_qkv = block.attn.c_attn.bias.detach().float()

    W_q, W_k, W_v = W_qkv.split(hidden_size, dim=1)
    b_q, b_k, b_v = b_qkv.split(hidden_size, dim=0)

    W_kv = torch.cat([W_k, W_v], dim=1)

    U, S, Vh = torch.linalg.svd(W_kv, full_matrices=False)
    assert torch.all(S[:-1] >= S[1:])

    U_r = U[:, :rank]
    S_r = S[:rank]
    Vh_r = Vh[:rank, :]

    sqrt_S = torch.sqrt(S_r)
    D_kv = U_r * sqrt_S.unsqueeze(0)
    U_kv = sqrt_S.unsqueeze(1) * Vh_r

    U_k = U_kv[:, :hidden_size]
    U_v = U_kv[:, hidden_size:]

    W_hat = D_kv @ U_kv
    W_k_hat = D_kv @ U_k
    W_v_hat = D_kv @ U_v

    err_kv = (torch.norm(W_kv - W_hat, p="fro") / torch.norm(W_kv, p="fro")).item()
    err_k = (torch.norm(W_k - W_k_hat, p="fro") / torch.norm(W_k, p="fro")).item()
    err_v = (torch.norm(W_v - W_v_hat, p="fro") / torch.norm(W_v, p="fro")).item()

    torch.save({
        "layer": layer_idx,
        "rank": rank,
        "hidden_size": hidden_size,
        "D_kv": D_kv.half(),
        "U_k": U_k.half(),
        "U_v": U_v.half(),
        "b_k": b_k.half(),
        "b_v": b_v.half(),
        "err_kv": err_kv,
        "err_k": err_k,
        "err_v": err_v,
    }, out_dir / f"layer_{layer_idx:02d}.pt")

    errors.append({
        "layer": layer_idx,
        "rank": rank,
        "err_kv": err_kv,
        "err_k": err_k,
        "err_v": err_v,
    })

with open(out_dir / "reconstruction_errors.json", "w") as f:
    json.dump(errors, f, indent=2)

print(json.dumps(errors, indent=2))
```

---

## 13. Step1 完成标准

当满足以下条件时，Step1 完成：

- [ ] 能成功加载本地 GPT-2；
- [ ] 能遍历 12 层 attention；
- [ ] 每层能正确切分出 `W_k,W_v`；
- [ ] 每层能完成 SVD；
- [ ] 每层能保存 `D_kv,U_k,U_v,b_k,b_v`；
- [ ] 每层能记录 `err_kv,err_k,err_v`；
- [ ] 至少完成一个 rank，例如 rank=128；
- [ ] 最好完成多个 rank，用于后续 rank/error 曲线。

---

## 14. Step1 的意义

完成 Step1 后，我们获得：

1. GPT-2 每层的 latent-KV 参数；
2. 不同 rank 下的重构误差；
3. 后续替换 GPT-2 attention 的基础参数；
4. 后续计算 cache compression ratio 的基础；
5. 后续做 reliability-aware merge 的每层转换质量指标。

本步骤是后续所有实验的起点。
