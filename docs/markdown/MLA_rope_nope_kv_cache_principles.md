# MLA（Multi-head Latent Attention）原理详解：RoPE、NoPE、KV Cache 与 Model Merging 启发

## 0. 文档目的

本文整理 DeepSeek MLA（Multi-head Latent Attention）的关键机制，重点回答以下问题：

1. MLA 的核心结构是什么？
2. MLA 中 RoPE 是如何处理的？
3. MLA 为什么使用“部分 RoPE + 部分 NoPE”？
4. RoPE 是对 Q/K 的，而 cache 是对 K/V 的，这样理解是否正确？
5. 为什么 Q 也要先 down 得到 query latent `c^Q`？
6. `q_rope` 和 `q_nope` 是 shared head 还是 per-head？
7. 这些机制对 MHA/MLA model merging 有什么影响？

主要参考：

- DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model, arXiv:2405.04434
- DeepSeek-V3 Technical Report, arXiv:2412.19437
- DeepSeek-V2-Lite HuggingFace `config.json` 与 `modeling_deepseek.py`

---

## 1. MLA 的动机

标准 MHA 在自回归推理时需要缓存每一层、每个历史 token 的 Key 和 Value：

\[
K_t = h_t W_K
\]

\[
V_t = h_t W_V
\]

推理第 \(t\) 步时，当前 token 产生 query：

\[
Q_t = h_t W_Q
\]

然后用当前 query 与所有历史 key 计算 attention score，再聚合历史 value：

\[
\text{score}_{t,j} = Q_t K_j^\top
\]

\[
O_t = \sum_{j \leq t} \text{softmax}(\text{score}_{t,j}) V_j
\]

因此，标准 MHA 的 cache 大小大致与下面项成正比：

\[
\text{KV cache size} \propto n_h(d_k + d_v)
\]

其中：

- \(n_h\)：attention heads 数量；
- \(d_k\)：每个 head 的 key dimension；
- \(d_v\)：每个 head 的 value dimension。

长上下文、大 batch、高并发推理时，KV cache 会成为显存瓶颈。

MLA 的目标是：

> 不直接缓存完整 per-head Key/Value，而是缓存一个更小的 shared latent vector，并在需要时恢复 Key/Value。

---

## 2. MLA 的整体结构

MLA 将 attention 拆成两个部分：

1. **NoPE / content branch**  
   负责内容匹配和 value 聚合，不带 RoPE。

2. **RoPE / positional branch**  
   负责位置信息，通过 decoupled RoPE query/key 影响 attention score。

每个 head 的 query 和 key 不是单一向量，而是拼接向量：

\[
q_{t,i} = [q_{t,i}^{C}; q_{t,i}^{R}]
\]

\[
k_{t,i} = [k_{t,i}^{C}; k_t^{R}]
\]

其中：

- \(q_{t,i}^{C}\)：第 \(i\) 个 head 的 NoPE/content query；
- \(q_{t,i}^{R}\)：第 \(i\) 个 head 的 RoPE query；
- \(k_{t,i}^{C}\)：第 \(i\) 个 head 的 NoPE/content key；
- \(k_t^{R}\)：shared across heads 的 RoPE key。

最终 attention logit 可分解为：

\[
q_{t,i}^\top k_{j,i}
=
(q_{t,i}^{C})^\top k_{j,i}^{C}
+
(q_{t,i}^{R})^\top k_j^{R}
\]

也就是说：

\[
\text{score} = \text{content score} + \text{positional score}
\]

---

## 3. KV 分支：低秩联合压缩

MLA 的核心是对 Key 和 Value 做 joint low-rank compression。

### 3.1 KV down-projection

对于某层输入 hidden state \(h_t\)，MLA 首先得到 compressed KV latent：

\[
c_t^{KV} = W^{DKV} h_t
\]

其中：

- \(c_t^{KV} \in \mathbb{R}^{d_c}\)；
- \(d_c\) 是 KV compression dimension；
- \(W^{DKV}\) 是 KV down-projection。

### 3.2 从 latent 恢复 NoPE key

\[
[k_{t,1}^{C}; k_{t,2}^{C}; \dots; k_{t,n_h}^{C}]
=
W^{UK} c_t^{KV}
\]

这里的 \(k_{t,i}^{C}\) 是第 \(i\) 个 head 的 content key，不带 RoPE。

### 3.3 从 latent 恢复 value

\[
[v_{t,1}^{C}; v_{t,2}^{C}; \dots; v_{t,n_h}^{C}]
=
W^{UV} c_t^{KV}
\]

Value 也从同一个 \(c_t^{KV}\) 中恢复。

这就是 “low-rank key-value joint compression”。

---

## 4. RoPE branch：decoupled rotary positional key

如果直接对完整 Key 使用 RoPE，会破坏 MLA 的 cache 压缩优势。

原因是：RoPE 后的 key 依赖 token position。若：

\[
k_j^R = \text{RoPE}(W^{UK} c_j^{KV}, j)
\]

则不同历史位置 \(j\) 有不同旋转矩阵，无法简单将 \(W^{UK}\) 吸收到 query 侧，也就难以只缓存 \(c_j^{KV}\)。

DeepSeek MLA 的做法是 **decoupled RoPE**：

- NoPE/content key 从 \(c^{KV}\) 得到；
- RoPE key 单独从 hidden state 得到，并且 shared across heads。

公式为：

\[
k_t^R = \text{RoPE}(W^{KR} h_t)
\]

最终每个 head 的 key 为：

\[
k_{t,i} = [k_{t,i}^{C}; k_t^R]
\]

注意：\(k_t^R\) 没有 head index \(i\)，说明它是所有 heads 共享的 positional key。

---

## 5. Query 分支：为什么 Q 也要 down 到 \(c^Q\)？

DeepSeek MLA 中，query 也可以使用 low-rank compression：

\[
c_t^Q = W^{DQ} h_t
\]

然后：

\[
[q_{t,1}^{C}; q_{t,2}^{C}; \dots; q_{t,n_h}^{C}]
=
W^{UQ} c_t^Q
\]

\[
[q_{t,1}^{R}; q_{t,2}^{R}; \dots; q_{t,n_h}^{R}]
=
\text{RoPE}(W^{QR} c_t^Q)
\]

最后：

\[
q_{t,i} = [q_{t,i}^{C}; q_{t,i}^{R}]
\]

### 5.1 Q 不需要 cache，但 Q low-rank 仍然有意义

Query 是当前 token 临时计算的，不进入历史 KV cache。因此 \(c^Q\) 不是 cache。

但是，Q low-rank compression 仍然有价值：

1. **减少 query projection 参数量**  
   对于大模型，完整 \(W_Q\) 非常大。使用 \(W^{DQ}\) 和 \(W^{UQ}/W^{QR}\) 可以将 full projection 变成低秩结构。

2. **减少训练时 activation memory**  
   论文中提到，对 query 也低秩压缩可以减少训练阶段的 activation memory。

3. **形成统一的 query bottleneck**  
   \(q_{nope}\) 和 \(q_{rope}\) 都从同一个 \(c^Q\) 生成，使 query side 结构更紧凑。

4. **每步生成仍然需要计算 Q**  
   虽然 Q 不缓存，但每个 decoding step 都要计算当前 query 并与历史 keys 交互。因此优化 Q projection 本身仍然有意义。

---

## 6. RoPE 是对 Q/K 的，cache 是对 K/V 的，可以这么理解吗？

可以，但在 MLA 中需要更精确地表述。

### 6.1 标准理解

在 attention 中：

- Q/K 用于计算 attention score；
- V 用于被 attention weights 聚合；
- RoPE 影响位置关系，因此作用在 Q/K 上；
- V 一般不使用 RoPE；
- 自回归推理需要缓存历史 K/V，因此叫 KV cache。

### 6.2 MLA 中的精确说法

MLA 中，RoPE 只作用在 Q/K 的 positional subspace：

\[
q^R = \text{RoPE}(\cdot)
\]

\[
k^R = \text{RoPE}(\cdot)
\]

NoPE/content 部分不使用 RoPE：

\[
q^C, k^C, v^C
\]

MLA 的 cache 不是完整 \(K,V\)，而是：

\[
\text{MLA Cache} = \{c_t^{KV}, k_t^R\}
\]

其中：

- \(c_t^{KV}\) 用来恢复 NoPE/content key 和 value；
- \(k_t^R\) 是需要单独缓存的 RoPE key；
- query 不缓存；
- value 不单独缓存；
- full key 不单独缓存。

因此更准确的一句话是：

> RoPE 作用在 Q/K 的 positional subspace；cache 服务于历史 K/V，但 MLA 通过缓存 \(c^{KV}\) 来重建 NoPE K/V，并额外缓存一个 shared RoPE key \(k^R\)。

---

## 7. `q_rope` 和 `q_nope` 是 shared head 还是 per-head？

结论：

> `q_nope` 和 `q_rope` 都是 per-head 独占的。

也就是：

\[
q_{t,i}^{C}
\]

\[
q_{t,i}^{R}
\]

每个 head 都有自己的 NoPE query 和 RoPE query。

真正 shared across heads 的是：

\[
k_t^R
\]

即 RoPE key。

可以总结为：

| 分量 | 是否 per-head | 是否使用 RoPE | 是否 cache |
|---|---:|---:|---:|
| \(q^C\) / `q_nope` | 是 | 否 | 否 |
| \(q^R\) / `q_rope` | 是 | 是 | 否 |
| \(k^C\) / `k_nope` | 是 | 否 | 否，通常由 \(c^{KV}\) 恢复 |
| \(k^R\) / `k_rope` | 否，shared across heads | 是 | 是 |
| \(v^C\) / `value` | 是 | 否 | 否，通常由 \(c^{KV}\) 恢复 |
| \(c^{KV}\) | shared latent | 否 | 是 |
| \(c^Q\) | shared latent | 否 | 否 |

---

## 8. DeepSeek-V2/V3 的典型维度

### 8.1 DeepSeek-V2-Lite

公开 config 中典型字段：

```json
{
  "hidden_size": 2048,
  "num_attention_heads": 16,
  "kv_lora_rank": 512,
  "qk_rope_head_dim": 64,
  "qk_nope_head_dim": 128,
  "v_head_dim": 128
}
```

也就是说：

- 每个 head 的 NoPE Q/K 维度：128；
- 每个 head 的 RoPE Q 维度：64；
- shared RoPE K 维度：64；
- 每个 head 的 V 维度：128；
- KV latent rank：512。

### 8.2 DeepSeek-V3

公开 config 中典型字段：

```json
{
  "hidden_size": 7168,
  "num_attention_heads": 128,
  "q_lora_rank": 1536,
  "kv_lora_rank": 512,
  "qk_rope_head_dim": 64,
  "qk_nope_head_dim": 128,
  "v_head_dim": 128
}
```

也就是说：

- NoPE Q/K head dim = 128；
- RoPE Q/K head dim = 64；
- V head dim = 128；
- KV latent rank = 512；
- Q latent rank = 1536。

---

## 9. DeepSeek HuggingFace 实现中的对应关系

DeepSeek-V2-Lite 的实现中，大致逻辑如下。

### 9.1 生成 query 并切分 NoPE/RoPE

```python
q = q.view(bsz, q_len, num_heads, q_head_dim).transpose(1, 2)
q_nope, q_pe = torch.split(
    q, [qk_nope_head_dim, qk_rope_head_dim], dim=-1
)
```

形状：

```text
q_nope: [batch, heads, seq, qk_nope_head_dim]
q_pe:   [batch, heads, seq, qk_rope_head_dim]
```

说明 `q_nope` 和 `q_pe` 都是 per-head。

### 9.2 生成 compressed KV 和 RoPE key

```python
compressed_kv = kv_a_proj_with_mqa(hidden_states)
compressed_kv, k_pe = torch.split(
    compressed_kv, [kv_lora_rank, qk_rope_head_dim], dim=-1
)
```

其中：

- `compressed_kv` 对应 \(c^{KV}\)；
- `k_pe` 对应 RoPE key branch 的 pre-RoPE 表示。

然后：

```python
k_pe = k_pe.view(bsz, q_len, 1, qk_rope_head_dim).transpose(1, 2)
```

形状变成：

```text
[batch, 1, seq, qk_rope_head_dim]
```

这说明 `k_pe` 是 shared across heads。

### 9.3 从 compressed KV 恢复 NoPE key 和 value

```python
kv = kv_b_proj(kv_a_layernorm(compressed_kv))
kv = kv.view(bsz, q_len, num_heads, qk_nope_head_dim + v_head_dim).transpose(1, 2)
k_nope, value_states = torch.split(kv, [qk_nope_head_dim, v_head_dim], dim=-1)
```

形状：

```text
k_nope:       [batch, heads, seq, qk_nope_head_dim]
value_states: [batch, heads, seq, v_head_dim]
```

### 9.4 只对 q_pe 和 k_pe 使用 RoPE

```python
q_pe, k_pe = apply_rotary_pos_emb(q_pe, k_pe, cos, sin, position_ids)
```

RoPE 不作用于：

- `q_nope`；
- `k_nope`；
- `value_states`。

### 9.5 拼接得到最终 Q/K

```python
query_states[..., :qk_nope_head_dim] = q_nope
query_states[..., qk_nope_head_dim:] = q_pe

key_states[..., :qk_nope_head_dim] = k_nope
key_states[..., qk_nope_head_dim:] = k_pe
```

对应公式：

\[
q = [q_{nope}; q_{rope}]
\]

\[
k = [k_{nope}; k_{rope}]
\]

---

## 10. 为什么 shared RoPE key 仍然能保持多头差异？

虽然 \(k^R\) 是 shared across heads，但 \(q_i^R\) 是 per-head。

每个 head 的 positional score 是：

\[
(q_{t,i}^{R})^\top k_j^R
\]

由于不同 heads 的 \(q_{t,i}^{R}\) 不同，即使 key side 共享，heads 仍然可以产生不同的位置注意力模式。

这是一种折中：

- key side shared，降低 KV cache；
- query side per-head，保留多头表达能力。

---

## 11. MLA cache 的本质

标准 MHA cache：

\[
\text{Cache}_{MHA} = \{K_{1:t}, V_{1:t}\}
\]

MLA cache：

\[
\text{Cache}_{MLA} = \{c_{1:t}^{KV}, k_{1:t}^{R}\}
\]

其中：

- \(c_{1:t}^{KV}\) 负责恢复 content keys 和 values；
- \(k_{1:t}^{R}\) 负责 positional logits；
- query side 不缓存；
- content key/value 不完整缓存。

因此 MLA 的 cache 更像：

```text
cache = compressed content memory + small positional key memory
```

---

## 12. MLA 计算流程图

```text
hidden state h_t
      |
      |---------------- Query branch ----------------|
      |                                               |
      v                                               v
  q_down: h_t -> c_t^Q                          kv_down: h_t -> c_t^KV
      |                                               |
      |                                               |------ up_K -> k_nope per-head
      |                                               |
      |                                               |------ up_V -> value per-head
      |
      |------ up_Q -> q_nope per-head
      |
      |------ QR   -> q_rope_pre per-head

  h_t ---------------------------------------------> KR -> k_rope_pre shared-head

RoPE only applies to:
  q_rope_pre -> q_rope
  k_rope_pre -> k_rope

Final:
  q_i = [q_nope_i ; q_rope_i]
  k_i = [k_nope_i ; k_rope_shared]
  v_i = value_i

Attention score for head i:
  score_i = q_nope_i · k_nope_i + q_rope_i · k_rope_shared

Cache:
  c_t^KV and k_rope
```

---

## 13. 对 MHA/MLA model merging 的影响

MLA 的真实结构说明：不能简单地把 MHA 的完整 \(W_K,W_V\) 做 joint SVD 然后直接与 MLA merge。

因为 MLA 的 K 被拆成：

\[
K = [K_{nope}, K_{rope}]
\]

而 V 只属于 content/value branch：

\[
V = V^C
\]

Q 也拆成：

\[
Q = [Q_{nope}, Q_{rope}]
\]

因此，MHA-to-MLA merging 应该是 **RoPE-aware** 和 **branch-aware** 的。

---

## 14. 推荐的 RoPE-aware MHA-to-MLA merging 设计

建议将参数分成四个分支：

1. **KV NoPE/content branch**
2. **Q NoPE/content branch**
3. **Q RoPE branch**
4. **K RoPE branch**

### 14.1 KV NoPE/content branch

对于 source MHA，如果可以得到 no-RoPE/content key 部分，则做：

\[
[W_K^{nope}, W_V] \approx D^{KV}[U^K, U^V]
\]

然后与 MLA 的：

\[
W^{DKV}, W^{UK}, W^{UV}
\]

进行 latent alignment 和 merge。

如果 source MHA 是 full-RoPE，需要先做 content/position decomposition，或者在 MVP 中只通过 calibration 近似提取 content-like subspace。

### 14.2 Q NoPE/content branch

由于 MLA 的 Q 也有低秩结构，需要处理：

\[
W_Q^{nope} \approx D^Q U^Q
\]

然后与 MLA 的：

\[
W^{DQ}, W^{UQ}
\]

进行 alignment 和 merge。

### 14.3 Q RoPE branch

MHA 的 RoPE query 部分需要映射到 MLA 的：

\[
W^{QR}
\]

注意 RoPE branch 不应该使用任意 full Procrustes，因为这会混合不同 rotary frequency pairs。

### 14.4 K RoPE branch

MHA 通常有 per-head RoPE key，而 MLA 的 \(k^R\) 是 shared across heads。因此需要做 per-head-to-shared compression：

\[
\{W_{K,i}^{rope}\}_{i=1}^{n_h} \rightarrow W^{KR}
\]

简单 baseline：

\[
W^{KR} = \frac{1}{n_h}\sum_i W_{K,i}^{rope}
\]

更好的方法：使用 calibration data 做 logit-level fitting，使 shared \(k^R\) 尽量保留原 MHA 的 positional logits。

---

## 15. RoPE branch 的 alignment 约束

RoPE 维度按 rotary pairs 组织，每对维度对应一个频率：

\[
(x_{2m}, x_{2m+1})
\]

如果对 RoPE branch 使用任意正交矩阵，会混合不同频率，破坏位置编码结构。

因此 RoPE branch 的 alignment 应该受约束：

1. **相同 RoPE 配置时：直接 same-index merge**；
2. **需要对齐时：使用 pair-wise Procrustes**；
3. **RoPE 频率不同：先 frequency matching，再 pair-wise alignment**；
4. **更稳妥：直接在 attention logit 层面做 calibration fitting**。

---

## 16. 最稳妥的实验路线

### Stage A：只 merge NoPE/content branch

保持 MLA 的 RoPE branch 不动，只将 MHA 的 content/value 能力注入 MLA 的 NoPE latent branch。

优点：

- 最稳定；
- 不容易破坏长上下文能力；
- 可以验证 latent content merging 是否有效。

### Stage B：小比例 merge RoPE branch

设：

\[
\lambda_R < \lambda_C
\]

例如：

- content branch merge ratio \(\lambda_C = 0.2, 0.3, 0.5\)；
- RoPE branch merge ratio \(\lambda_R = 0.05, 0.1, 0.2\)。

### Stage C：RoPE logit-level calibration

目标是使 merged positional logits 近似：

\[
S_{rope}^{merge}
\approx
(1-\lambda_R)S_{rope}^{MLA}
+
\lambda_R S_{rope}^{MHA}
\]

这比直接 merge \(W^{QR}, W^{KR}\) 更稳。

---

## 17. 总结

MLA 可以理解为：

> 将 attention 拆成 NoPE/content branch 和 RoPE/position branch。content branch 使用低秩 \(c^{KV}\) 压缩 KV cache；position branch 对 Q/K 的小维度子空间使用 RoPE，并额外缓存 shared RoPE key。

最关键的结构事实：

```text
q_nope: per-head, no RoPE, not cached
q_rope: per-head, RoPE, not cached
k_nope: per-head, no RoPE, recovered from c^KV
k_rope: shared across heads, RoPE, cached
value:   per-head, no RoPE, recovered from c^KV
c^KV:    cached latent for content K and V
c^Q:     query latent, not cached
```

对 model merging 的核心启发：

> MHA/MLA merging 必须区分 content branch 和 positional RoPE branch；NoPE latent branch 是主要 merging 空间，RoPE branch 应该保守处理、成对对齐或在 logit 层面校准。
