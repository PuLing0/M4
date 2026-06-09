# RoPE-aware MHA-MLA Model Merging 方法设计

## 0. 目标

本文基于 MLA（Multi-head Latent Attention）的真实机制，包括：

- NoPE/content branch；
- RoPE/positional branch；
- compressed KV latent cache；
- shared RoPE key cache；
- query low-rank compression；
- partial RoPE + partial NoPE；

重新思考如何实现 **MHA 与 MLA 的 model merging**。

核心目标是：

> 在尽量 train-free / calibration-only 的条件下，将一个 MHA/GQA/MQA 架构的模型融合到一个 MLA 架构模型中，使最终模型保留 MLA 的 KV cache efficiency，同时吸收 MHA 模型的能力。

---

## 1. 为什么普通 model merging 不能直接用于 MHA-MLA？

普通 model merging 通常默认：

1. 两个模型架构相同；
2. 参数形状一致；
3. 每个参数位置语义一致；
4. positional encoding 结构一致；
5. attention heads 可以简单一一对应。

但 MHA 与 MLA 不满足这些假设。

标准 MHA 通常是：

\[
Q = h W_Q
\]

\[
K = h W_K
\]

\[
V = h W_V
\]

如果使用 RoPE，则一般是：

\[
Q^R = \text{RoPE}(Q)
\]

\[
K^R = \text{RoPE}(K)
\]

attention score：

\[
S = Q^R (K^R)^\top
\]

而 MLA 是：

\[
q_i = [q_i^C; q_i^R]
\]

\[
k_i = [k_i^C; k^R]
\]

其中：

- \(q_i^C\)：per-head NoPE query；
- \(q_i^R\)：per-head RoPE query；
- \(k_i^C\)：per-head NoPE key；
- \(k^R\)：shared across heads 的 RoPE key；
- \(v_i\)：per-head value；
- \(k_i^C, v_i\) 由 compressed KV latent \(c^{KV}\) 恢复；
- \(k^R\) 单独缓存。

attention score 分解为：

\[
S_i = (q_i^C)^\top k_i^C + (q_i^R)^\top k^R
\]

因此，MHA-MLA merging 的本质不是单纯参数平均，而是：

> 将 MHA 的 full attention 表示拆解并映射到 MLA 的 content branch 和 positional branch，然后分别对齐和合并。

---

## 2. 核心设计原则

### 2.1 分支解耦原则

Merging 时必须区分：

1. **NoPE/content branch**  
   主要负责语义内容匹配和 value 聚合。

2. **RoPE/position branch**  
   主要负责相对位置信息和长上下文行为。

不能把完整 \(W_Q, W_K, W_V\) 简单一起 SVD 或平均。

---

### 2.2 Cache-preserving 原则

最终模型应尽量保持 MLA cache 形式：

\[
\text{Cache}_{MLA} = \{c^{KV}, k^R\}
\]

而不是退化回完整 MHA cache：

\[
\text{Cache}_{MHA} = \{K, V\}
\]

否则即使 merging 成功，也失去了 MLA 的主要优势。

---

### 2.3 RoPE 保守处理原则

RoPE branch 对长上下文能力非常敏感。普通 full Procrustes 或任意 orthogonal rotation 会混合不同 rotary frequency pairs，可能破坏位置结构。

因此 RoPE branch 应该：

- 优先冻结；
- 或小比例 merge；
- 或使用 pair-wise / frequency-aware alignment；
- 或在 attention logit 层面做 calibration；
- 不建议直接任意参数平均。

---

### 2.4 Query side 也必须处理

MLA 中 Q 也有 low-rank compression：

\[
c^Q = W^{DQ} h
\]

\[
q^C = W^{UQ} c^Q
\]

\[
q^R = \text{RoPE}(W^{QR} c^Q)
\]

因此 MHA-to-MLA merging 不能只处理 KV。否则 merged K/V branch 和 query branch 不匹配。

---

## 3. 推荐方法：RoPE-aware LAMA

可以将方法命名为：

> **RoPE-aware LAMA: Latent Attention Merging via Decoupled Content-Position Alignment**

整体流程：

1. 将 source MHA attention 分解为 content-like branch 和 positional branch；
2. 将 content-like branch 映射到 MLA NoPE latent branch；
3. 将 positional branch 映射到 MLA RoPE branch；
4. 对 NoPE latent space 做 activation-based alignment；
5. 对 RoPE branch 做保守 merge 或 logit-level calibration；
6. 使用 branch-wise 和 layer-wise reliability 控制 merge ratio；
7. 输出 MLA 架构 merged model。

---

## 4. 参数分组

目标 MLA attention 参数可分成：

### 4.1 KV NoPE/content branch

\[
\theta_{KV,C} = \{W^{DKV}, W^{UK}, W^{UV}\}
\]

对应：

\[
c^{KV} = W^{DKV}h
\]

\[
k^C = W^{UK}c^{KV}
\]

\[
v = W^{UV}c^{KV}
\]

---

### 4.2 Q NoPE/content branch

\[
\theta_{Q,C} = \{W^{DQ}, W^{UQ}\}
\]

对应：

\[
c^Q = W^{DQ}h
\]

\[
q^C = W^{UQ}c^Q
\]

---

### 4.3 Q RoPE branch

\[
\theta_{Q,R} = \{W^{QR}\}
\]

对应：

\[
q^R = \text{RoPE}(W^{QR}c^Q)
\]

---

### 4.4 K RoPE branch

\[
\theta_{K,R} = \{W^{KR}\}
\]

对应：

\[
k^R = \text{RoPE}(W^{KR}h)
\]

并且 \(k^R\) 是 shared across heads。

---

## 5. 根据 source MHA 类型选择转换策略

MHA source model 可能有不同情况。

---

## 5.1 情况 A：source MHA 也是 partial RoPE

这是最理想的情况。

source MHA 可以拆成：

\[
W_Q = [W_Q^{nope}; W_Q^{rope}]
\]

\[
W_K = [W_K^{nope}; W_K^{rope}]
\]

\[
W_V = W_V
\]

其中：

- \(W_Q^{nope}, W_K^{nope}\) 对应 content branch；
- \(W_Q^{rope}, W_K^{rope}\) 对应 RoPE branch。

这种情况下 mapping 最直接。

### KV content conversion

\[
[W_K^{nope}, W_V]
\approx
D^{KV,A}[U^{K,A}, U^{V,A}]
\]

### Q content conversion

\[
W_Q^{nope}
\approx
D^{Q,A}U^{Q,A}
\]

### Q RoPE conversion

\[
W_Q^{rope} \rightarrow W^{QR,A}
\]

### K RoPE conversion

若 source MHA 的 RoPE K 是 per-head：

\[
\{W_{K,i}^{rope}\}_{i=1}^{n_h}
\]

需要压缩成 MLA shared key projection：

\[
W^{KR,A}
\]

简单 baseline：

\[
W^{KR,A} = \frac{1}{n_h}\sum_i W_{K,i}^{rope}
\]

更好的方法是 calibration-only logit fitting。

---

## 5.2 情况 B：source MHA 是 full RoPE

这是更常见也更难的情况，例如许多 LLaMA-style 模型对完整 Q/K head dim 使用 RoPE。

此时 source MHA 没有天然 NoPE branch。

原始 score 是：

\[
S_i^{MHA} = \text{RoPE}(q_i)^\top \text{RoPE}(k_i)
\]

而 MLA 希望：

\[
S_i^{MLA} = (q_i^C)^\top k_i^C + (q_i^R)^\top k^R
\]

因此需要将 full-RoPE score 分解为：

\[
S_i^{MHA} \approx S_{i,C} + S_{i,R}
\]

其中：

- \(S_{i,C}\)：content-like score；
- \(S_{i,R}\)：position-like score。

### 方法 B1：维度切分 baseline

选择一部分 rotary pairs 作为 RoPE branch，剩余维度作为 content-like branch。

例如 source head dim 为 128，目标 MLA 设置：

- rope dim = 64；
- nope dim = 128。

可以将 source 的部分维度投影/扩展成 NoPE content branch，另一部分作为 RoPE branch。

优点：简单。

缺点：full RoPE 中所有维度都携带位置结构，硬切分较粗糙。

---

### 方法 B2：pre-RoPE activation decomposition

如果可以 hook 到 source MHA 的 pre-RoPE Q/K activations：

\[
q_i, k_i
\]

则可以在 pre-RoPE space 中用 calibration data 做分解：

\[
q_i \approx q_i^C + q_i^R
\]

\[
k_i \approx k_i^C + k_i^R
\]

目标是让：

\[
(q_i^C)^\top k_i^C + \text{RoPE}(q_i^R)^\top \text{RoPE}(k_i^R)
\]

近似 source full-RoPE logits。

这可以用 PCA/CCA/SVD/least squares 做 calibration-only decomposition。

---

### 方法 B3：logit-level decomposition

不强制解释每个维度，而是直接拟合 attention logits。

对 calibration data，收集 source MHA logits：

\[
S_i^{src}
\]

目标是找到 MLA-style parameters，使：

\[
S_i^{src}
\approx
(q_i^C)^\top k_i^C + (q_i^R)^\top k^R
\]

该方法最贴近功能，但实现复杂。

可使用 alternating least squares 或 ridge regression，仍然不需要梯度训练。

---

## 6. NoPE/content branch 的 merging 方法

NoPE/content branch 是主要 merging 空间。

---

## 6.1 KV joint low-rank factorization

对于 source MHA 的 content-like key 和 value：

\[
W_{KV,C}^{src} = [W_K^{C,src}, W_V^{src}]
\]

做 truncated SVD：

\[
W_{KV,C}^{src} \approx U_r\Sigma_rV_r^\top
\]

构造：

\[
D^{KV,src} = U_r\Sigma_r^{1/2}
\]

\[
U^{KV,src} = \Sigma_r^{1/2}V_r^\top
\]

再拆成：

\[
U^{KV,src} = [U^{K,src}, U^{V,src}]
\]

这样 source MHA 被转换为 MLA-style KV branch：

\[
c^{KV}=D^{KV,src}h
\]

\[
k^C=U^{K,src}c^{KV}
\]

\[
v=U^{V,src}c^{KV}
\]

---

## 6.2 Q joint low-rank factorization

对于 source MHA 的 content-like query：

\[
W_Q^{C,src}
\]

做低秩分解：

\[
W_Q^{C,src} \approx D^{Q,src}U^{Q,src}
\]

如果要让 q_nope 和 q_rope 共享同一个 \(c^Q\)，更好的做法是 joint factorization：

\[
[W_Q^{C,src}, W_Q^{R,src}]
\approx
D^{Q,src}[U^{Q,src}, U^{QR,src}]
\]

但 RoPE branch 有 rotary pair 约束，实践中建议先将 Q content 和 Q rope 分开处理。

---

## 6.3 Latent basis alignment

低秩分解的 latent basis 不唯一。对于任意可逆矩阵 \(R\)：

\[
DU = (DR)(R^{-1}U)
\]

所以 source-derived latent space 与 target MLA latent space 必须对齐。

### Weight-only Procrustes

\[
R^* = \arg\min_{R^\top R=I}\|D^{src}R-D^{tgt}\|_F^2
\]

### Activation-based Procrustes

更推荐：用 calibration data 得到：

\[
C^{src}=X D^{src}
\]

\[
C^{tgt}=X D^{tgt}
\]

求：

\[
R^* = \arg\min_{R^\top R=I}\|C^{src}R-C^{tgt}\|_F^2
\]

对齐：

\[
\tilde{D}^{src}=D^{src}R^*
\]

\[
\tilde{U}^{src}=(R^*)^\top U^{src}
\]

NoPE branch 可以使用普通 Procrustes，因为它不受 RoPE frequency pair 约束。

---

## 6.4 NoPE branch merge

对齐后：

\[
D^{KV,merge}=(1-\lambda_C)D^{KV,tgt}+\lambda_C\tilde{D}^{KV,src}
\]

\[
U^{K,merge}=(1-\lambda_C)U^{K,tgt}+\lambda_C\tilde{U}^{K,src}
\]

\[
U^{V,merge}=(1-\lambda_C)U^{V,tgt}+\lambda_C\tilde{U}^{V,src}
\]

对于 Q content branch：

\[
D^{Q,merge}=(1-\lambda_Q)D^{Q,tgt}+\lambda_Q\tilde{D}^{Q,src}
\]

\[
U^{Q,merge}=(1-\lambda_Q)U^{Q,tgt}+\lambda_Q\tilde{U}^{Q,src}
\]

一般可以设置：

\[
\lambda_Q \leq \lambda_C
\]

因为 query side 与 attention logits 更敏感。

---

## 7. RoPE branch 的 merging 方法

RoPE branch 包含：

\[
W^{QR}, W^{KR}
\]

其中：

- \(W^{QR}\)：产生 per-head RoPE query；
- \(W^{KR}\)：产生 shared RoPE key。

---

## 7.1 为什么 RoPE branch 不能普通 Procrustes？

RoPE dim 按 rotary pairs 组织：

\[
(x_{2m}, x_{2m+1})
\]

每个 pair 对应一个 frequency。

任意 orthogonal rotation 会混合不同 frequency pairs，破坏相对位置编码结构。

因此 RoPE alignment 只能在受约束的空间中进行。

---

## 7.2 策略 R0：冻结 target MLA RoPE branch

最稳妥 MVP：

\[
W^{QR,merge}=W^{QR,tgt}
\]

\[
W^{KR,merge}=W^{KR,tgt}
\]

只 merge NoPE/content branch。

优点：

- 不破坏 MLA 原有长上下文位置机制；
- 实验风险最低；
- 可以先验证 content/value merging 是否有效。

---

## 7.3 策略 R1：小比例 same-index merge

如果 source 与 target 使用相同 RoPE dim、base、frequency schedule 和 scaling：

\[
W^{QR,merge}=(1-\lambda_R)W^{QR,tgt}+\lambda_R W^{QR,src}
\]

\[
W^{KR,merge}=(1-\lambda_R)W^{KR,tgt}+\lambda_R W^{KR,src}
\]

建议：

\[
\lambda_R \ll \lambda_C
\]

例如：

\[
\lambda_R \in \{0.02, 0.05, 0.1\}
\]

---

## 7.4 策略 R2：pair-wise Procrustes

只允许在每个 rotary pair 内做 2D alignment。

alignment matrix 是 block diagonal：

\[
R=\text{diag}(R_1,R_2,\dots,R_m)
\]

其中：

\[
R_j\in\mathbb{R}^{2\times2}
\]

这样不会混合不同 RoPE frequencies。

---

## 7.5 策略 R3：frequency-aware alignment

如果两个模型 RoPE frequency schedule 不同，先匹配 frequency：

\[
\omega_a^{src} \leftrightarrow \omega_b^{tgt}
\]

然后只在匹配 pair 内对齐。

这适合 source/target 使用不同 rope base 或 scaling 的情况。

---

## 7.6 策略 R4：RoPE logit-level calibration

最稳健但实现复杂的方法。

对 calibration prompts，收集：

\[
S_{R}^{src}=(q_R^{src})^\top k_R^{src}
\]

\[
S_{R}^{tgt}=(q_R^{tgt})^\top k_R^{tgt}
\]

希望：

\[
S_R^{merge}\approx(1-\lambda_R)S_R^{tgt}+\lambda_RS_R^{src}
\]

而不是直接让参数接近。

这可以通过 closed-form least squares / alternating least squares 完成。

---

## 8. Per-head MHA RoPE K 到 MLA shared RoPE K

这是最关键的结构不匹配之一。

MHA 通常有 per-head RoPE key：

\[
k_{i}^{R,src}
\]

MLA 只有 shared RoPE key：

\[
k^{R}
\]

需要将：

\[
\{W_{K,i}^{R,src}\}_{i=1}^{n_h}
\]

压缩成：

\[
W^{KR,src}
\]

---

## 8.1 Baseline：head average

\[
W^{KR,src}=\frac{1}{n_h}\sum_i W_{K,i}^{R,src}
\]

优点：简单、train-free。

缺点：可能损失 per-head positional pattern。

---

## 8.2 Weighted head average

根据每个 head 的重要性 \(a_i\) 加权：

\[
W^{KR,src}=\sum_i a_i W_{K,i}^{R,src}
\]

head importance 可由 calibration data 计算，例如：

- attention entropy；
- output norm；
- gradient-free activation norm；
- head contribution to logits。

---

## 8.3 Logit-preserving shared K fitting

目标是用 shared \(k^R\) 尽量保持所有 heads 的 positional logits：

\[
(q_i^{R,src})^\top k^{R,shared}
\approx
(q_i^{R,src})^\top k_i^{R,src}
\]

对所有 heads、tokens、positions 做 least squares。

这比简单平均更合理。

---

## 9. Branch-wise reliability

不同层、不同 branch 的转换可靠性不同。应使用 reliability 控制 merge ratio。

---

## 9.1 KV low-rank reconstruction error

\[
\epsilon_l^{KV-rank}=\frac{\|W_{KV,C,l}^{src}-D_l^{KV,src}U_l^{KV,src}\|_F}{\|W_{KV,C,l}^{src}\|_F}
\]

---

## 9.2 Q low-rank reconstruction error

\[
\epsilon_l^{Q-rank}=\frac{\|W_{Q,C,l}^{src}-D_l^{Q,src}U_l^{Q,src}\|_F}{\|W_{Q,C,l}^{src}\|_F}
\]

---

## 9.3 Latent activation alignment error

\[
\epsilon_l^{KV-act}=\frac{\|C_l^{KV,src}R_l-C_l^{KV,tgt}\|_F}{\|C_l^{KV,tgt}\|_F}
\]

\[
\epsilon_l^{Q-act}=\frac{\|C_l^{Q,src}R_l-C_l^{Q,tgt}\|_F}{\|C_l^{Q,tgt}\|_F}
\]

---

## 9.4 RoPE logit mismatch

\[
\epsilon_l^{R}=\frac{\|S_{R,l}^{src}-S_{R,l}^{tgt}\|_F}{\|S_{R,l}^{tgt}\|_F}
\]

---

## 9.5 Branch-wise merge coefficients

\[
\rho_l^{KV}=\exp(-\alpha\epsilon_l^{KV-rank}-\beta\epsilon_l^{KV-act})
\]

\[
\rho_l^{Q}=\exp(-\alpha_Q\epsilon_l^{Q-rank}-\beta_Q\epsilon_l^{Q-act})
\]

\[
\rho_l^{R}=\exp(-\gamma\epsilon_l^R)
\]

最终：

\[
\lambda_{KV,l}=\lambda_{KV}\rho_l^{KV}
\]

\[
\lambda_{Q,l}=\lambda_Q\rho_l^Q
\]

\[
\lambda_{R,l}=\lambda_R\rho_l^R
\]

建议：

\[
\lambda_R < \lambda_Q \leq \lambda_{KV}
\]

---

## 10. 推荐 MVP 实现路线

### MVP-0：只做 MHA-to-MLA conversion，不做 merge

目标：验证 MHA 是否能被转换成 MLA-style attention。

步骤：

1. 选小模型，例如 GPT-2 small / Pythia small；
2. 将 MHA 的 \(W_K,W_V\) 做 joint low-rank factorization；
3. 构造 MLA-style KV branch；
4. 测试 perplexity 与 KV cache reduction。

---

### MVP-1：只 merge KV NoPE/content branch，冻结 RoPE

这是最推荐的第一版。

步骤：

1. 以 MLA model 为 target；
2. 将 MHA 的 content-like \([W_K,W_V]\) 映射到 MLA KV latent branch；
3. activation Procrustes 对齐 \(c^{KV}\)；
4. merge \(W^{DKV}, W^{UK}, W^{UV}\)；
5. 完全保留 target MLA 的 \(W^{QR}, W^{KR}\)。

优点：稳定。

核心验证：

> 不动 RoPE 位置机制的情况下，content/value merging 是否能带来能力提升？

---

### MVP-2：加入 Q NoPE/content branch merging

在 MVP-1 基础上处理：

\[
W^{DQ}, W^{UQ}
\]

因为 query side 和 key side 必须匹配，否则 attention score 可能不稳定。

建议：

\[
\lambda_Q < \lambda_{KV}
\]

---

### MVP-3：小比例 RoPE branch merging

只在 RoPE 配置一致时尝试：

\[
\lambda_R \in \{0.02,0.05,0.1\}
\]

优先 same-index merge。

如果效果差，则回到冻结 RoPE。

---

### MVP-4：RoPE logit-level calibration

实现更复杂但论文贡献更强。

目标：

\[
S_R^{merge}\approx(1-\lambda_R)S_R^{tgt}+\lambda_RS_R^{src}
\]

这可以作为完整方法的高级版本。

---

## 11. 可能的实验设置

### 11.1 Controlled setting

最推荐，先不要直接合并 DeepSeek 和 LLaMA。

1. 从一个 MHA 小模型开始；
2. 构造 MLA counterpart；
3. 控制 tokenizer、hidden size、layer 数一致；
4. 验证 conversion 和 merging。

优点：变量可控，论文更容易讲清楚。

---

### 11.2 Real model setting

尝试：

- MHA/GQA source: LLaMA / Mistral / Qwen；
- MLA target: DeepSeek-V2-Lite。

难点：

- tokenizer 不同；
- hidden size 不同；
- FFN/MoE 结构不同；
- RoPE 配置不同；
- layer 数不同。

除非只做 attention block 级别研究，否则直接 full model merging 难度很大。

---

## 12. Baselines

需要比较：

1. target MLA 原模型；
2. source MHA 原模型；
3. naive parameter averaging；
4. expand MLA to MHA then merge；
5. MHA-to-MLA factorization without alignment；
6. factorization + weight Procrustes；
7. factorization + activation Procrustes；
8. KV-only merge, frozen RoPE；
9. KV+Q content merge, frozen RoPE；
10. KV+Q content merge + small RoPE merge；
11. logit-calibrated RoPE-aware merge。

---

## 13. Evaluation

### 13.1 能力指标

- perplexity；
- MMLU；
- HellaSwag；
- ARC；
- GSM8K；
- BBH；
- HumanEval（如果代码模型）。

### 13.2 长上下文指标

- Needle-in-a-Haystack；
- LongBench；
- perplexity vs context length；
- long-context retrieval accuracy。

### 13.3 推理效率

- KV cache memory/token/layer；
- decode tokens/s；
- prefill latency；
- decode latency；
- maximum batch size under fixed GPU memory。

### 13.4 Merging 质量

定义 source capability retention：

\[
\text{Retention}_{src}=\frac{S_{merge}-S_{tgt}}{S_{src}-S_{tgt}}
\]

定义 target degradation：

\[
\text{Degradation}_{tgt}=S_{tgt}-S_{merge}
\]

---

## 14. 核心假设与风险

### 14.1 假设

1. MHA 的 content/value 能力可以被低秩 latent branch 近似；
2. NoPE branch 是较安全的 merging 空间；
3. RoPE branch 主要承载位置机制，应保守处理；
4. activation-based alignment 比 weight-only alignment 更可靠；
5. branch-wise merge ratio 比统一 merge ratio 更稳定。

### 14.2 风险

1. full-RoPE MHA 很难分解出真正 NoPE content branch；
2. per-head RoPE key 压缩成 shared key 可能损失 positional diversity；
3. Q/K branch 不匹配可能导致 attention logits 分布崩坏；
4. 不同 tokenizer/hidden size/layer structure 会使 full model merging 不现实；
5. RoPE branch merge 很容易破坏长上下文能力。

---

## 15. 最终推荐方案

最推荐的第一篇论文方案：

> **RoPE-aware Content-first MHA-to-MLA Merging**

核心策略：

1. 以 MLA 模型为 target architecture；
2. 保持 MLA 的 cache structure：\(\{c^{KV}, k^R\}\)；
3. 主要将 MHA 的 content/value 能力注入 MLA 的 NoPE latent branch；
4. query content branch 做较小比例同步 merging；
5. RoPE branch 第一阶段冻结，第二阶段小比例或 logit-level calibration；
6. 使用 activation-based alignment 和 layer-wise reliability 控制 merge。

一行公式概括：

\[
\theta_{merge}
=
\text{Merge}_{content}(\theta_{MLA}^{NoPE}, \Pi_{NoPE}(\theta_{MHA}))
\oplus
\text{ConservativeMerge}_{rope}(\theta_{MLA}^{RoPE}, \Pi_{RoPE}(\theta_{MHA}))
\]

其中：

- \(\Pi_{NoPE}\)：将 MHA 映射到 MLA NoPE latent branch；
- \(\Pi_{RoPE}\)：将 MHA 映射到 MLA RoPE branch；
- \(\oplus\)：按 MLA attention 结构重新组合；
- content branch 是主 merge 空间；
- RoPE branch 是保守校准空间。

---

## 16. 论文贡献可以这样写

### Contribution 1

提出一种 RoPE-aware 的 MHA-to-MLA model merging 框架，显式区分 content branch 和 positional branch。

### Contribution 2

提出 MHA attention 到 MLA latent attention 的 branch-wise reparameterization 方法，将 MHA 的 content K/V 和 Q 投影到 MLA-compatible low-rank latent spaces。

### Contribution 3

提出针对 MLA 的 conservative RoPE merging 策略，包括 frozen RoPE baseline、pair-wise frequency-aware alignment 和 logit-level calibration。

### Contribution 4

提出 branch-wise reliability-aware merge ratio，根据 KV reconstruction、Q reconstruction、latent activation alignment 和 RoPE logit mismatch 自适应控制每层每分支的 merge 强度。

---

## 17. 实现优先级

强烈建议按以下顺序实现：

1. **KV-only factorization conversion**；
2. **KV-only merge with frozen RoPE**；
3. **KV + Q content merge with frozen RoPE**；
4. **small-ratio RoPE same-index merge**；
5. **pair-wise RoPE alignment**；
6. **logit-level RoPE calibration**。

不要一开始直接做 full model、full branch、full RoPE merge。最容易出结果的是：

> frozen RoPE + NoPE content latent merging。

这既符合 MLA 机制，也最有机会稳定工作。
