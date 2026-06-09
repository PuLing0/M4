# MHA-to-MLA Model Merging 论文立足点与创新点整理

## 1. 核心判断

可以将 MHA 与 MLA 的 model merging 理解为一个两步问题：

1. **MHA/GQA → MLA-compatible conversion**  
   将 source MHA/GQA 模型转换到 MLA 架构或 MLA-style 参数空间。

2. **MLA-space model merging**  
   将转换后的 source-MLA 与 native target-MLA 进行融合。

但这两个步骤不能完全割裂。第一步中的：

- RoPE/NoPE 分离方式；
- KV low-rank factorization 误差；
- latent basis 选择；
- head/branch 对齐方式；
- conversion 后的 attention logit drift；

都会直接影响第二步的 merging 效果。

因此，论文最好不要简单描述为“先 conversion，再 merge”，而应定位为：

> **conversion-aware MLA-space model merging**

或者：

> **MHA-to-MLA reparameterization followed by latent-aligned RoPE-aware merging**

---

## 2. 相关工作与创新边界

下面这些技术点已有相关工作，可以作为 Related Work 或 baseline：

| 技术点 | 已有工作是否涉及 | 在论文中的角色 |
|---|---:|---|
| SVD / low-rank KV factorization | 是 | Related Work / baseline |
| RoPE / NoPE 分离 | 是 | Related Work / conversion component |
| BKV / balanced KV factorization | 是 | Related Work / stronger conversion baseline |
| covariance-aware factorization | 是 | Related Work / stronger conversion baseline |
| Procrustes head alignment | 是 | Related Work / inspiration |
| MLA latent basis alignment for merging | 未看到完整对应 | 我们的创新点 |
| RoPE-aware branch-wise MLA model merging | 未看到完整对应 | 我们的创新点 |
| reliability-aware conversion-to-merge pipeline | 未看到完整对应 | 我们的创新点 |
| 完整 MHA→MLA→MLA merging framework | 未看到完整对应 | 核心贡献 |

因此，我们不应把已有组件本身包装为创新，而应明确说：

> 我们不声称 low-rank factorization 或 RoPE decoupling 是新的；我们把它们作为 conversion primitives，并提出一个新的问题：当 MHA/GQA 模型被转换到 MLA-compatible 参数空间后，如何与 native MLA 模型稳定融合？

英文表述：

> We do not claim that low-rank factorization or RoPE decoupling is new. Instead, we use them as conversion primitives and ask a new question: after converting an MHA/GQA model into an MLA-compatible parameterization, how can it be merged with a native MLA model without expensive training?

---

## 3. 论文问题定义

建议将论文问题定义为：

> **MHA-to-MLA Model Merging**：给定一个 MHA/GQA-based source model 和一个 native MLA target model，我们希望在保持 target MLA cache efficiency 的同时，将 source model 的能力融合进 target model，并尽量避免额外训练。

形式上：

\[
M_{source}^{MHA/GQA} + M_{target}^{MLA}
\rightarrow
M_{merged}^{MLA}
\]

约束是：

1. merged model 仍然使用 MLA 架构；
2. merged model 仍然缓存：

\[
\{c^{KV}, k^R\}
\]

而不是完整：

\[
\{K,V\}
\]

3. merging 尽量 train-free / calibration-only；
4. source 能力应尽量注入 target；
5. target MLA 的原有能力、推理效率和长上下文能力应尽量保持。

---

## 4. 与已有 MHA-to-MLA conversion 工作的区别

已有 MHA2MLA / TransMLA / CARE 主要研究：

\[
M_{MHA/GQA} \rightarrow M_{MLA}
\]

也就是单模型架构转换。

它们关注：

- 如何把 MHA/GQA 的 KV cache 压缩成 MLA-style latent；
- 如何处理 RoPE/NoPE；
- 如何降低 conversion 后的性能损失；
- 如何通过 fine-tuning / calibration 恢复模型性能；
- 如何获得推理加速。

我们的目标不同：

\[
M_{source}^{MHA/GQA} + M_{target}^{MLA}
\rightarrow M_{merged}^{MLA}
\]

也就是说，conversion 只是第一步，不是最终目标。我们的核心问题是：

> 转换后的 source-MLA 如何与 native target-MLA 稳定融合？

因此，已有 conversion 方法是我们的 Related Work 和 component，而不是完整解决方案。

---

## 5. 与普通 model merging 工作的区别

已有 Model Soups、Task Arithmetic、TIES、DARE、MergeKit 等主要假设：

- 模型架构相同；
- 参数形状一致；
- 参数语义大致一一对应；
- 没有特殊 latent cache 结构；
- 没有 MLA 的 RoPE/NoPE branch；
- 没有 low-rank latent basis non-identifiability 问题。

但 MHA-to-MLA merging 中存在新的障碍：

1. source 和 target attention architecture 不同；
2. source MHA 需要先被转换到 MLA-compatible space；
3. conversion 后的 latent basis 不一定与 target MLA 对齐；
4. MLA 的 NoPE/content branch 和 RoPE/positional branch 需要分开处理；
5. RoPE branch 直接影响长上下文，不能普通参数平均；
6. 每层 conversion reliability 不同，不能统一 merge ratio；
7. merged model 必须保留 MLA cache 结构。

因此，这不是普通同构 model merging，而是：

> **architecture-aware, RoPE-aware, cache-preserving heterogeneous model merging**。

---

## 6. 论文立足点

建议将论文立足点写成：

> Existing MHA-to-MLA methods focus on architecture conversion, while existing model merging methods assume architectural homogeneity. We bridge these two lines by proposing the first conversion-aware and MLA-aware framework for merging MHA/GQA models into native MLA models.

中文：

> 现有 MHA-to-MLA 方法主要关注架构转换，现有 model merging 方法主要假设模型同构。我们连接这两条研究线，提出一个 conversion-aware 且 MLA-aware 的框架，用于将 MHA/GQA 模型融合进原生 MLA 模型。

---

## 7. 推荐方法名称

可以考虑以下名称：

### 7.1 LAMA-Merge

**LAMA-Merge: Latent Attention Model Merging for MHA-to-MLA Fusion**

优点：

- 和 Latent Attention Merging 强相关；
- 简洁；
- 容易记。

### 7.2 ROLA-Merge

**ROLA-Merge: RoPE-aware Latent Alignment for MHA-to-MLA Model Merging**

优点：

- 突出 RoPE-aware 和 latent alignment；
- 技术指向更明确。

### 7.3 CAMEL

**CAMEL: Conversion-Aware Merging into Efficient Latent Attention**

优点：

- 强调 conversion-aware；
- 名称有辨识度。

目前最推荐：

> **LAMA-Merge**

---

## 8. 建议的四个贡献点

### Contribution 1: Problem Formulation and Framework

**英文：**

> We introduce the problem of MHA-to-MLA model merging and propose a conversion-aware, cache-preserving framework for merging MHA/GQA source models into native MLA target models.

**中文：**

> 我们首次系统定义 MHA-to-MLA model merging 问题，并提出一个 conversion-aware、cache-preserving 的框架，用于将 MHA/GQA source model 融合进 native MLA target model。

**解释：**

这个贡献强调：

- 我们不是单纯做 MHA-to-MLA conversion；
- 也不是普通 model merging；
- 而是研究二者之间的交叉问题。

---

### Contribution 2: MLA Latent Basis Alignment for Merging

**英文：**

> We identify latent basis mismatch as a key obstacle in MLA-space merging and propose a calibration-only Procrustes alignment method for KV and query latent spaces.

**中文：**

> 我们指出 MLA-space merging 中的一个关键障碍是 latent basis mismatch，并提出 calibration-only Procrustes alignment 方法，对齐 KV latent 和 query latent 空间。

**解释：**

MLA 中低秩结构：

\[
DU
\]

存在不唯一性：

\[
DU=(DR)(R^{-1}U)
\]

因此，即使两个 MLA 模型功能类似，其 latent basis 也可能不同。直接平均 \(D\) 和 \(U\) 可能造成语义错位。

解决方法：

1. 使用 calibration data 收集 latent activation：

\[
C_A = XD_A
\]

\[
C_B = XD_B
\]

2. 求 Procrustes 对齐：

\[
R^* = \arg\min_{R^TR=I}\|C_A R - C_B\|_F^2
\]

3. 对 source-derived latent 参数进行对齐后再 merge。

这是普通 model merging 与已有 MHA-to-MLA conversion 中都没有完整处理的问题。

---

### Contribution 3: RoPE-aware Branch-wise MLA Merging

**英文：**

> We propose RoPE-aware branch-wise merging, which separately handles the NoPE content branch and the RoPE positional branch. The content branch is used as the primary merging space, while the RoPE branch is conservatively preserved or frequency-aligned to avoid degrading long-context behavior.

**中文：**

> 我们提出 RoPE-aware branch-wise merging，将 NoPE content branch 和 RoPE positional branch 分开处理。内容分支作为主要融合空间，RoPE 分支则冻结、保守融合或频率对齐，以避免破坏长上下文能力。

**解释：**

MLA attention score 是：

\[
S = (q^C)^T k^C + (q^R)^T k^R
\]

其中：

- \((q^C)^T k^C\)：content score；
- \((q^R)^T k^R\)：positional score。

因此 merging 时不能把所有参数混合处理，而应分支处理：

- KV content branch：\(D^{KV},U^K,U^V\)，主合并空间；
- Q content branch：\(D^Q,U^Q\)，小比例同步合并；
- RoPE branch：\(QR,KR\)，冻结或保守合并。

这不同于已有 TransMLA/MHA2MLA 的 RoPE/NoPE 分离，因为它们主要服务于 conversion，而这里服务于 target-aware model merging。

---

### Contribution 4: Reliability-aware Conversion-to-Merge Pipeline

**英文：**

> We develop a layer-wise merge strategy based on conversion reconstruction error, activation alignment error, and RoPE mismatch, reducing destructive interference from unreliable layers.

**中文：**

> 我们提出 reliability-aware layer-wise merging，根据每层的转换重构误差、activation 对齐误差和 RoPE 分支误差动态决定融合强度，避免不可靠的转换层破坏 target MLA 模型。

**解释：**

不是所有层都适合 merge。

每层都有不同的：

- MHA-to-MLA conversion error；
- low-rank reconstruction error；
- latent alignment error；
- RoPE mismatch；
- attention logit drift。

因此定义 reliability score：

\[
\rho_l = \exp(-\alpha \epsilon_l^{conv}-\beta \epsilon_l^{align}-\gamma \epsilon_l^{rope})
\]

实际 merge ratio：

\[
\lambda_l = \lambda \rho_l
\]

这样可靠层多 merge，不可靠层少 merge 或不 merge。

---

## 9. Related Work 组织方式

### 9.1 MHA/GQA to MLA Conversion

包括：

- MHA2MLA / Towards Economical Inference
- TransMLA
- CARE
- Whisper-MLA
- Palu

重点说明：

> 这些工作研究如何转换单个模型的 attention 架构，但不研究 source MHA 与 target native MLA 的 model merging。

---

### 9.2 Efficient Attention and KV Cache Compression

包括：

- MQA
- GQA
- MLA / DeepSeek-V2 / DeepSeek-V3
- Palu
- KV cache quantization / pruning / compression

重点说明：

> 这些工作关注推理效率，而我们的目标是 efficiency-preserving capability fusion。

---

### 9.3 Model Merging

包括：

- Model Soups
- Task Arithmetic
- TIES-Merging
- DARE
- MergeKit
- Evolutionary model merging

重点说明：

> 这些方法主要假设模型同构，不处理 MLA latent basis 与 RoPE/NoPE branch。

---

### 9.4 Representation / Head Alignment

包括：

- Git Re-Basin
- ZipIt
- Align Attention Heads Before Merging Them
- Procrustes analysis for MHA→GQA
- activation alignment / CCA

重点说明：

> 这些工作启发了 latent basis alignment，但没有针对 MLA model merging。

---

## 10. 摘要草稿

### 英文摘要草稿

Multi-head latent attention (MLA) substantially reduces KV-cache memory by replacing per-head key-value caches with a shared low-rank latent and a decoupled RoPE key. Meanwhile, many existing open-source LLMs are trained with MHA or GQA, and model merging has emerged as a cost-effective way to combine model capabilities. However, existing MHA-to-MLA conversion methods focus on converting a single model, while existing model merging methods assume architecture-homogeneous parameter spaces. In this work, we study the problem of merging MHA/GQA models into native MLA models. We propose LAMA-Merge, a conversion-aware and MLA-aware merging framework consisting of MHA-to-MLA reparameterization, calibration-only latent basis alignment, RoPE-aware branch-wise merging, and reliability-aware layer-wise merge. Our method preserves the MLA cache structure while enabling capability transfer from MHA/GQA source models.

### 中文摘要草稿

MLA 通过共享低秩 latent 和解耦 RoPE key 显著降低 KV cache。然而，大量开源模型仍基于 MHA/GQA，而 model merging 是低成本融合模型能力的重要手段。现有 MHA-to-MLA 方法主要关注单模型架构转换，现有 model merging 方法则默认模型同构。本文研究将 MHA/GQA 模型融合进原生 MLA 模型的问题。我们提出 LAMA-Merge，一个 conversion-aware 且 MLA-aware 的融合框架，包括 MHA-to-MLA 重参数化、calibration-only latent basis alignment、RoPE-aware branch-wise merging 和 reliability-aware layer-wise merge。该方法在保持 MLA cache 结构的同时，实现 MHA/GQA source model 的能力注入。

---

## 11. 风险与注意事项

### 11.1 不要把 SVD 说成创新

SVD / low-rank factorization 已经被 MHA2MLA、TransMLA、CARE 等工作使用。

应写：

> We build on existing MHA-to-MLA conversion techniques.

不要写：

> We are the first to convert MHA to MLA by SVD.

---

### 11.2 不要把 RoPE/NoPE 分离说成创新

TransMLA 已经明确做 positional concentration 和 RoPE/NoPE 分离。

我们的创新不是分离本身，而是：

> branch-wise merging and target-aware alignment。

---

### 11.3 必须证明 merging 不是 conversion

实验中必须包含：

1. source MHA；
2. target MLA；
3. converted source MLA；
4. merged MLA。

不能只展示：

\[
MHA \rightarrow MLA
\]

否则会被认为只是 MHA2MLA / TransMLA 的变体。

---

### 11.4 必须证明 MLA-specific merging 有必要

应比较：

1. naive merge；
2. convert-then-linear-merge；
3. convert + latent alignment；
4. convert + branch-wise merge；
5. full LAMA-Merge。

这样才能证明：

- latent alignment 有必要；
- branch-wise RoPE-aware merge 有必要；
- reliability-aware layer-wise merge 有必要。

---

## 12. 最终推荐的论文贡献版本

### Contribution 1: Problem and Framework

We introduce the problem of MHA-to-MLA model merging and propose a conversion-aware, cache-preserving framework for merging MHA/GQA source models into native MLA target models.

### Contribution 2: Latent Basis Alignment

We identify latent basis mismatch as a key obstacle in MLA-space merging and propose a calibration-only Procrustes alignment method for KV and query latent spaces.

### Contribution 3: RoPE-aware Branch-wise Merging

We propose to separately merge NoPE content and RoPE positional branches, using content branches as the main merging space and conservative/frequency-aware treatment for RoPE branches.

### Contribution 4: Reliability-aware Layer-wise Merging

We develop a layer-wise merge strategy based on conversion reconstruction error, activation alignment error, and RoPE mismatch, reducing destructive interference from unreliable layers.

---

## 13. 最终一句话定位

> 本文不是提出一个新的 MHA-to-MLA conversion 方法，也不是提出一个普通 model merging 方法，而是提出一个 conversion-aware、MLA-aware、RoPE-aware、cache-preserving 的 MHA-to-MLA model merging 框架。

英文：

> This work is not merely another MHA-to-MLA conversion method or a generic model merging algorithm. Instead, it proposes a conversion-aware, MLA-aware, RoPE-aware, and cache-preserving framework for merging MHA/GQA models into native MLA models.
