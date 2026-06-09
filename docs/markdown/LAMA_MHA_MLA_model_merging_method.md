# LAMA: Latent Attention Merging via Architecture-aware Alignment

## 1. 研究问题

本文目标是探索一种尽量 **train-free / calibration-only** 的方法，将使用标准 **MHA/GQA/MQA** 注意力结构的语言模型，与使用 **MLA（Multi-head Latent Attention）** 的语言模型进行 model merging。

与传统 model merging 不同，这里的难点在于两个模型的 attention 架构并不同构：

- MHA/GQA/MQA 通常显式保存 per-head 或 grouped 的 Key/Value projection；
- MLA 将 Key/Value 信息压缩到 latent space，再通过投影恢复注意力所需表示；
- 因此两者的参数形状、KV cache 形式、attention 子空间语义均不完全一致。

所以本文的核心问题是：

> 如何将 MHA 模型的 attention 参数重参数化到 MLA-compatible latent attention space，并在该空间中实现 train-free 或 calibration-only model merging？

---

## 2. 核心假设

MLA 的 Key/Value projection 可以近似理解为低秩分解：

\[
K = X W_{\text{down}} W_{\text{up}}^K
\]

\[
V = X W_{\text{down}} W_{\text{up}}^V
\]

其中：

- \(W_{\text{down}} \in \mathbb{R}^{d_{\text{model}} \times r}\) 是 latent compression projection；
- \(W_{\text{up}}^K \in \mathbb{R}^{r \times d_K}\) 是 Key up-projection；
- \(W_{\text{up}}^V \in \mathbb{R}^{r \times d_V}\) 是 Value up-projection；
- \(r\) 是 latent dimension，通常远小于完整 KV 维度。

因此标准 MHA 的 KV projection：

\[
W_K^{\text{MHA}}, \quad W_V^{\text{MHA}}
\]

也可以被近似分解成 MLA-style 参数：

\[
[W_K^{\text{MHA}}, W_V^{\text{MHA}}]
\approx
W_{\text{down}}^{\text{MHA}} [W_{\text{up}}^{K,\text{MHA}}, W_{\text{up}}^{V,\text{MHA}}]
\]

这使得 MHA 模型可以被投影到 MLA-compatible parameter space，从而与原生 MLA 模型进行融合。

---

## 3. 方法总览

推荐主方法命名为：

> **LAMA: Latent Attention Merging via Architecture-aware Alignment**

整体流程分为三步：

1. **MHA-to-MLA Reparameterization**  
   使用 joint low-rank factorization 将 MHA 的 KV projection 转换为 MLA-style latent projection。

2. **Latent Space Alignment**  
   使用 weight-only 或 activation-based Procrustes alignment 对齐 MHA-derived latent space 与 MLA latent space。

3. **Reliability-aware Layer-wise Merging**  
   根据每层低秩重构误差和激活对齐误差，动态决定每层 merge ratio。

最终输出一个 MLA 架构的 merged model，目标是在保持 MLA 推理效率的同时吸收 MHA 模型的能力。

---

## 4. Stage 1: MHA-to-MLA Reparameterization

### 4.1 Joint KV Factorization

对每一层 attention，将 MHA 的 Key 和 Value projection 拼接：

\[
W_{KV}^{\text{MHA}} = [W_K^{\text{MHA}}, W_V^{\text{MHA}}]
\]

其中：

\[
W_{KV}^{\text{MHA}} \in \mathbb{R}^{d_{\text{model}} \times (d_K + d_V)}
\]

然后做 truncated SVD：

\[
W_{KV}^{\text{MHA}} \approx U_r \Sigma_r V_r^\top
\]

构造 MLA-style 参数：

\[
W_{\text{down}}^{\text{MHA}} = U_r \Sigma_r^{1/2}
\]

\[
W_{\text{up}}^{\text{MHA}} = \Sigma_r^{1/2} V_r^\top
\]

再将 up-projection 拆分为：

\[
W_{\text{up}}^{\text{MHA}} = [W_{\text{up}}^{K,\text{MHA}}, W_{\text{up}}^{V,\text{MHA}}]
\]

这样，MHA 的 KV projection 被转换为 MLA-compatible latent attention representation。

### 4.2 为什么使用 Joint KV Factorization？

相比分别分解 \(W_K\) 和 \(W_V\)，joint factorization 有两个优点：

1. 更接近 MLA 中 Key 和 Value 共享 latent cache 的设计；
2. 可以让 latent space 同时服务于 Key 和 Value，避免 K/V latent basis 不一致。

---

## 5. Stage 2: Latent Space Alignment

### 5.1 问题：latent basis 不唯一

低秩分解存在基变换不唯一性。对于任意可逆矩阵 \(R\)：

\[
W_{\text{down}} W_{\text{up}}
=
(W_{\text{down}}R)(R^{-1}W_{\text{up}})
\]

因此，即使两个 latent attention block 功能相似，它们的 latent basis 也可能完全不同。直接平均两个 latent projection 可能造成严重干扰。

### 5.2 Weight-only Procrustes Alignment

给定：

\[
D^A = W_{\text{down}}^{\text{MHA}}
\]

\[
D^B = W_{\text{down}}^{\text{MLA}}
\]

求一个正交矩阵 \(R\)，使得：

\[
R^* = \arg\min_{R^\top R = I} \|D^A R - D^B\|_F^2
\]

闭式解为：

\[
U \Sigma V^\top = (D^A)^\top D^B
\]

\[
R^* = U V^\top
\]

然后变换 MHA-derived 参数：

\[
\tilde{D}^A = D^A R^*
\]

\[
\tilde{U}^A = (R^*)^\top U^A
\]

如果 \(R\) 是正交矩阵，则：

\[
\tilde{D}^A \tilde{U}^A
=
D^A R^* (R^*)^\top U^A
=
D^A U^A
\]

因此 alignment 不改变 MHA-derived attention block 的原始函数近似。

### 5.3 Activation-based Procrustes Alignment

更推荐使用少量 calibration data 做 activation-based alignment。

给定校准文本 \(X\)，收集两个模型的 latent activations：

\[
C^A = X D^A
\]

\[
C^B = X D^B
\]

求：

\[
R^* = \arg\min_{R^\top R=I} \|C^A R - C^B\|_F^2
\]

该方法不需要训练、不需要反向传播，只需要 forward pass，因此属于 calibration-only。

相比 weight-only alignment，它更贴近模型实际行为。

---

## 6. Stage 3: Reliability-aware Layer-wise Merging

不是所有层都适合 merge。对于某些层，MHA 的 KV projection 可能难以被低秩 latent space 表达；对于另一些层，MHA-derived latent space 与 MLA latent space 可能对齐较差。

因此，为每层计算两个 reliability 指标。

### 6.1 Low-rank Reconstruction Error

\[
\epsilon_l^{\text{rank}}
=
\frac{
\|W_{KV,l}^{\text{MHA}} - D_l^A U_l^A\|_F
}{
\|W_{KV,l}^{\text{MHA}}\|_F
}
\]

该指标衡量第 \(l\) 层 MHA attention 是否容易被 MLA-style latent factorization 表示。

### 6.2 Activation Alignment Error

\[
\epsilon_l^{\text{act}}
=
\frac{
\|C_l^A R_l^* - C_l^B\|_F
}{
\|C_l^B\|_F
}
\]

该指标衡量 MHA-derived latent space 与 MLA latent space 的实际激活对齐程度。

### 6.3 Layer-wise Merge Coefficient

定义每层 reliability：

\[
\rho_l = \exp(-\alpha \epsilon_l^{\text{rank}} - \beta \epsilon_l^{\text{act}})
\]

然后每层实际 merge ratio 为：

\[
\lambda_l = \lambda \rho_l
\]

其中：

- \(\lambda\) 是全局 merge ratio；
- \(\alpha, \beta\) 控制两个误差项的权重。

### 6.4 Final Merge

对齐后的 MHA-derived 参数记为：

\[
\tilde{D}_l^A, \quad \tilde{U}_l^A
\]

原生 MLA 参数记为：

\[
D_l^B, \quad U_l^B
\]

最终合并：

\[
D_l^{\text{merge}}
=
(1-\lambda_l)D_l^B + \lambda_l \tilde{D}_l^A
\]

\[
U_l^{\text{merge}}
=
(1-\lambda_l)U_l^B + \lambda_l \tilde{U}_l^A
\]

其中 \(U_l\) 可以进一步拆分为：

\[
U_l = [U_l^K, U_l^V]
\]

即：

\[
U_l^{K,\text{merge}}
=
(1-\lambda_l)U_l^{K,B} + \lambda_l \tilde{U}_l^{K,A}
\]

\[
U_l^{V,\text{merge}}
=
(1-\lambda_l)U_l^{V,B} + \lambda_l \tilde{U}_l^{V,A}
\]

---

## 7. Optional: Structured TIES for Latent Attention

为了减少 merging 中的参数冲突，可以在 Stage 3 中加入 TIES-style 处理。

普通 TIES 包括：

1. Trim：保留重要参数变化；
2. Elect Sign：选择主导符号；
3. Disjoint Merge：只合并符号一致的部分。

对于 latent attention，可以设计结构化版本。

### 7.1 Latent-dimension-level Trim

计算每个 latent dimension 的贡献：

\[
s_j = \|D[:,j]\|_2 \cdot \|U[j,:]\|_2
\]

只保留贡献较大的 latent dimensions。

### 7.2 Head-level Trim

如果可以将 latent dimensions 或 up-projection 输出映射到 attention heads，则可以计算每个 head 的 delta norm：

\[
s_h = \|\Delta_h\|_F
\]

只保留重要 heads。

### 7.3 Block-level TIES

可以将 attention 参数分成以下 block：

- query projection；
- latent down projection；
- key up projection；
- value up projection；
- output projection。

然后按 block 进行 sign agreement 和 selective merging。

这可以作为主方法的增强版本：

> **LAMA-TIES: Structured TIES for Latent Attention Merging**

---

## 8. Alternative Baseline: MLA-to-MHA Expansion then Merge

另一种简单 baseline 是将 MLA 展开回 MHA-style projection：

\[
W_K^{\text{MLA, expanded}} = D^{\text{MLA}} U^{K,\text{MLA}}
\]

\[
W_V^{\text{MLA, expanded}} = D^{\text{MLA}} U^{V,\text{MLA}}
\]

然后与 MHA 进行普通参数平均：

\[
W_K^{\text{merge}}
=
(1-\lambda)W_K^{\text{MHA}}
+
\lambda W_K^{\text{MLA, expanded}}
\]

\[
W_V^{\text{merge}}
=
(1-\lambda)W_V^{\text{MHA}}
+
\lambda W_V^{\text{MLA, expanded}}
\]

这个方法实现简单，但会失去 MLA 的 KV cache 压缩优势，因此更适合作为 baseline，而不是主方法。

---

## 9. 实验设计建议

### 9.1 模型选择

理想实验设置是：

1. 使用一个 MHA/GQA 模型作为 source model；
2. 使用一个结构相近的 MLA 模型作为 target model；
3. 两者尽量共享 tokenizer、hidden size、layer 数和 FFN 结构。

现实中公开模型可能很难天然配对，因此建议先做可控实验：

- 从一个小型 MHA Transformer 出发；
- 用 SVD 将其转换成 MLA-style model；
- 可选：对 MLA-style model 做极少量 uptraining，构造 MLA counterpart；
- 再验证 train-free / calibration-only merging 方法。

可选模型：

- GPT-2 small；
- Pythia small；
- TinyLlama；
- 自训练小型 decoder-only Transformer。

### 9.2 Baselines

建议至少比较：

1. 原始 MHA model；
2. 原始 MLA model；
3. naive parameter averaging；
4. MLA-to-MHA expand-then-merge；
5. MHA-to-MLA factorize-then-merge without alignment；
6. factorization + weight-only alignment；
7. factorization + activation-based alignment；
8. factorization + activation alignment + reliability-aware layer-wise merging；
9. optional LAMA-TIES。

### 9.3 评估指标

#### 能力指标

- perplexity；
- MMLU；
- ARC；
- HellaSwag；
- GSM8K；
- BBH；
- HumanEval，如果目标模型支持代码能力。

#### 推理效率指标

因为 MLA 的主要动机是推理效率，需要评估：

- KV cache memory；
- decoding tokens/s；
- prefill latency；
- decode latency；
- fixed GPU memory 下的 maximum batch size；
- long-context setting 下的显存占用。

#### Merging 质量指标

可以定义能力继承率：

\[
\text{Retention}_{\text{MHA}}
=
\frac{
S_{\text{merge}} - S_{\text{MLA}}
}{
S_{\text{MHA}} - S_{\text{MLA}}
}
\]

用于衡量 merged model 从 MHA 模型继承了多少能力。

---

## 10. Ablation Study

### 10.1 Latent Rank

比较不同 latent dimension：

\[
r \in \{64, 128, 256, 512\}
\]

观察能力与 KV cache efficiency 的 trade-off。

### 10.2 Alignment 类型

比较：

1. no alignment；
2. weight-only Procrustes；
3. activation-based Procrustes；
4. CCA alignment；
5. ridge-regression alignment。

### 10.3 Merge Ratio

比较：

\[
\lambda \in \{0.1, 0.2, 0.3, 0.5, 0.7\}
\]

### 10.4 Layer Selection

比较：

1. all layers；
2. bottom layers only；
3. middle layers only；
4. top layers only；
5. reliability-aware selected layers。

---

## 11. 最小可行实现 MVP

### Step 1: 从小模型开始

不要一开始直接上 DeepSeek-V2 / 大型 LLM。建议先选择 GPT-2 small 或 Pythia small 级别模型。

### Step 2: 构造 MLA-style attention block

将 MHA 的 \(W_K, W_V\) 通过 joint SVD 分解为：

\[
W_{KV}^{\text{MHA}} \approx D U
\]

然后实现 MLA-style attention block：

\[
C = X D
\]

\[
K = C U^K
\]

\[
V = C U^V
\]

### Step 3: 测试 SVD conversion 的性能下降

先不做 merging，只测试：

- 原始 MHA model perplexity；
- SVD-converted MLA-style model perplexity；
- 不同 rank 下的性能和效率变化。

### Step 4: 构造 MLA counterpart

可以有两种方式：

1. 使用 SVD-converted MLA-style model 作为 target；
2. 对 SVD-converted model 做少量 uptraining，得到更强的 MLA counterpart。

注意：uptraining 是为了构造实验对象，不是 merging 方法本身。

### Step 5: 实现 LAMA merging

依次实现：

1. factorize-then-merge；
2. factorization + weight alignment；
3. factorization + activation alignment；
4. factorization + activation alignment + reliability-aware merging。

---

## 12. 论文贡献写法

可以将贡献写成三点：

### Contribution 1

提出第一个针对 MHA 与 MLA 异构 attention 架构的 train-free / calibration-only merging 框架。

> We propose an architecture-aware framework for merging standard MHA models into MLA-based models without gradient-based training.

### Contribution 2

提出 MHA-to-MLA reparameterization，将标准 KV projection 低秩分解成 MLA-compatible latent representation。

> We introduce a low-rank reparameterization that projects MHA key-value projections into an MLA-compatible latent attention space.

### Contribution 3

提出 latent basis alignment 和 reliability-aware layer-wise merging，缓解 latent subspace 不对齐和低秩近似误差。

> We further develop a calibration-only latent alignment and reliability-aware merging strategy to reduce basis mismatch and layer-wise interference.

---

## 13. 推荐论文标题

1. **LAMA: Latent Attention Merging via Architecture-aware Alignment**
2. **Training-Free Merging of MHA and MLA Language Models via Latent Attention Alignment**
3. **Architecture-Aware Model Merging for Multi-Head and Multi-Head Latent Attention**
4. **From Multi-Head to Latent Attention: Training-Free Checkpoint Fusion via Low-Rank Reparameterization**
5. **Can MHA and MLA Models Be Merged Without Training? A Study of Attention-Space Alignment**

---

## 14. 相关工作脉络

### 14.1 Train-free Model Merging

- Model Soups
- Task Arithmetic
- TIES-Merging
- DARE
- MergeKit

这类方法通常假设模型同构、参数可以一一对应。

### 14.2 Parameter / Representation Alignment

- Git Re-Basin
- ZipIt!
- RegMean
- Fisher-weighted averaging
- activation-aware merging

这类方法与本文的 latent basis alignment 相关。

### 14.3 Efficient Attention Variants

- MQA: Fast Transformer Decoding: One Write-Head is All You Need
- GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints
- MLA: DeepSeek-V2 / DeepSeek-V3

这类工作提供 MHA 到 KV-compressed attention 的结构背景。

### 14.4 Heterogeneous LLM Fusion

- FuseChat
- Evolutionary optimization of model merging recipes
- collaborative LLM survey

这类方法多涉及轻量训练、搜索或知识融合，而本文强调 train-free / calibration-only architecture-aware merging。

---

## 15. 最推荐的最终方法版本

最推荐实现的版本是：

> **Calibration-only MHA-to-MLA merging via low-rank KV factorization and activation-based latent alignment.**

完整流程：

1. 对 MHA 的 \(W_K, W_V\) 做 joint low-rank factorization；
2. 得到 MLA-compatible latent KV projection；
3. 用少量 calibration data 收集 latent activations；
4. 用 Procrustes 对齐 MHA-derived latent space 和 MLA latent space；
5. 根据重构误差和激活误差做 layer-wise merge；
6. 输出一个 MLA 架构模型，保留 MLA 的 KV cache efficiency，同时吸收 MHA 模型能力。

这个方法的优点是：

- 方法清晰；
- 可实现；
- 不依赖梯度训练；
- 有明确数学解释；
- 能自然扩展到 structured TIES；
- 与现有 model merging 和 efficient attention literature 都能建立清楚联系。
