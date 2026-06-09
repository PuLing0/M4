# MHA-MLA Model Merging 可能遇到的问题清单

## 0. 文档目的

本文系统列举在实现 **MHA 与 MLA（Multi-head Latent Attention）model merging** 过程中可能遇到的所有关键问题。

目标任务是：

> 在尽量 train-free / calibration-only 的条件下，将 MHA/GQA/MQA 架构模型的能力融合进 MLA 架构模型，同时保留 MLA 的 KV cache efficiency、RoPE/NoPE 机制和长上下文能力。

由于 MLA 与标准 MHA 的 attention 结构存在显著差异，该问题不是普通同构模型参数平均，而是一个 **architecture-aware / RoPE-aware / cache-preserving heterogeneous model merging** 问题。

---

## 1. 总体架构不一致问题

### 1.1 Attention 参数结构不一致

标准 MHA 通常是：

\[
Q=hW_Q,\quad K=hW_K,\quad V=hW_V
\]

MLA 则是：

\[
c^{KV}=W^{DKV}h
\]

\[
k^C=W^{UK}c^{KV}
\]

\[
v=W^{UV}c^{KV}
\]

\[
k^R=\text{RoPE}(W^{KR}h)
\]

\[
c^Q=W^{DQ}h
\]

\[
q^C=W^{UQ}c^Q
\]

\[
q^R=\text{RoPE}(W^{QR}c^Q)
\]

需要解决的问题：

- MHA 的 \(W_Q,W_K,W_V\) 如何映射到 MLA 的多组参数？
- 是否以 MLA 为 target architecture？
- 是否允许 merged model 退化回 MHA？
- 如果保持 MLA 架构，MHA 能力如何进入 MLA latent branch？
- 普通 parameter averaging 是否完全不可用，还是可以作为 baseline？

---

### 1.2 参数形状不一致

MHA 与 MLA 可能具有不同：

- hidden size；
- number of heads；
- head dimension；
- q/k dimension；
- v dimension；
- RoPE dimension；
- NoPE dimension；
- KV latent rank；
- Q latent rank；
- layer 数；
- FFN / MoE 结构；
- vocab size。

需要解决：

- 形状不一致时是否做 projection？
- 是否只在 controlled setting 中做同构 hidden size 实验？
- 是否允许 block-level merging 而不是 full-model merging？
- 不同 layer 数如何对齐？
- 不同 head 数如何匹配？

---

### 1.3 参数语义不一致

即使形状一致，参数语义也可能不一致。

例如：

- MHA 的某一段 key dim 不一定等价于 MLA 的 NoPE key dim；
- MHA 的 full-RoPE dim 不一定能直接映射到 MLA 的 RoPE dim；
- MLA 的 shared RoPE key 与 MHA 的 per-head RoPE key 语义不同；
- MLA 的 \(c^{KV}\) 是 shared latent，不对应某个具体 head。

需要解决：

- 如何证明参数映射后的语义合理？
- 是否需要 activation-level alignment？
- 是否需要 logit-level calibration？

---

## 2. RoPE / NoPE 分解问题

### 2.1 MLA 是 partial RoPE + partial NoPE

MLA 中：

\[
q_i=[q_i^C;q_i^R]
\]

\[
k_i=[k_i^C;k^R]
\]

其中：

- \(q_i^C,k_i^C\)：NoPE/content branch；
- \(q_i^R,k^R\)：RoPE/positional branch。

需要解决：

- MHA 的 Q/K 如何拆成 NoPE 和 RoPE 两个分支？
- 如果 MHA 本身是 partial RoPE，如何对应到 MLA？
- 如果 MHA 是 full RoPE，如何构造 NoPE branch？

---

### 2.2 Full-RoPE MHA 到 MLA partial-RoPE 的分解问题

很多 MHA 模型是 full RoPE：

\[
S_i^{MHA}=\text{RoPE}(q_i)^\top\text{RoPE}(k_i)
\]

MLA 希望：

\[
S_i^{MLA}=(q_i^C)^\top k_i^C+(q_i^R)^\top k^R
\]

需要解决：

- 如何把 full-RoPE score 分解为 content score + positional score？
- 是否可以在 pre-RoPE space 做 PCA/CCA/SVD？
- 是否需要 calibration data？
- 这种分解是否唯一？
- 分解误差如何度量？
- 分解失败时是否只能冻结 MLA RoPE branch？

---

### 2.3 RoPE 维度选择问题

目标 MLA 有固定：

- `qk_nope_head_dim`；
- `qk_rope_head_dim`。

source MHA 可能没有相同维度。

需要解决：

- source head dim 如何切分为 rope/nope？
- 如果 source rope dim 大于 target rope dim，如何压缩？
- 如果 source rope dim 小于 target rope dim，如何扩展？
- 是否按照 rotary pair 而非单维度切分？
- 如何避免打断 RoPE pair？

---

### 2.4 RoPE frequency schedule 不一致

source 和 target 可能使用不同：

- RoPE base；
- RoPE dim；
- NTK scaling；
- YaRN scaling；
- max position embeddings；
- long-context extension 策略。

需要解决：

- 不同 RoPE frequency 如何匹配？
- 是否需要 frequency-aware alignment？
- 是否需要先统一 RoPE scaling？
- 如果 target 使用 YaRN，而 source 不使用，是否能 merge RoPE branch？
- 是否应该冻结 target RoPE branch？

---

### 2.5 RoPE pair 结构不能被破坏

RoPE 维度按 pair 组织：

\[
(x_{2m},x_{2m+1})
\]

每个 pair 对应一个旋转频率。

需要解决：

- 不能对 RoPE branch 使用普通 full Procrustes；
- 不能随意混合不同 frequency pairs；
- 是否只能做 pair-wise 2D alignment？
- 是否允许 pair permutation？
- pair permutation 是否必须基于 frequency matching？

---

## 3. KV cache 结构保持问题

### 3.1 MHA cache 与 MLA cache 不同

标准 MHA cache：

\[
\text{Cache}_{MHA}=\{K,V\}
\]

MLA cache：

\[
\text{Cache}_{MLA}=\{c^{KV},k^R\}
\]

需要解决：

- merged model 是否仍然缓存 \(c^{KV},k^R\)？
- 是否不再缓存完整 \(k^C,v\)？
- 是否不引入 per-head RoPE key cache？
- 是否保持 MLA 的 KV cache memory 优势？

---

### 3.2 MHA KV 到 MLA latent 的低秩压缩问题

需要将：

\[
[W_K^C,W_V]
\]

压缩成：

\[
D^{KV}[U^K,U^V]
\]

需要解决：

- 用 SVD 还是 activation-aware factorization？
- rank 如何选择？
- 每层是否使用相同 rank？
- 是否 joint factorize K/V？
- 是否分别 factorize K 和 V？
- joint factorization 是否导致 K 或 V 某一方重构变差？
- 低秩误差大时如何处理？

---

### 3.3 cache efficiency 与能力之间的 trade-off

较大 rank 更接近 MHA，但 cache 更大；较小 rank 更高效但误差更大。

需要解决：

- 目标 rank 如何选择？
- 是否以 DeepSeek 配置为固定 rank？
- 是否做 layer-wise rank？
- 是否评估 KV cache/token/layer？
- 是否评估 decode latency 和 max batch size？

---

## 4. Query 分支处理问题

### 4.1 Q 也有 low-rank compression

MLA 中：

\[
c^Q=W^{DQ}h
\]

\[
q^C=W^{UQ}c^Q
\]

\[
q^R=\text{RoPE}(W^{QR}c^Q)
\]

需要解决：

- 是否必须将 MHA \(W_Q\) 映射到 \(W^{DQ},W^{UQ},W^{QR}\)？
- 如果只 merge KV，不 merge Q，attention 是否会失配？
- Q branch 是否应该用较小 merge ratio？
- Q latent \(c^Q\) 如何与 target MLA 对齐？

---

### 4.2 q_nope 与 q_rope 共享 cQ 的问题

MLA 中 q_nope 和 q_rope 都来自同一个 \(c^Q\)。

需要解决：

- 是否对 \([W_Q^{nope},W_Q^{rope}]\) 做 joint factorization？
- 如果分别 factorize，会不会破坏共享 bottleneck？
- 如果 joint factorize，RoPE branch 的 pair 结构如何保持？
- q_nope/q_rope 的 scale 如何匹配？

---

### 4.3 Query 不 cache，但影响 attention logits

Query 不进入 KV cache，但它直接影响 attention score。

需要解决：

- 是否需要同步校准 Q/K scale？
- merged Q 与 merged K 是否保持 dot-product 分布稳定？
- 是否需要 softmax temperature 或 scaling correction？

---

## 5. RoPE branch merging 问题

### 5.1 k_rope 是 shared head，而 MHA key 通常 per-head

MLA 中：

\[
k^R\quad \text{shared across heads}
\]

MHA 中通常：

\[
k_i^R\quad \text{per-head}
\]

需要解决：

- 如何将 per-head \(W_{K,i}^R\) 压缩成 shared \(W^{KR}\)？
- head average 是否足够？
- weighted average 的权重如何确定？
- 是否需要 least-squares fitting？
- 是否需要保留多个 shared RoPE keys？如果保留多个，会不会破坏 MLA cache 假设？

---

### 5.2 RoPE branch 是否应该 merge

RoPE 负责位置和长上下文能力，风险很高。

需要解决：

- 第一阶段是否冻结 target MLA RoPE？
- 何时允许小比例 merge？
- \(\lambda_R\) 如何选择？
- 是否需要单独评估 long-context？
- RoPE merge 后是否破坏 NIAH/LongBench？

---

### 5.3 RoPE logit-level calibration 问题

直接 merge \(W^{QR},W^{KR}\) 可能不稳定。

可以拟合：

\[
S_R^{merge}\approx(1-\lambda_R)S_R^{target}+\lambda_RS_R^{source}
\]

需要解决：

- 如何收集 RoPE-only logits？
- 如何分离 content logits 和 RoPE logits？
- 使用 closed-form least squares 还是 alternating least squares？
- 是否会过拟合 calibration prompts？
- 是否仍然 train-free？

---

## 6. Latent space 对齐问题

### 6.1 低秩分解 basis 不唯一

\[
DU=(DR)(R^{-1}U)
\]

因此 source-derived latent 与 target MLA latent 不一定对齐。

需要解决：

- KV latent \(c^{KV}\) 如何对齐？
- Q latent \(c^Q\) 如何对齐？
- 使用 weight-only Procrustes 还是 activation-based Procrustes？
- 是否需要 CCA？
- 是否允许非正交变换？
- 非正交变换是否会改变 scale？

---

### 6.2 Activation alignment 数据问题

需要 calibration data。

需要解决：

- calibration data 选什么？
- 多少样本足够？
- 是否需要 domain-specific data？
- 是否需要 long-context data？
- 是否需要 source/target 都跑 forward？
- 是否计算成本过高？

---

### 6.3 Layer-wise latent 对齐问题

每层 latent basis 可能不同。

需要解决：

- 每层单独对齐还是共享对齐？
- 每层误差如何度量？
- 对齐失败的层是否跳过？
- 是否只 merge middle/upper layers？

---

## 7. Head 对齐问题

### 7.1 Attention head permutation symmetry

不同模型的 head 顺序未必一致。

需要解决：

- source head 与 target head 如何匹配？
- 是否使用 Hungarian matching？
- 相似度基于 weight 还是 activation？
- 是否基于 attention pattern similarity？
- 是否需要先 head align 再 SVD？

---

### 7.2 Head-to-latent 映射问题

MLA latent 是 shared bottleneck，不直接等价于某个 head。

需要解决：

- MHA per-head 信息如何压入 shared latent？
- 是否应该先聚类 heads？
- latent dimension 是否需要按 head 分组？
- 是否做 structured TIES 按 head/latent dim merge？

---

## 8. Merge ratio 与可靠性控制问题

### 8.1 一个全局 lambda 不够

需要 branch-wise ratio：

\[
\lambda_{KV},\lambda_Q,\lambda_R
\]

通常建议：

\[
\lambda_{KV}>\lambda_Q>\lambda_R
\]

需要解决：

- 每个 branch 的 lambda 如何选？
- 是否 grid search？
- 是否根据 reliability 自动调整？
- 是否需要任务相关 adaptive lambda？

---

### 8.2 Layer-wise merge ratio

不同层适合不同 merge 强度。

需要解决：

- 哪些层适合 merge？
- bottom/middle/top layers 有何差异？
- 是否只 merge 部分层？
- 是否根据重构误差跳过某些层？

---

### 8.3 Reliability 指标设计

可能指标包括：

- KV low-rank reconstruction error；
- Q low-rank reconstruction error；
- latent activation alignment error；
- RoPE logit mismatch；
- attention entropy shift；
- output activation drift；
- perplexity on calibration set。

需要解决：

- 哪些指标最能预测 merge 成败？
- 如何组合成 reliability score？
- 指标阈值如何设定？

---

## 9. Attention logit 与 scale 稳定问题

### 9.1 Content score 与 RoPE score scale 不匹配

MLA score：

\[
S=(q^C)^\top k^C+(q^R)^\top k^R
\]

merge 后可能出现：

- content score 过大；
- RoPE score 过小；
- RoPE score 过大；
- softmax 过尖；
- softmax 过平。

需要解决：

- 是否需要 branch-wise rescale？
- 是否需要 score normalization？
- 是否需要 attention temperature 校准？
- 是否保持原 MLA softmax scale？

---

### 9.2 Attention pattern drift

merge 后 attention pattern 可能偏离 target/source。

需要解决：

- 如何度量 attention pattern similarity？
- 是否比较 KL divergence？
- 是否比较 attention entropy？
- 是否比较 long-distance attention mass？

---

## 10. 非 attention 参数问题

### 10.1 FFN / MoE 不一致

DeepSeek MLA 模型通常还带 MoE，MHA source 可能是 dense FFN。

需要解决：

- 是否只 merge attention？
- dense FFN 如何 merge 到 MoE experts？
- router 如何 merge？
- expert permutation 如何处理？
- shared expert 与 routed expert 如何对齐？

建议：第一阶段不要处理 FFN/MoE，只研究 attention-level merging。

---

### 10.2 Norm 参数问题

需要解决：

- RMSNorm/LayerNorm 参数是否 merge？
- 如果 source/target activation scale 不同，norm 是否冻结？
- 是否需要 post-merge scale calibration？

---

### 10.3 Embedding / LM head / tokenizer 问题

需要解决：

- tokenizer 是否相同？
- vocab size 是否相同？
- embedding 是否共享？
- LM head 是否 tied？
- tokenizer 不同是否只能做 block-level functional merging？

---

## 11. 模型选择与实验构造问题

### 11.1 公开模型很难天然配对

真实公开模型可能同时不同：

- tokenizer；
- hidden size；
- layer 数；
- head 数；
- FFN/MoE；
- training corpus；
- RoPE scaling。

需要解决：

- 是否先做 controlled setting？
- 是否自己构造 MLA counterpart？
- 是否只做小模型实验？

---

### 11.2 Controlled setting 的构造问题

可选做法：

1. 选择 MHA 小模型；
2. SVD 转成 MLA-style model；
3. 可选少量 uptraining 得到 MLA counterpart；
4. 研究 merging。

需要解决：

- 自构造 MLA counterpart 是否足够有说服力？
- uptraining 是否违背 train-free merging 叙事？
- 如何区分“构造模型对象的训练”和“merging 方法本身不训练”？

---

## 12. 评估问题

### 12.1 能力评估

需要评估：

- perplexity；
- MMLU；
- ARC；
- HellaSwag；
- GSM8K；
- BBH；
- HumanEval；
- domain-specific benchmarks。

问题：

- source 能力是否真的注入？
- target 能力是否下降？
- merged 是否优于 target？
- merged 是否接近 source？

---

### 12.2 效率评估

必须证明保留 MLA 优势：

- KV cache memory；
- decode tokens/s；
- prefill latency；
- decode latency；
- maximum batch size；
- long-context memory。

问题：

- 如果只看 perplexity，不足以证明 MLA merging 成功；
- 如果 cache 退化到 MHA，方法意义下降。

---

### 12.3 长上下文评估

需要评估：

- Needle-in-a-Haystack；
- LongBench；
- long-context perplexity；
- retrieval accuracy vs context length。

问题：

- RoPE branch 是否被破坏？
- long context 是否保持？
- frozen RoPE 是否比 merged RoPE 更稳？

---

## 13. Train-free / calibration-only 边界问题

需要明确：

- SVD 是否 train-free？是。
- Procrustes 是否 train-free？是，但需要 calibration forward。
- least squares 是否 train-free？通常可称 closed-form calibration-only。
- alternating least squares 是否仍然 train-free？需要谨慎表述。
- 少量 uptraining 是否只用于构造 MLA counterpart，而非 merging？需要在论文中说清楚。

---

## 14. 工程实现问题

### 14.1 Hook activations

需要 hook：

- pre-RoPE Q/K；
- q_nope/q_rope；
- k_nope/k_rope；
- cKV/cQ；
- attention logits；
- attention outputs。

问题：

- 不同模型代码实现不同；
- FlashAttention 可能不暴露 logits；
- cache path 与 training forward path 不同。

---

### 14.2 权重形状和转置约定

不同框架中 Linear weight shape 可能是：

- `[out_features, in_features]`；
- 或数学公式中的 `[in_features, out_features]`。

需要解决：

- SVD 时方向不能搞错；
- split q/k/v dim 不能搞错；
- head reshape 顺序不能搞错；
- RoPE pair ordering 不能搞错。

---

### 14.3 RoPE 实现差异

RoPE 实现可能有：

- interleaved pair；
- half-split pair；
- different rotate_half conventions；
- scaling mscale；
- YaRN extra factors。

需要解决：

- source/target RoPE convention 是否一致？
- pair-wise alignment 是否基于正确 pair order？
- 是否需要转换 RoPE convention？

---

## 15. 最关键问题优先级

### 第一优先级：MVP 必须解决

1. 选择同 tokenizer、同 hidden size、同 layer 数的 controlled setting；
2. 实现 MHA KV 到 MLA KV latent 的低秩转换；
3. 保持 MLA cache 结构 \(\{c^{KV},k^R\}\)；
4. 冻结 target MLA RoPE branch；
5. 实现 KV latent activation alignment；
6. 实现 KV NoPE/content branch merge；
7. 评估 perplexity 与 KV cache memory；
8. 检查 attention score/entropy 是否稳定。

---

### 第二优先级：增强方法

1. Q NoPE/content branch merge；
2. branch-wise merge ratio；
3. layer-wise reliability；
4. head alignment；
5. small-ratio RoPE merge。

---

### 第三优先级：完整论文贡献

1. full-RoPE MHA decomposition；
2. per-head RoPE K 到 shared RoPE K 的 logit-preserving fitting；
3. pair-wise / frequency-aware RoPE alignment；
4. RoPE logit-level calibration；
5. long-context preservation analysis；
6. attention-level + full-model 扩展。

---

## 16. 十大核心难题总结

1. **MHA 参数如何映射到 MLA 的多分支结构**：\(W_Q,W_K,W_V\) 到 \(W^{DKV},W^{UK},W^{UV},W^{DQ},W^{UQ},W^{QR},W^{KR}\)。

2. **full-RoPE MHA 如何拆成 NoPE/content branch 与 RoPE/position branch**。

3. **MHA per-head RoPE key 如何压缩成 MLA shared RoPE key**。

4. **如何保持 MLA cache 结构 \(\{c^{KV},k^R\}\)，而不是退化成 MHA KV cache**。

5. **如何对齐 source-derived latent space 与 target MLA latent space**。

6. **如何处理 Q branch，避免 merged Q/K attention logits 失配**。

7. **如何不破坏 RoPE frequency pair 结构和长上下文能力**。

8. **如何设置 branch-wise 与 layer-wise merge ratio**。

9. **如何在模型尺寸、head 数、tokenizer、FFN/MoE 不一致时构造可控实验**。

10. **如何证明 merged model 同时继承 source 能力、保持 target 能力、并保留 MLA 推理效率**。

---

## 17. 建议结论

不要一开始尝试解决所有问题。最可行的第一步是：

> **冻结 MLA 的 RoPE branch，只做 MHA 到 MLA NoPE/KV latent branch 的转换、对齐和合并。**

如果该 MVP 成功，再逐步加入：

1. Q NoPE branch；
2. branch-wise reliability；
3. small-ratio RoPE merge；
4. per-head-to-shared RoPE fitting；
5. full-RoPE decomposition；
6. long-context evaluation。

这是最符合 MLA 机制、风险最低、也最容易形成论文贡献的路线。
