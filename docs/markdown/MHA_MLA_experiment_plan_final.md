# MHA-to-MLA Model Merging 实验规划书

## 0. 实验规划核心修正

本实验规划需要区分两个维度：

1. **模型规模维度**：小模型验证 → 大模型验证；
2. **实验任务维度**：
   - Step 1：MHA 模型转换为 MLA 模型；
   - Step 2：MHA 转换后的 MLA 与已有 MLA 模型合并；
   - Step 3：两个 MHA 模型都转换为 MLA 后再合并。

这两个维度是正交的，不应混在一起理解。

也就是说，正确的实验设计不是：

```text
小模型只验证 conversion，大模型只验证 merging
```

而应该是：

```text
小模型上完整验证 Step 1 / Step 2 / Step 3
大模型上也完整验证 Step 1 / Step 2 / Step 3
```

小模型用于低成本、快速迭代、消融分析；大模型用于证明方法在真实 LLM setting 下仍然成立。

---

## 1. 总体实验结构

本文实验分为三个主要步骤，每个步骤都应该在小模型与大模型上分别验证。

```text
Step 1: MHA/GQA → MLA conversion
    验证 MHA/GQA 模型能否被稳定转换成 MLA 格式。

Step 2: Converted MLA + Existing MLA merging
    验证一个 MHA/GQA source 转成 MLA 后，能否与已有 MLA target 融合。

Step 3: Converted MLA + Converted MLA merging
    验证两个不同 MHA/GQA source 都转换为 MLA 后，能否在 MLA-space 中融合能力。
```

对应模型规模：

```text
Small-scale:
    GPT-2 / Pythia / SmolLM2

Large-scale:
    LLaMA3-8B / LLaMA3-8B fine-tuned variants / TransMLA-LLaMA3-8B
```

---

## 2. 实验目标

本实验希望回答四个核心问题：

1. **Conversion 可行性**  
   MHA/GQA 模型能否通过 low-rank KV factorization、RoPE/NoPE 分离等方法转换为 MLA 格式？

2. **Merging 可行性**  
   转换后的 source MLA 能否与已有 target MLA 稳定合并？

3. **多能力融合能力**  
   两个不同专业领域的 MHA/GQA 模型都转换为 MLA 后，能否融合成一个同时具备两种能力的 MLA 模型？

4. **MLA 效率保持**  
   融合后的模型是否仍然保持 MLA 的 KV cache 优势，而不是退化回 MHA/GQA 的完整 KV cache？

---

## 3. 实验对象选择

### 3.1 小模型候选

#### 3.1.1 GPT-2

候选模型：

```text
openai-community/gpt2
```

特点：

- 无 RoPE；
- 使用 learned absolute positional embedding；
- 适合验证最基础的 low-rank KV conversion；
- 不适合验证 RoPE/NoPE 分支逻辑。

用途：

```text
用于 Step 1 的最小 debug：MHA → Latent-KV / MLA-like conversion。
```

注意：GPT-2 不是完整 DeepSeek-style MLA 实验对象，只能作为 toy/debug experiment。

---

#### 3.1.2 Pythia

候选模型：

```text
EleutherAI/pythia-160m
EleutherAI/pythia-410m
```

特点：

- 小模型，实验速度快；
- 适合验证 low-rank KV factorization、latent alignment、layer-wise reliability；
- 与 DeepSeek-style MLA 的 RoPE/NoPE 结构仍有差距。

用途：

```text
用于 Step 1 / Step 3 的快速 debug 和 controlled merging。
```

---

#### 3.1.3 SmolLM2

候选模型：

```text
HuggingFaceTB/SmolLM2-135M
HuggingFaceTB/SmolLM2-360M
HuggingFaceTB/SmolLM2-1.7B
```

特点：

- 比 GPT-2/Pythia 更接近现代小型 LLM；
- 体量适中，可作为小模型和中等规模模型的桥梁；
- 如果存在 MHA2MLA / TransMLA 风格的 SmolLM2-MLA checkpoint，可以作为公开配对实验；
- 如果没有公开 MLA checkpoint，则可自行转换，用于 controlled experiment。

用途：

```text
既可用于小模型验证，也可作为中等规模验证。
```

重点：

> SmolLM2 是本项目最值得优先调研的小模型系列，因为它可能同时兼顾实验成本和论文说服力。

---

### 3.2 大模型候选

#### 3.2.1 LLaMA3-8B

候选模型：

```text
meta-llama/Meta-Llama-3-8B
meta-llama/Meta-Llama-3-8B-Instruct
```

特点：

- 现代 GQA/RoPE 模型；
- 与 TransMLA-LLaMA3-8B 可能形成公开 MHA/GQA-MLA 配对；
- 适合作为大模型主实验。

用途：

```text
用于 Step 1 / Step 2 / Step 3 的大模型验证。
```

---

#### 3.2.2 TransMLA-LLaMA3-8B

候选模型：

```text
fxmeng/TransMLA-llama3-8b-8k
fxmeng/TransMLA-llama3-8b-32k
```

特点：

- 外部已有 MLA 转换模型；
- 可以作为 Step 2 中的 existing MLA target；
- 能够避免“自己和自己融合”的质疑。

用途：

```text
作为已有 MLA target，与 LLaMA3-8B / LLaMA3-Instruct / 领域微调 LLaMA3 进行融合。
```

---

#### 3.2.3 LLaMA3 专业领域微调模型

候选类型：

```text
LLaMA3-8B-Code
LLaMA3-8B-Math
LLaMA3-8B-Medical
LLaMA3-8B-Domain-Specific
```

用途：

```text
用于 Step 3：两个专业领域 MHA/GQA 模型都转换成 MLA 后再合并。
```

推荐优先领域：

1. Code；
2. Math；
3. Medical / Finance / Legal 等领域可作为后续扩展。

---

## 4. Step 1: MHA/GQA 模型转换为 MLA 模型

### 4.1 实验目的

验证 MHA/GQA 模型能否转换为 MLA 格式，并保持尽可能好的性能和显著的 KV cache 压缩。

形式上：

\[
M^{MHA/GQA} \rightarrow M^{MLA}
\]

---

### 4.2 小模型验证

#### 4.2.1 GPT-2 / Pythia 无 RoPE conversion

模型：

```text
openai-community/gpt2
EleutherAI/pythia-160m
EleutherAI/pythia-410m
```

目标：

- 不处理 RoPE；
- 只验证 MHA KV 到 latent-KV 的转换；
- 构造 MLA-like attention。

方法：

原始 MHA：

\[
K = hW_K
\]

\[
V = hW_V
\]

转换为 latent KV：

\[
c^{KV} = hD^{KV}
\]

\[
K = c^{KV}U^K
\]

\[
V = c^{KV}U^V
\]

低秩分解：

\[
[W_K,W_V] \approx D^{KV}[U^K,U^V]
\]

需要比较：

1. Original MHA；
2. SVD-LatentKV；
3. different rank settings；
4. optional activation-aware decomposition。

评估指标：

- perplexity；
- reconstruction error；
- KV cache size；
- decode latency；
- tokens/s。

该实验回答：

> 最基础的 MHA → latent KV conversion 是否可行？

---

#### 4.2.2 SmolLM2 conversion，对比 MHA2MLA 效果

模型：

```text
SmolLM2 original MHA/GQA model
```

如果存在公开 MHA2MLA-SmolLM2 checkpoint，则加入：

```text
MHA2MLA-SmolLM2
```

目标：

- 在现代小模型上验证 MHA/GQA → MLA conversion；
- 对比已有 MHA2MLA 方法；
- 验证我们 conversion 或 merge-aware conversion 是否有优势。

需要比较：

1. Original SmolLM2；
2. MHA2MLA-SmolLM2，如果可用；
3. Our SVD conversion；
4. Our BKV / covariance-aware conversion；
5. Our reliability-aware conversion。

评估指标：

- perplexity；
- zero-shot benchmark；
- KV cache/token；
- inference speed；
- long-context setting，如果模型支持。

该实验回答：

> 在小型现代 LLM 上，我们的 MHA/GQA→MLA conversion 是否能达到或优于已有 MHA2MLA baseline？

---

### 4.3 大模型验证

模型：

```text
Meta-LLaMA-3-8B
Meta-LLaMA-3-8B-Instruct
```

目标：

- 将 LLaMA3-8B / LLaMA3-Instruct 转换为 MLA 格式；
- 对比 TransMLA / MHA2MLA 风格方法；
- 验证 conversion 在大模型上是否可行。

需要比较：

1. Original LLaMA3-8B；
2. Our converted MLA；
3. TransMLA-LLaMA3，如果配置可比；
4. optional MHA2MLA conversion baseline。

评估指标：

- perplexity；
- MMLU / ARC / HellaSwag；
- KV cache memory；
- decode latency；
- long-context evaluation。

---

## 5. Step 2: MHA 转换为 MLA 后，与已有 MLA 模型合并

### 5.1 实验目的

验证一个 MHA/GQA source 模型转换为 MLA-space 后，是否能与已有 MLA target 模型稳定融合。

形式上：

\[
M_{source}^{MHA/GQA} \rightarrow M_{source}^{MLA}
\]

\[
M_{source}^{MLA} + M_{target}^{MLA} \rightarrow M_{merged}^{MLA}
\]

这是本文最核心的实验之一。

---

### 5.2 小模型 / 中模型验证：SmolLM2

如果存在：

```text
SmolLM2 original
SmolLM2-MLA / MHA2MLA-SmolLM2
```

则进行：

```text
source = SmolLM2 original or fine-tuned SmolLM2 MHA/GQA
source_mla = convert(source)
target_mla = existing SmolLM2-MLA
merged = merge(source_mla, target_mla)
```

如果不存在公开 SmolLM2-MLA，则使用自构造 MLA target：

```text
target_mla = convert(SmolLM2 base) or baseline-converted SmolLM2
```

但需要在论文中说明该实验是 controlled setting。

需要比较：

1. Source MHA/GQA；
2. Converted source MLA；
3. Existing / baseline target MLA；
4. Naive MLA merge；
5. Latent-aligned merge；
6. RoPE-aware branch-wise merge；
7. Full reliability-aware merge。

评估指标：

- source task performance；
- target general performance；
- merged model performance；
- KV cache memory；
- decode latency；
- attention logit/entropy stability。

---

### 5.3 大模型验证：LLaMA3-8B + TransMLA-LLaMA3-8B

推荐设置：

```text
source MHA/GQA:
    Meta-LLaMA-3-8B-Instruct
    or domain-finetuned LLaMA3-8B

target MLA:
    fxmeng/TransMLA-llama3-8b-8k
    or fxmeng/TransMLA-llama3-8b-32k
```

流程：

```text
1. Convert source MHA/GQA to source-derived MLA.
2. Align source-derived MLA latent basis with target TransMLA latent basis.
3. Perform RoPE-aware branch-wise merge.
4. Apply reliability-aware layer-wise merge.
5. Evaluate merged MLA.
```

需要比较：

1. Source MHA/GQA；
2. Source converted MLA；
3. Target TransMLA；
4. Naive merge；
5. Convert-then-linear merge；
6. Latent-aligned merge；
7. Branch-wise merge；
8. Full method。

关键评估：

- source capability transfer；
- target retention；
- KV cache preservation；
- long-context behavior；
- generation quality。

该实验回答：

> 我们的方法是否能够把一个 MHA/GQA source 的能力注入到外部已有 MLA target 中？

---

## 6. Step 3: 两个 MHA 模型都转换为 MLA 后再合并

### 6.1 实验目的

验证两个不同 MHA/GQA source 模型经过 MLA conversion 后，能否在 MLA-space 中融合能力。

形式上：

\[
M_A^{MHA/GQA} \rightarrow M_A^{MLA}
\]

\[
M_B^{MHA/GQA} \rightarrow M_B^{MLA}
\]

\[
M_A^{MLA} + M_B^{MLA} \rightarrow M_{merged}^{MLA}
\]

该实验主要验证：

- MLA-space model merging 的普适性；
- 多领域能力融合；
- latent alignment 的必要性；
- branch-wise merging 的必要性。

---

### 6.2 小模型 / 中模型验证：SmolLM2

构造两个 source：

```text
SmolLM2-Code
SmolLM2-Math
```

或：

```text
SmolLM2-domain-A
SmolLM2-domain-B
```

流程：

```text
1. Fine-tune two SmolLM2 MHA/GQA models on different domains.
2. Convert both to MLA format.
3. Merge two converted MLA models.
4. Evaluate on both domains and general tasks.
```

需要比较：

1. Base SmolLM2；
2. Domain-A MHA；
3. Domain-B MHA；
4. Domain-A converted MLA；
5. Domain-B converted MLA；
6. Naive MLA merge；
7. Latent-aligned MLA merge；
8. Full method。

评估：

- Domain A benchmark；
- Domain B benchmark；
- general language modeling perplexity；
- forgetting；
- KV cache efficiency。

---

### 6.3 大模型验证：LLaMA3 微调模型

构造或选择两个 LLaMA3-8B 专业领域微调模型：

```text
LLaMA3-8B-Code
LLaMA3-8B-Math
```

或：

```text
LLaMA3-8B-Domain-A
LLaMA3-8B-Domain-B
```

流程：

```text
1. Convert Domain-A MHA/GQA model to Domain-A MLA.
2. Convert Domain-B MHA/GQA model to Domain-B MLA.
3. Align MLA latent spaces.
4. Merge NoPE/content branches.
5. Conservatively handle RoPE branches.
6. Apply reliability-aware layer-wise merge.
```

目标：

> 验证两个专业领域 MHA/GQA 模型转换成 MLA 后，是否可以融合成一个多能力 MLA 模型。

评估：

- Code benchmark：HumanEval / MBPP；
- Math benchmark：GSM8K / MATH；
- General benchmark：MMLU / ARC / HellaSwag；
- KV cache memory；
- decode latency；
- long-context benchmark。

---

## 7. 每个 Step 都要做小模型和大模型验证

最终实验矩阵如下：

| 实验步骤 | 小模型验证 | 大模型验证 |
|---|---|---|
| Step 1: MHA/GQA → MLA conversion | GPT-2 / Pythia / SmolLM2 | LLaMA3-8B |
| Step 2: Converted MLA + Existing MLA merge | SmolLM2 + existing/baseline MLA | LLaMA3-8B + TransMLA-LLaMA3-8B |
| Step 3: Converted MLA + Converted MLA merge | SmolLM2 domain-A + domain-B | LLaMA3 domain-A + domain-B |

这样可以保证：

- 小模型上完整验证所有步骤；
- 大模型上也完整验证所有步骤；
- 实验逻辑完整，而不是小模型只做 conversion、大模型只做 merging。

---

## 8. 方法组件消融实验

每个主要实验都应加入消融，以证明各个创新模块的必要性。

### 8.1 消融模块

需要比较：

1. **Naive merge**  
   直接线性合并 MLA 参数。

2. **Convert-then-merge**  
   先转换 source，再直接 merge，不做 latent alignment。

3. **+ Latent alignment**  
   加入 calibration-only Procrustes latent alignment。

4. **+ RoPE-aware branch-wise merge**  
   内容分支和 RoPE 分支分开处理。

5. **+ Reliability-aware layer-wise merge**  
   根据每层 conversion / alignment 误差决定 merge ratio。

6. **Full method**  
   完整框架。

---

### 8.2 关键 ablation 问题

需要回答：

- latent alignment 是否真的有效？
- RoPE branch 冻结是否比直接 merge 更稳？
- branch-wise merge 是否比全参数 merge 更好？
- reliability-aware layer-wise merge 是否减少性能崩坏？
- SVD / BKV / covariance-aware conversion 哪个更适合后续 merging？
- uniform rank 与 layer-wise rank 哪个更好？

---

## 9. 评估指标设计

### 9.1 Conversion 评估

用于 Step 1。

指标：

- perplexity；
- low-rank reconstruction error；
- activation reconstruction error；
- attention logit drift；
- KV cache size；
- decode latency；
- tokens/s。

---

### 9.2 Merging 评估

用于 Step 2 / Step 3。

指标：

1. **Source capability transfer**  
   merged model 是否继承 source 模型能力？

2. **Target retention**  
   merged model 是否保留 target MLA 能力？

3. **General ability**  
   merged model 是否保持通用能力？

4. **Forgetting**  
   是否遗忘原 target 或 source 的能力？

5. **Efficiency**  
   是否仍然保持 MLA cache efficiency？

---

### 9.3 领域能力评估

推荐任务：

#### Code

- HumanEval；
- MBPP；
- EvalPlus。

#### Math

- GSM8K；
- MATH；
- SVAMP。

#### General

- MMLU；
- ARC；
- HellaSwag；
- PIQA；
- WinoGrande。

#### Long-context

- Needle-in-a-Haystack；
- LongBench；
- long-context perplexity。

---

## 10. 推荐实验优先级

### Priority 0: 资源检查

首先确认以下模型是否存在、可下载、可加载：

1. SmolLM2 original；
2. 是否存在 MHA2MLA-SmolLM2 或 SmolLM2-MLA；
3. TransMLA-LLaMA3-8B；
4. LLaMA3-8B / LLaMA3-Instruct；
5. 可用的 LLaMA3 domain fine-tuned models。

---

### Priority 1: Step 1 小模型 conversion

先做：

```text
GPT-2 / Pythia → LatentKV / MLA-like
SmolLM2 → MLA
```

目标：

- 跑通 conversion；
- 得到基础 perplexity 和 cache 结果；
- 确定 rank 和 factorization 方法。

---

### Priority 2: Step 2 小模型 merging

如果有 SmolLM2-MLA target，优先做：

```text
SmolLM2 source converted MLA + SmolLM2 existing MLA target
```

如果没有，则做 controlled setting：

```text
SmolLM2 source converted MLA + SmolLM2 baseline-converted MLA target
```

---

### Priority 3: Step 3 小模型 domain merging

构造：

```text
SmolLM2-Code
SmolLM2-Math
```

转换后合并。

---

### Priority 4: LLaMA3 大模型 Step 1 / Step 2 / Step 3

依次做：

1. LLaMA3 → MLA conversion；
2. LLaMA3 source + TransMLA target merging；
3. LLaMA3 domain-A + domain-B converted MLA merging。

---

## 11. 论文实验章节建议组织

### 11.1 Experimental Setup

介绍：

- 模型；
- conversion 方法；
- merging 方法；
- calibration data；
- evaluation benchmarks；
- inference efficiency measurement。

---

### 11.2 Experiment 1: MHA/GQA-to-MLA Conversion

包括小模型和大模型：

- GPT-2 / Pythia；
- SmolLM2；
- LLaMA3-8B。

---

### 11.3 Experiment 2: MHA-to-Existing-MLA Merging

包括：

- SmolLM2 pair，如果存在；
- LLaMA3 + TransMLA。

---

### 11.4 Experiment 3: Converted-MLA-to-Converted-MLA Domain Merging

包括：

- SmolLM2 domain-A/domain-B；
- LLaMA3 domain-A/domain-B。

---

### 11.5 Ablation Study

包括：

- without latent alignment；
- without RoPE-aware branch-wise merging；
- without reliability-aware layer-wise merge；
- freeze RoPE vs merge RoPE；
- SVD vs BKV vs covariance-aware；
- global lambda vs layer-wise lambda。

---

### 11.6 Efficiency Analysis

报告：

- KV cache memory；
- decode latency；
- tokens/s；
- max batch size；
- long-context memory。

---

### 11.7 Failure Analysis

分析失败情况：

- 直接 merge RoPE 导致 long-context 下降；
- 无 latent alignment 导致性能崩；
- 低秩误差大的层强行 merge 导致 degradation；
- source 与 target 架构差距太大时 merge 不稳定。

---

## 12. 最终实验路线图

完整路线可以总结为：

```text
Stage A: Small Models
    Step 1: GPT-2/Pythia/SmolLM2 MHA→MLA conversion
    Step 2: SmolLM2 converted MLA + SmolLM2 MLA target merge
    Step 3: SmolLM2 domain-A converted MLA + domain-B converted MLA merge

Stage B: Large Models
    Step 1: LLaMA3-8B MHA/GQA→MLA conversion
    Step 2: LLaMA3 source converted MLA + TransMLA-LLaMA3 target merge
    Step 3: LLaMA3 domain-A converted MLA + domain-B converted MLA merge

Stage C: Ablation and Analysis
    latent alignment
    RoPE-aware branch-wise merging
    reliability-aware layer-wise merging
    efficiency preservation
    failure cases
```

---

## 13. 最终总结

本实验规划的关键是：

> 小模型和大模型都要完整验证 Step 1 / Step 2 / Step 3，而不是小模型只做 conversion、大模型只做 merging。

最终实验应证明：

1. MHA/GQA 可以稳定转换为 MLA；
2. 转换后的 MLA 可以与已有 MLA target 融合；
3. 两个 MHA/GQA 专业模型转换为 MLA 后也可以融合；
4. latent alignment、RoPE-aware branch-wise merging、reliability-aware layer-wise merging 都有实际贡献；
5. merged model 不仅能力上有效，而且仍保持 MLA 的 KV cache 和推理效率优势。
