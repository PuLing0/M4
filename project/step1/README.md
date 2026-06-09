# Step1 - GPT-2 naive SVD KV factorization

This folder implements `docs/steps/Step1_GPT2_naive_SVD_KV_factorization.md`.

It only converts GPT-2 K/V projections:

```text
[W_K, W_V] ~= D_kv [U_k, U_v]
```

It does not modify Q, RoPE, NoPE, MLA merging, or latent-cache inference.

## Run

```bash
cd /Users/sijuzheng/research/project/model_merging

python project/step1/step1_gpt2_naive_svd_kv.py --ranks 128
```

Multiple ranks:

```bash
python project/step1/step1_gpt2_naive_svd_kv.py --ranks 64,128,192,256,384,512,768
```

Default input:

```text
model/gpt2
```

Default output:

```text
project/step1/outputs/gpt2_svd_rank{r}/
```

Each rank output contains:

```text
layer_00.pt
...
layer_11.pt
reconstruction_errors.json
summary.json
```

Each layer file stores:

```text
D_kv: [768, r]
U_k:  [r, 768]
U_v:  [r, 768]
b_k:  [768]
b_v:  [768]
err_kv, err_k, err_v
```
