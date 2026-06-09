# Model Merging Project Workspace

本目录用于 MHA/GQA ↔ MLA conversion 与 model merging 实验。

## Directory Layout

```text
model_merging/
  project/          # 实验代码、脚本、notebooks、配置
  model/            # 下载的模型权重、本地 checkpoints
  docs/
    markdown/       # 研究笔记、实验规划、方法设计 Markdown
    html/           # 可视化 HTML 页面
    assets/         # 后续图片、图表、截图等资源
```

## Markdown Documents

- [`docs/markdown/LAMA_MHA_MLA_model_merging_method.md`](docs/markdown/LAMA_MHA_MLA_model_merging_method.md)
- [`docs/markdown/MHA_MLA_experiment_plan_final.md`](docs/markdown/MHA_MLA_experiment_plan_final.md)
- [`docs/markdown/MHA_MLA_model_merging_problem_checklist.md`](docs/markdown/MHA_MLA_model_merging_problem_checklist.md)
- [`docs/markdown/MHA_to_MLA_merging_paper_positioning_and_contributions.md`](docs/markdown/MHA_to_MLA_merging_paper_positioning_and_contributions.md)
- [`docs/markdown/MLA_rope_nope_kv_cache_principles.md`](docs/markdown/MLA_rope_nope_kv_cache_principles.md)
- [`docs/markdown/RoPE_aware_MHA_MLA_model_merging_design.md`](docs/markdown/RoPE_aware_MHA_MLA_model_merging_design.md)

## HTML Visualizations

- [`docs/html/mha_mla_merging_visual_solution_map.html`](docs/html/mha_mla_merging_visual_solution_map.html)
- [`docs/html/mha_mla_related_work_and_innovation_visual.html`](docs/html/mha_mla_related_work_and_innovation_visual.html)

## Notes

- 模型权重建议统一下载到 `model/`。
- 实验代码建议统一放到 `project/`。
- 新增研究文档放到 `docs/markdown/`，新增网页可视化放到 `docs/html/`。
