# DraftModel 深层专家预取方案

分支：`prefetch_draftmodel_1130`

## 方案

该方案训练的是轻量级专家路由 DraftModel，不生成草稿 token。主模型在 Decode 的第 `l` 层得到 2048 维隐藏状态后，CPU 上的低秩模型预测第 `l+6` 层最可能使用的专家：

```text
normalize(h_l) -> Linear(2048, 32) -> Linear(32, 128) -> Top-2 experts at layer l+6
```

每个源层有独立参数。模型只发出异步 SSD 预取请求，目标层仍执行原始路由器并选择真实专家，因此不会改变模型计算结果。Prefill 沿用距离 4 的原始路由预测，DraftModel 只用于单 token Decode。

Decode 使用 12 个循环预取槽位，对应 `2 x 6` 的在途层窗口；专家缓存总预算仍为 8192 MiB，扣除 64 MiB 预测器保留区后专家容量不变。`b_margin=0.15` 会拒绝低置信度专家，降低错误预取的 SSD 流量。

## 训练

训练数据来自 22 条去重请求，覆盖 QA、代码、数学、长文本、对话和摘要，共采集 325 个 Decode 位置。每个位置保存：

- 当前层 `ffn_norm` 隐藏状态；
- 目标层最终 `ffn_moe_topk` 的 8 个真实专家 ID；
- 原始路由 logits，仅用于诊断。

18 条请求用于训练，4 条交错留出验证，避免同一请求轨迹同时进入训练集和验证集。训练器先求带 L2 正则的多标签岭回归，再保留前 32 个奇异方向，导出 12,413,220 字节的独立二进制模型。运行时不依赖 Python 或 NumPy。

距离 6 的留出集 Top-2 精度为 72.62%。加入 0.15 门限后，平均每层预取 1.85 个专家，精度提高到 75.90%。距离 8 的精度为 72.38%，但端到端延迟弱于距离 6。

训练入口：`scripts/train_cpu_draft_model.py`。最终模型位于：

```text
/ssd/test/prefetch-draftmodel-20261130/models/draft-route-d6-r32-l10.bin
```

## 端到端结果

确认实验使用相同 8128 MiB 专家缓存、相同 Prefill 策略和相同每层预取上限，重复两轮后取两轮均值。

| 指标 | 现有距离 3 | DraftModel 距离 6 | DraftModel 变化 |
|---|---:|---:|---:|
| TTFT 均值 | 5856.71 ms | 5835.28 ms | -0.37% |
| Decode TPOT | 204.05 ms | 210.35 ms | +3.09% |
| Decode P99 | 635.16 ms | 622.68 ms | -1.96% |
| 首个 Decode | 634.79 ms | 624.57 ms | -1.61% |
| 首 8 token 均值 | 246.29 ms | 234.77 ms | -4.68% |
| 输出吞吐 | 2.430 tok/s | 2.399 tok/s | -1.27% |

DraftModel 相对同为距离 6 的直接深层预测，把单轮 TPOT 从 210.11 ms 降到 205.48 ms，P99 从 630.46 ms 降到 618.13 ms，说明训练模型确实改善了远层预测。与成熟的距离 3 策略相比，它稳定改善首批 token 和 P99，但平均 TPOT 尚未占优。

4 条正确性请求的逐步 logits 与无预取基线全部完全一致。运行时检查也确认预测任务全部回收、循环缓存生效、零拷贝无回退。

## 使用

实验配置为 `scripts/cpu_draft_prefetch_experimental.json`。可直接在现有容器中运行：

```bash
/ssd/test/prefetch-phase2-20261118/build/bin/llama-moe-m0 \
  /workspace/results/prefetch-phase2-20261118/worktree/scripts/cpu_draft_prefetch_experimental.json
```

完整摘要为 `results/draftmodel-20261130-summary.json`，原始报告位于 `/home/cuichengshang/moe_offload/results/prefetch-draftmodel-20261130/`。

## 当前结论

该实现证明训练路由模型能够把有效预测范围从 3 层扩展到 6 层，并改善深层方案自身的 TPOT、P99 和首批 token 延迟。当前推荐将它保留为尾延迟优先实验模式；默认吞吐模式仍使用距离 3。下一步的主要空间是扩大训练轨迹并按层校准门限，减少目前约 24% 的已完成但未使用预取。
