# CPU 预取第二阶段结果（2026-11-19）

## 分支与环境

- 分支：`prefetch_phase2_1118`
- 起点：`prefetch_cpu@344644a`
- 容器：`moe-llama-dev`，镜像 `moe-llama-dev:cuda12.9`
- 模型：Qwen3-30B-A3B BF16
- SSD pack：每个专家 9,441,280 B
- 专家缓存：8128 MiB，P2 零复制
- 测试程序：`/ssd/test/prefetch-phase2-20261118/build/bin/llama-moe-m0`

最终代码、验证脚本和本报告由 `prefetch_phase2_1118` 合入并推送到 `prefetch_cpu`。

## 最终实现

最终保留三个改动：

1. Prefill 允许 4 个低优先级预取读并发执行，Decode 恢复为 1 个，需求读始终使用高优先级队列。
2. Prefill 使用循环 next-use 淘汰。对当前层 `L`，缓存层 `E` 的预计下次使用距离为 `(E - L + 48) % 48`；距离 0 表示当前层已经执行，下一次使用在下一个 prompt chunk，因此按距离 48 处理。优先淘汰距离最远的层，在同一层内使用 LRU。
3. Prefill 结束时，把最后一个 prompt token 在全部 48 层实际选择的专家作为 Decode 第 0 token 的交接集合。交接只保护已经驻留的专家，不读取额外权重。

Decode 阶段不使用循环淘汰，继续使用原 LRU 和 CPU L+4 预测，从而保持原有 token 间局部性。

推荐配置为 `scripts/cpu_phase2_prefetch_recommended.json`。

## 候选淘汰过程

### 语义 HEAD/TAIL 分段

候选将 gate+up 作为约 6 MiB HEAD，down 作为约 3 MiB TAIL。预测只读 HEAD，实际路由出现后补读 TAIL。

该方案把 Prefill late 明显降低，但相对完整预取：

- SSD 字节只减少约 0.44%；
- packed read 次数增加约 21%；
- TTFT 增加约 3.1%；
- Decode TPOT 增加约 2.6%；
- 输出吞吐下降约 2.8%。

原因是当前预测未使用率很低，大部分 HEAD 随后都要补读 TAIL。额外 `pread` 和任务调度成本超过了错误预测节省的字节。该实现已从最终代码删除。

### 固定分层配额

分别测试每层保留 8、12、16 个专家。单轮 TTFT 改善约 0.9% 到 1.1%，但固定配额没有利用层执行顺序，收益明显低于循环 next-use。该实现也已删除。

## 正式短请求结果

使用 4 条固定请求，随机运行顺序，三轮共 12 个请求。基线 `p2_full` 为 CPU L+4 完整专家预取、Prefill 4 路 I/O、32 层交接；优化项 `p2_cyclic_h48` 只增加循环 next-use 和 48 层交接。

| 指标 | p2_full | p2_cyclic_h48 | 变化 |
|---|---:|---:|---:|
| TTFT mean | 6226.29 ms | 5737.28 ms | -7.85% |
| TTFT P99 | 9449.92 ms | 8377.93 ms | -11.34% |
| Prefill 吞吐 | 21.08 tok/s | 22.88 tok/s | +8.52% |
| Decode TPOT | 211.04 ms | 210.40 ms | -0.31% |
| Decode P99 | 648.13 ms | 644.84 ms | -0.51% |
| Decode 吞吐 | 4.738 tok/s | 4.753 tok/s | +0.31% |
| 输出吞吐 | 2.316 tok/s | 2.420 tok/s | +4.49% |
| 首个 Decode token | 642.16 ms | 639.28 ms | -0.45% |

统计计数的相对变化：

| 计数 | 变化 |
|---|---:|
| SSD cache misses | -6.28% |
| SSD 读取字节 | -6.28% |
| SSD I/O 累计时间 | -6.90% |
| 缓存淘汰 | -6.92% |
| Prefill demand wait | -10.53% |

收益来自缓存命中，而不是发出更多预取。循环策略使缓存保留即将在后续层或下一 prompt chunk 使用的专家，减少重复 SSD 读取。

## 长 prompt 验证

使用既有 952-token 单请求：

| 指标 | p2_full | p2_cyclic_h48 | 变化 |
|---|---:|---:|---:|
| TTFT | 32906.39 ms | 30299.21 ms | -7.92% |
| Prefill 吞吐 | 28.93 tok/s | 31.42 tok/s | +8.60% |
| Decode TPOT | 191.30 ms | 195.01 ms | +1.94% |
| Decode P99 | 631.54 ms | 638.43 ms | +1.09% |
| 输出吞吐 | 0.824 tok/s | 0.880 tok/s | +6.86% |

长 prompt 只有一个请求，Decode 变化不能视为稳定结论；TTFT 和 Prefill 改善与短请求正式实验一致。

## 扩展数据集验证

测试集统一存放在主机 `/home/cuichengshang/moe_ssd/datasets/`，容器路径为 `/ssd/datasets/`。原始数据、冻结序列和扩展数据源分别位于 `raw/`、`frozen/` 和 `source/`。原 `/ssd/test/m0/datasets/` 路径保留兼容符号链接。

新增数据只通过国内镜像下载：MT-Bench 使用 `ghfast.top`，LongBench 使用 `hf-mirror.com`。`/ssd/datasets/manifest.json` 记录镜像地址、文件大小和 SHA-256。LongBench 压缩包为 113,932,529 B，SHA-256 为 `cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64`，与数据仓库的 LFS 哈希一致。

扩展回放包含 22 条请求：

- 本地 SQuAD、MBPP、GSM8K、CNN/DailyMail 共 12 条，每域 3 条；
- MT-Bench 多轮对话 6 条，覆盖推理、数学和代码；
- LongBench 4 条，覆盖 Qasper、QMSum、GovReport 和 RepoBench-P，prompt 约 1024 token；
- 每条固定回放 16 个 continuation token。

两种策略各运行一轮。该实验用于扩大负载覆盖，不替代前面的三轮短请求正式实验。

| 分组 | 请求数 | TTFT full | TTFT cyclic+h48 | TTFT 变化 | Prefill full | Prefill cyclic+h48 | Prefill 变化 | Decode P99 变化 | 输出吞吐变化 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 全部 | 22 | 13274.04 ms | 12087.53 ms | -8.94% | 24.58 tok/s | 26.99 tok/s | +9.82% | -0.31% | +7.65% |
| 本地四域 | 12 | 6363.70 ms | 5813.69 ms | -8.64% | 22.04 tok/s | 24.12 tok/s | +9.46% | -1.11% | +6.33% |
| QA | 3 | 8257.97 ms | 7357.27 ms | -10.91% | 22.44 tok/s | 25.19 tok/s | +12.24% | +1.60% | +8.54% |
| 代码 | 3 | 2804.98 ms | 2793.15 ms | -0.42% | 14.38 tok/s | 14.44 tok/s | +0.42% | -2.28% | +0.76% |
| 数学 | 3 | 4998.14 ms | 4756.53 ms | -4.83% | 15.87 tok/s | 16.68 tok/s | +5.08% | +0.73% | +3.24% |
| 摘要 | 3 | 9393.71 ms | 8347.80 ms | -11.13% | 27.25 tok/s | 30.67 tok/s | +12.53% | -0.85% | +9.47% |
| MT-Bench | 6 | 11181.27 ms | 10158.47 ms | -9.15% | 20.85 tok/s | 22.95 tok/s | +10.07% | +0.81% | +7.03% |
| LongBench | 4 | 37144.23 ms | 33802.62 ms | -9.00% | 27.57 tok/s | 30.29 tok/s | +9.89% | -1.48% | +8.96% |

表中负的延迟变化和正的吞吐变化表示改善。分组样本少于 100 时，P99 等于该组观测到的最大值，只用于发现退化。

全部 22 条合并后，循环策略使 SSD 读取量减少 8.60%，SSD I/O 累计时间减少 8.94%，缓存淘汰减少 9.13%，Prefill demand wait 减少 10.76%。这与 TTFT 和 Prefill 改善幅度一致，说明收益仍来自减少错误保留和重复读取。Decode TPOT 变化为 +0.10%，基本持平。

短代码请求只有约 0.42% 改善，原因是 prompt 太短，缓存还没有形成足够多的跨 chunk 重用。摘要、多轮和长上下文均有约 9% 到 12.5% 的 Prefill 收益，说明循环 next-use 对持续 Prefill 更有效。MT-Bench Decode TPOT 退化 1.52%、Decode P99 退化 0.81%，LongBench Decode TPOT 退化 0.49% 但 Decode P99 改善 1.48%；两组端到端吞吐仍提升 7.03% 和 8.96%，需要更多轮次判断 Decode 波动是否稳定。

两种 P2 模式的 22 条 greedy token 全部一致。零复制、无 payload copy、无 zero-copy fallback、每层一次预测、后台任务清空、handoff 完整释放等运行时不变量全部通过，循环淘汰计数非零。

## 正确性

最终最小实现重新构建后，对 4 条请求保存完整 FP32 logits。`none_b64` 和 `p2_cyclic_h48` 的所有 logits 文件逐元素一致，最大绝对误差为 0；零复制生效，没有 payload copy 或 zero-copy fallback。

## 结果位置

- 正式性能：`results/prefetch-phase2-20261118/experiments/final-timing-v1/report.json`
- 最终正确性：`results/prefetch-phase2-20261118/experiments/minimal-correctness-v1/report.json`
- 长 prompt：`results/prefetch-phase2-20261118/experiments/long-v1/report.json`
- 扩展原始报告：`results/prefetch-phase2-20261118/experiments/datasets-expanded-v1/report.json`
- 扩展分组报告：`results/prefetch-phase2-20261118/dataset-analysis-v1/grouped-report.json`
- 扩展 CSV：`results/prefetch-phase2-20261118/dataset-analysis-v1/grouped-summary.csv`
- 语义分段对比：`results/prefetch-phase2-20261118/experiments/timing-v1/report.json`
- 候选筛选：`results/prefetch-phase2-20261118/experiments/cache-screen-v1/report.json` 和 `cyclic-screen-v1/report.json`

## 局限与下一步

扩展实验增加了自然 prompt、任务类型和长度覆盖，但每种模式只运行一轮；分组 P99 仍属于探索性指标。下一步应对 22 条扩展序列进行至少三轮交错测试，然后在循环 next-use 上加入专家级重用概率，使层间距离决定大方向、历史命中决定同一层内的淘汰顺序。
