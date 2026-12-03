# CPU预取第三阶段测试结果（2026-11-24）

## 结论

在第二阶段最优策略上，将固定提前4层改为：

- Prefill提前4层，保持已有循环next-use淘汰、4路预取I/O和48层交接；
- Decode提前3层，仍使用LRU和单路预取I/O；
- 两个阶段继续使用同一个CPU隐藏状态预测器，不改变模型路由和专家计算。

该策略在正式三轮测试中主要改善Decode，TTFT没有退化；在22条扩展请求中保持相同趋势。推荐配置已更新为 `scripts/cpu_phase2_prefetch_recommended.json`。

## 候选一：同层专家历史热度

候选在循环层距离相同时，用最近Prefill分块的专家激活EMA替代LRU。三轮结果相对原循环策略：

- TTFT下降0.36%；
- Prefill吞吐提升0.36%；
- SSD读取量下降0.40%；
- Prefill需求等待下降0.28%。

收益过小，最终代码已移除该候选。

## 候选二：预取距离筛选

单轮筛选提前3、4、5、6层。提前5层和6层均退化；提前3层的Prefill与4层接近，但Decode更快。因此进一步实现Prefill 4层、Decode 3层的分阶段距离。

## 正式三轮结果

4条固定请求，随机交错顺序，每种策略3轮。`4/4`为第二阶段最优策略，`4/3`为本次分阶段策略。

| 指标 | 4/4层 | Prefill 4 / Decode 3 | 变化 |
|---|---:|---:|---:|
| TTFT mean | 5703.93 ms | 5652.58 ms | -0.90% |
| TTFT P99 | 8271.27 ms | 8269.29 ms | -0.02% |
| Prefill吞吐 | 23.01 tok/s | 23.22 tok/s | +0.91% |
| Decode TPOT | 212.27 ms | 205.35 ms | -3.26% |
| Decode P99 | 642.31 ms | 638.24 ms | -0.63% |
| 首个Decode token | 644.45 ms | 635.59 ms | -1.37% |
| 整体输出吞吐 | 2.417 tok/s | 2.468 tok/s | +2.11% |

运行计数变化：

- Decode预取等待下降5.10%；
- Decode无效预取下降12.77%；
- SSD累计I/O时间下降1.89%；
- SSD读取量下降0.13%；
- Prefill需求等待增加0.62%，属于小幅波动。

## 22条扩展请求

覆盖本地QA、代码、数学、摘要、MT-Bench多轮和LongBench长上下文，每种策略一轮。

| 指标 | 4/4层 | Prefill 4 / Decode 3 | 变化 |
|---|---:|---:|---:|
| TTFT mean | 11972.25 ms | 11986.00 ms | +0.11% |
| TTFT P99 | 35302.60 ms | 35317.33 ms | +0.04% |
| Prefill吞吐 | 27.25 tok/s | 27.22 tok/s | -0.11% |
| Decode TPOT | 232.26 ms | 226.47 ms | -2.49% |
| Decode P99 | 655.44 ms | 652.42 ms | -0.46% |
| 首个Decode token | 641.57 ms | 634.87 ms | -1.05% |
| 整体输出吞吐 | 1.024 tok/s | 1.029 tok/s | +0.47% |

扩展请求中Decode预取等待下降4.83%，无效预取下降14.26%。TTFT和Prefill变化小于0.12%，视为基本持平。

## 正确性与结果位置

- 4条请求完整FP32 logits与无预取基线逐元素一致；
- 22条扩展请求的greedy token全部一致；
- 零复制、无payload copy、无fallback、预测任务清空、交接释放和循环淘汰检查全部通过。

结果目录：

- 正确性：`/home/cuichengshang/moe_offload/results/prefetch-reuse-20261124/pd43-correctness-v1/`
- 清理后正确性回归：`/home/cuichengshang/moe_offload/results/prefetch-reuse-20261124/pd43-clean-correctness-v1/`
- 正式三轮：`/home/cuichengshang/moe_offload/results/prefetch-reuse-20261124/pd43-timing-v1/`
- 22条扩展：`/home/cuichengshang/moe_offload/results/prefetch-reuse-20261124/expanded-v1/`
- 距离筛选：`/home/cuichengshang/moe_offload/results/prefetch-reuse-20261124/distance-screen-v1/`
- 历史热度候选：`/home/cuichengshang/moe_offload/results/prefetch-reuse-20261124/timing-v1/`
