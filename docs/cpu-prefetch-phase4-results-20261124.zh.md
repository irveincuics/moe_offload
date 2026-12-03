# CPU预取第四阶段测试结果（2026-11-24）

## 最终方案

在第三阶段的“Prefill提前4层、Decode提前3层”上，将Decode预取槽位从4调到6。每层最多预取2个专家，3层预测窗口最多需要6个槽位；原来的4槽位会在预测正确时仍因预算不足跳过提交。

最终配置保持不变的部分：

- Prefill：提前4层、16个候选、64槽位、4路预取I/O、循环next-use淘汰；
- Decode：提前3层、每层最多2个候选、单路预取I/O、LRU淘汰；
- Prefill/Decode交接：保护48层最后一个prompt token的已加载专家；
- 总专家缓存仍为8128 MiB，6槽位只调整投机预取预算，不扩大缓存池。

## 三轮固定请求结果

4条固定请求，每种策略随机交错3轮。对照组为同一套4/3层策略，仅Decode槽位为4。

| 指标 | 4槽位 | 6槽位 | 变化 |
|---|---:|---:|---:|
| TTFT mean | 5642.54 ms | 5664.35 ms | +0.39% |
| TTFT P99 | 8262.06 ms | 8262.55 ms | +0.01% |
| Prefill吞吐 | 23.26 tok/s | 23.17 tok/s | -0.39% |
| Decode TPOT | 204.34 ms | 199.87 ms | -2.19% |
| Decode P99 | 630.29 ms | 620.81 ms | -1.50% |
| 首个Decode token | 630.73 ms | 621.91 ms | -1.40% |
| 前8个Decode token | 245.41 ms | 241.05 ms | -1.78% |
| 整体输出吞吐 | 2.476 tok/s | 2.498 tok/s | +0.87% |

机制计数：槽位不足导致的跳过下降93.86%，Decode预取等待下降3.93%；SSD读取增加0.15%，累计I/O时间下降0.42%，峰值缓存不变。

## 22条扩展请求

| 指标 | 4槽位 | 6槽位 | 变化 |
|---|---:|---:|---:|
| TTFT mean | 11960.89 ms | 11981.08 ms | +0.17% |
| TTFT P99 | 35213.47 ms | 35230.57 ms | +0.05% |
| Prefill吞吐 | 27.28 tok/s | 27.23 tok/s | -0.17% |
| Decode TPOT | 224.56 ms | 218.12 ms | -2.87% |
| Decode P99 | 652.68 ms | 637.86 ms | -2.27% |
| 首个Decode token | 636.14 ms | 624.92 ms | -1.76% |
| 前8个Decode token | 252.57 ms | 246.38 ms | -2.45% |
| 整体输出吞吐 | 1.032 tok/s | 1.037 tok/s | +0.49% |

扩展集的Decode等待下降5.10%，SSD读取只增加0.057%。说明收益来自减少正确预测被槽位预算拒绝，而不是增加SSD并发或扩大缓存。

## 被否定的候选

- Decode独立置信度阈值：完全放开阈值在22条请求上仅改善0.14% TPOT，P99增加0.53%，并增加无用预取；已移除。
- 选择性交接缓存：每层只保护4或6个专家会使首Decode延迟增加4.6%或3.2%；已移除。
- Decode层距离淘汰：只利用层顺序、忽略专家热度，TPOT增加17.3%；已移除。
- 上一token同层路径固定加权：0.025至0.5均未超过隐藏状态模型；已移除。
- 每层预取1或3个专家：1个覆盖不足；3个受槽位限制，实际提交只增加35次，收益不稳定；保持2个。

## 正确性与结果位置

- 4条请求完整FP32 logits与无预取基线逐元素一致；
- 零复制、无payload copy、无fallback、预测任务清空、交接释放和循环缓存检查全部通过；
- 推荐配置已更新为 `scripts/cpu_phase2_prefetch_recommended.json`。

结果目录：

- 三轮确认：`/home/cuichengshang/moe_offload/results/prefetch-slots-20261124/decode-slots-confirm-v1/`
- 22条扩展：`/home/cuichengshang/moe_offload/results/prefetch-slots-20261124/decode-slots-expanded-v1/`
- 正确性：`/home/cuichengshang/moe_offload/results/prefetch-slots-20261124/decode-slots-correctness-v1/`
- 槽位筛选：`/home/cuichengshang/moe_offload/results/prefetch-slots-20261124/decode-slots-screen-v1/`
