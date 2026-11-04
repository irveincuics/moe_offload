# Prefill 优化与 Prefill/Decode 缓存交接实验

基线为 `prefetch_cpu@36f6048`，复用 `moe-llama-dev`、Qwen3-30B-A3B BF16、SSD packed experts 与 P2 零复制路径。本文的实验开关默认关闭，基线配置仍可复现。预测模型仍为 CPU 隐藏状态对未来 router 的投影，提前 4 层。

## 两个独立改动

### Prefill 提交时机

设置 `cpu_prefill_early_poll=true` 后，在当前层需求专家的 SSD I/O 完成、GPU 专家指针绑定后，调度线程再次非阻塞收取 CPU 预测结果并提交预取。这利用当前需求 I/O 的等待窗口，使已完成的预测无需一直等到下一次隐藏状态回调或需求获取。

CPU 线程仍只计算分数，缓存操作仍在调度线程。预取只回收可安全复用的缓存；当前绑定给 GPU 的专家继续由既有生命周期保护。没有增加 GPU 同步、后台缓存修改线程或忙轮询。

`moe_prefetch_phase.early_issued` 记录从这个新增提交点发出的专家数量，不等同于相对基线新增的读取数量。用 TTFT、Prefill 等待时间、ready/late 和总 SSD 读取量判断效果。

### 有限缓存交接

设置 `cpu_handoff_layers=8` 后，在最后一个 Prefill 分块中，保留最后一个 prompt token 在前 8 层实际选择的 Top-8 专家。共 64 条 packed expert 记录，约 576 MiB，属于既有 8128 MiB 专家池内部占用，不另建一套缓存，也不触发额外预加载。

这些专家在后续 Prefill 层期间暂时不参加 LRU 淘汰。首轮 Decode 到达对应层时，按实际路由统计命中与未使用，并解除该层保护；命中项正常刷新 LRU，未命中项恢复可淘汰状态。不跨多个 Decode token 锁定，也不使用未来 continuation 来生成提示。

最后 prompt token 的路由与首个 Decode 输入 token 的路由相关性只是待验证的假设。保留这些专家会挤占其他 Prefill 缓存项，必须同时检查 TTFT 和物理读取量；不能仅报告首个 Decode 变快。

`ggml_backend_moe_prefetch_step` 清除上一批次的 final-prefill 标记；调用方随后通过 `ggml_backend_moe_prefetch_final_prefill` 标记最后一个 prompt microbatch。实验 runner 的 `n_batch=n_ubatch`，每次调用就是一个分块。其他接入方必须在实际 microbatch 边界设置该标记。

## 配置与指标

在原有 CPU 配置上增加：

```json
{
  "cpu_prefill_early_poll": true,
  "cpu_handoff_layers": 8
}
```

四组消融：`cpu` 为原实现；`cpu_early` 仅改变 Prefill 提交时机；`cpu_handoff` 仅保留交接专家；`cpu_joint` 同时启用两者。所有组的 batch=32、距离=4、Prefill 提交数/槽位=16/64、Decode=2/4、专家池=8128 MiB 相同。

扩展组 `cpu_handoff32` 将保护范围扩大到前 32 层，即 256 个专家，约 2305 MiB，仍占用同一个专家池。后缀 `_b64` 将 Prefill 分块改为 64 token，Decode 仍逐 token 执行。`cpu_b64` 不启用交接，专门用于分离分块与缓存策略的贡献；`cpu_handoff32_b64` 组合二者，提前轮询保持关闭。

- TTFT 包含整个 Prefill 和首个输出选择，不包含模型加载。
- 首个 Decode 间隔是输出第一个 token 到输出第二个 token 的时间；交接直接作用于此，不能把它叫 TTFT。
- 同时报告前 8 个 Decode 间隔均值、全程 TPOT、Decode P99、生成吞吐和进程峰值 RSS。
- 新增 Prefill `wait_us` 统计需求等待，`handoff_pinned/hits/unused/remaining` 检查交接是否生效并及时解除。
- 同 batch 正确性运行将完整 logits 与无预取逐字节比较；正式计时关闭 logits 写盘，固定 continuation replay，并比较实际 greedy token。
- 四个独立短请求、重复执行只能作为探索性结果，TTFT P99 近似样本最大值，不能作为服务级 P99 结论。

## 复现

```bash
docker exec moe-llama-dev cmake --build /ssd/test/prefetch-cpu/build -j4 --target llama-moe-m0
docker exec moe-llama-dev python3 /workspace/results/prefetch-cpu/worktree/scripts/cpu_hidden_prefetch_bench.py correctness --root /ssd/test/prefetch-cpu-phase-20261103 --work /workspace/results/prefetch-cpu-phase-20261103 --series reproduce --modes none cpu cpu_early cpu_handoff cpu_joint
docker exec moe-llama-dev python3 /workspace/results/prefetch-cpu/worktree/scripts/cpu_hidden_prefetch_bench.py timing --root /ssd/test/prefetch-cpu-phase-20261103 --work /workspace/results/prefetch-cpu-phase-20261103 --series reproduce --modes cpu cpu_early cpu_handoff cpu_joint --rounds 3
```

使用新的 series 名避免覆盖。脚本记录 binary 和共享库 SHA256、配置、原始请求指标、缓存日志及正确性检查。

## 结果

第一轮随机顺序消融如下。所有值来自关闭 logits 写盘的运行；这些单轮小差异不能解释为统计显著改善。

| 方案 | TTFT 均值 ms | 首个 Decode ms | TPOT ms | Decode P99 ms | 生成 token/s |
|---|---:|---:|---:|---:|---:|
| 原 CPU，分块 32 | 9491.48 | 652.12 | 209.96 | 646.58 | 1.816 |
| 提前轮询 | 9482.63 | 647.99 | 208.26 | 641.67 | 1.823 |
| 交接前 8 层 | 9480.04 | 647.35 | 209.39 | 642.83 | 1.820 |
| 提前轮询 + 交接前 8 层 | 9499.02 | 653.23 | 210.24 | 647.55 | 1.815 |
| 交接前 32 层 | 9551.02 | 634.66 | 210.31 | 636.80 | 1.808 |
| 分块 64，无交接 | 6599.39 | 700.78 | 213.01 | 720.54 | 2.235 |
| 分块 64 + 交接前 32 层 | 6570.14 | 636.68 | 207.83 | 634.90 | 2.266 |

提前轮询虽然确实改变提交位置，但没有明显缩短 TTFT。交接前 8 层的实际复用为 83/256，覆盖有限。扩大到前 32 层改善首个 Decode，但在原分块下没有改善端到端吞吐。分块 64 显著减少 Prefill 的重复需求，却使首个 Decode 变慢；再加交接后抵消了这部分退化。因此后续重复验证原 CPU、分块 64、分块 64 + 前 32 层交接三组。

同样四个 prompt，分块 32/64 的 Prefill 专家需求分别为 42796/28916 次。分块收益来自同一专家权重服务更多 token，不能归为预测模型创新或 CPU 相对 GPU 的收益。

## 三轮确认结果

实验于 2026-11-03 至 2026-11-04 进行。每组 4 个独立请求重复 3 轮，合计 12 次请求、327 个输出 token、315 个 Decode 间隔。P99 从合并后的间隔重新计算，不平均各轮 P99。九组正确性配置、十三组性能运行均使用同一个 binary 和同一套共享库，SHA256 已记录。

| 指标 | 原 CPU，分块 32 | 分块 64 | 分块 64 + 前 32 层交接 |
|---|---:|---:|---:|
| TTFT 均值 ms | 9497.54 | 6582.38 | 6561.83 |
| TTFT P99 ms | 15453.11 | 10154.23 | 10143.88 |
| Prefill 输入 token/s | 13.820 | 19.940 | 20.002 |
| 首个 Decode 间隔 ms | 655.50 | 699.78 | 639.57 |
| 前 8 个 Decode 间隔均值 ms | 254.03 | 261.68 | 251.51 |
| 全程 Decode TPOT ms | 211.01 | 212.43 | 208.14 |
| Decode 间隔 P99 ms | 646.58 | 721.57 | 643.11 |
| Decode 输出 token/s | 4.739 | 4.707 | 4.804 |
| 端到端生成 token/s | 1.812 | 2.241 | 2.266 |
| Prefill 需求等待合计 s | 87.53 | 58.97 | 59.05 |
| 物理 SSD 读取合计 GiB | 1575.19 | 1213.85 | 1206.24 |

组合方案相对原 CPU：TTFT 降低 30.91%，Prefill 吞吐提高 44.74%，端到端生成吞吐提高 25.04%。首个 Decode 降低 2.43%，全程 Decode TPOT 降低 1.36%，Decode P99 降低 0.54%。不能把前面较大的 Prefill/端到端增益说成 Decode 算法增益。

同为分块 64 时，交接本身使首个 Decode 降低 8.60%，Decode P99 降低 10.87%，TPOT 降低 2.02%，端到端生成吞吐提高 1.11%；TTFT 只变化 -0.31%。交接主要修复扩大分块后的起步退化，不能宣称它独自带来 30% 的 TTFT 改善。

组合方案三轮共保留 3072 个专家，首轮 Decode 实际复用 1176 个，复用比例 38.28%；1896 个到期解除保护，退出时剩余保护为 0。这些计数包含重复请求，不是独立训练样本。物理读取相对同分块无交接减少约 7.61 GiB，Prefill 等待没有改善，进一步支持交接收益主要发生在 Decode。

三组进程峰值 RSS 分别约 11364.5/11352.7/11355.3 MiB；专家池峰值都约 8125.05 MiB，router 副本仍为 44 MiB。RSS 不等于整台统一内存设备的总占用，不以此声称全系统内存预算严格相同。

## 正确性与适用边界

所有新策略在相同 batch 下，四个请求各四步的完整 logits 与无预取逐字节一致。正式计时同 batch 的 greedy token 全部一致，零复制生效、payload backend copy 为 0、零复制回退为 0，CPU 预测任务数和交接释放检查全部通过。

跨 batch 不保证输出逐位一致。32 与 64 分块的 109 个 teacher-forced greedy 输出中，摘要请求第 2 个输出不同：token 48648 与 1697 的排序交换。32 分块下二者 logits 为 29.63213/29.60754；64 分块下为 29.71374/29.73762。该差异在同 batch 无预取对照中也存在，不能归因于缓存交接，也不能据此宣称扩大分块完全不影响生成结果。需要严格复现原 batch=32 输出时保留原分块；任务质量和自由生成一致性尚未通过这组 replay 实验验证。

本轮支持“较大 Prefill 分块 + 有限缓存交接”作为该设备/模型/预算上的候选配置；没有证明 64 或 32 层是全局最优。只验证单请求执行和 8128 MiB 专家池。更小缓存、并发请求、其他模型、服务级 P99 需要另做实验。

## 当前建议配置

在已有 CPU 隐藏状态预取、P2 零复制配置上设置：

```json
{
  "batch": 64,
  "cpu_prefill_early_poll": false,
  "cpu_handoff_layers": 32
}
```

预测距离仍为 4，Prefill 16/64、Decode 2/4 的提交与槽位上限保持原值。新增开关默认仍为 false/0，便于严格复现旧算法；本轮推荐通过显式配置启用。提前轮询保留为消融开关，数据尚不支持推荐启用。

复现三轮确认组：

```bash
docker exec moe-llama-dev python3 /workspace/results/prefetch-cpu/worktree/scripts/cpu_hidden_prefetch_bench.py correctness --root /ssd/test/prefetch-cpu-phase-20261103 --work /workspace/results/prefetch-cpu-phase-20261103 --series confirm-new --modes none cpu none_b64 cpu_b64 cpu_handoff32_b64
docker exec moe-llama-dev python3 /workspace/results/prefetch-cpu/worktree/scripts/cpu_hidden_prefetch_bench.py timing --root /ssd/test/prefetch-cpu-phase-20261103 --work /workspace/results/prefetch-cpu-phase-20261103 --series confirm-new --modes cpu cpu_b64 cpu_handoff32_b64 --rounds 3
```

原始报告：`/workspace/results/prefetch-cpu-phase-20261103/ablation/report.json`；汇总：`/workspace/results/prefetch-cpu-phase-20261103/summary.json`；原始日志与 logits：`/ssd/test/prefetch-cpu-phase-20261103/ablation/`。跨分块 greedy 差异另列在报告 `cross_batch_token_differences`，不会冒充同分块正确性失败，也不会被隐藏。

## 长 prompt 检查

使用原摘要文章的完整正文，实际 prompt 为 952 token，先生成并冻结 32 个 continuation token，再对三组配置 replay。该输入不是新增独立语料，只用于检查输入长度变化，每组仅一轮。

| 指标 | 原 CPU，分块 32 | 分块 64 | 分块 64 + 前 32 层交接 |
|---|---:|---:|---:|
| TTFT ms | 56094.99 | 35107.49 | 35274.36 |
| 首个 Decode ms | 722.52 | 711.99 | 637.03 |
| Decode TPOT ms | 197.37 | 194.07 | 191.81 |
| 端到端生成 token/s | 0.5144 | 0.7781 | 0.7763 |

交接复用 105/256 个专家，全部按时解除保护。同分块下 greedy 输出一致，CPU 任务及零复制检查通过。本次没有对长 prompt 保存完整 logits；其正确性证据是同 batch 的 greedy 输出及运行不变量，不能混同于短请求的逐位 logits 验证。

相对分块 64 无交接，首个 Decode 缩短约 75 ms，但 TTFT 增加约 167 ms，最终端到端生成吞吐略降。单轮无法区分小差异与噪声，但足以说明不应宣称交接必然提高长 prompt 的端到端吞吐。该输入的 32 个 replay greedy 输出中，跨 batch 有第 6 和第 24 个输出不同；这两处差异在有无交接时相同。

数据位于 `/workspace/results/prefetch-cpu-phase-20261103/long/report.json`，固定序列位于 `/ssd/test/prefetch-cpu-phase-20261103/long-freeze/sequences.json`。长 prompt 的 P99 只有 31 个 Decode 间隔，等于样本最大值，本文直接报告首个 Decode 而不据此推断服务尾延迟。

可直接运行的候选配置已纳入分支：[cpu_phase_prefetch_recommended.json](../scripts/cpu_phase_prefetch_recommended.json)。它与实验目录中的 `recommended.json` 一致，使用现有 SSD 模型、四请求 replay 数据及新的输出目录；再次运行前应修改 output，保留原始实验记录。

```bash
docker exec moe-llama-dev /ssd/test/prefetch-cpu/build/bin/llama-moe-m0 /workspace/results/prefetch-cpu/worktree/scripts/cpu_phase_prefetch_recommended.json
```

## 下一步应优化什么

1. 当前交接只用最后 prompt token 的路由，短请求复用约 38%，仍有大量未使用保护项。应对照最后 token 路由、最终分块内专家频率及有限预算下的组合排序，降低保护占用，测量实际等待减少量。
2. 分块 64 是手工选择，不是自适应算法。后续可根据分块内专家去重程度、SSD 读取量和工作区占用选择分块大小，验证 32/64/128 在不同 prompt 长度上的边界。
3. 提前轮询没有解决 Prefill 迟到问题。进一步调度需要测量需求队列、SSD 完成时间和目标层期限；仅增加预取量或调用轮询更早，缺少性能依据。

以上三项尚未实现，也没有计入本轮收益。
