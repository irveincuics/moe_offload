# GB10 统一内存上的 SSD 专家预取

基于 `4778ef8`。在 Qwen3-30B-A3B BF16 上选择 `opt_ab1` 用于无竞争或后台不可控的环境。可协作的检查点写入负载可额外启用读写非对称调度。两者使用同一套前台推理代码。旧配置仍可正常选择原路径。

## 范围与配置

- `original` 已启用 CPU 预取、分阶段缓存和共享权重访问。实验固定专家预算 8192 MiB，其中 64 MiB 预留。解压临时空间等进程开销另计。
- `opt_ab1` 在原配置上采用 Slab 复用、空闲时两路投机读取、突发预取及淘汰保护。Decode 前瞻 3 层，基础每层 2 个候选，突发时最多 4 个，投机槽位上限 12。Prefill 前瞻 4 层，每层最多 16 个候选。
- EXP1 V2 使用 CPU NEON 解压到共享专家缓存。格式限定为 48 层、每层 128 个专家、每条 9441280 字节的原始专家记录。原始专家包和压缩包须来自同一份权重。
- B1 使用主机读取延迟反馈控制并发。B2 需要后台程序主动配合，共享 `qos_shm` 状态。仅设置前台配置无法限制其他进程。

## 复测

在已挂载模型与数据的 GB10 Docker 容器中，进入该分支工作区。每次使用新的实验目录名。首次生成 EXP1 需要约 42 GB 额外磁盘空间，已有有效格式的输出文件会被复用。

```bash
bash scripts/build_ssd_experiment.sh
root=/ssd/test/prefetch-io-20261203
"$root/build/bin/llama-moe-m0" --pack-exp1 \
    /ssd/test/ssd-pack-20261008/weights/Qwen3-30B-A3B-BF16.experts.gguf \
    "$root/weights/Qwen3-30B-A3B-BF16.experts.exp1"
run=$(date +%Y%m%d-%H%M%S)
python3 scripts/ssd_experiment.py --direction io --campaign "check-$run" \
    --modes original,ab1_full --correctness --no-observe
python3 scripts/ssd_experiment.py --direction io --campaign "bench-$run" \
    --modes original,opt_ab1 --dataset holdout --pressures none,qd16 --rounds 2 --no-observe
```

实验脚本从 `/ssd/datasets/frozen/expanded-22-sequences.json` 选取固定请求，在实验目录中保存逐组配置和结果。QD16 需要 fio。受管随机读可将压力参数换为 `unmanaged_bg16,qos_bg16`，只运行 `opt_ab1`，并更换实验目录名。

## 可选的检查点混合读写

用 `cc -O2 -pthread scripts/real_contention_bg.c -o /tmp/real_contention_bg` 构建后台负载。前台沿用生成的 `opt_ab1` 配置，设置新输出目录和 `qos_shm`。后台与前台共享同一个预先初始化的 64 字节状态文件，初始三个 int32 值为 0、2600、0。后台参数为 `ckpt_mix <只读专家包> <空的专用临时目录> --shm <状态文件> --rw-qos`。使用 SIGUSR1 重置计数，SIGINT 停止。后台会持续写盘，创建并在退出时删除自己的测试文件。去掉 `--rw-qos` 可对比对称调度，去掉两项可测试无管理负载。

## 结果与适用边界

- [12 月 9 日 V2 数据](../experiment-results/20261209-breakthrough-ab-v2/summary.json)中，4 条开发请求的完整 FP32 logits 逐元素一致。8 条固定回放请求重复两轮，在 fio QD16 下 TTFT 从 27.83 s 降至 18.03 s，TPOT 从 353.14 ms 降至 323.46 ms。该对比包含压缩、缓存与调度的联合收益。
- [12 月 14 日混合负载数据](../experiment-results/20261214-real-contention/summary.json)中，固定前台为 `opt_ab1`，检查点模拟负载由无管理改为读写非对称调度后，TTFT 从 55.41 s 降至 13.91 s，TPOT 从 1504.48 ms 降至 257.81 ms。后台写带宽从 1591.8 降至 1370.9 MB/s。该组合仅测一轮，后台读写比例发生变化。该结果不能外推到不可控进程或实际检查点任务完成时间。
- 每轮仅 120 个 Decode 间隔。后续 P99 排除每条请求的第一个间隔，所有尾延迟结果仅作初步比较。
