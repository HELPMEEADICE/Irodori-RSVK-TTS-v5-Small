# 同噪声数值验证

沿用 [Golden 原始阈值](tools/golden/README.md)、[三句失败案例](benchmarks/passage.csv)、[短句逐层](benchmarks/accuracy.csv)和[生产重放](benchmarks/replay.csv)。不得因速度或局部一致而删除失败项。比较同一初始噪声、原始权重和 40 步。逐层与启图生产 WAV 分开检查。下列实验仅涵盖实测形状，音频统计不能替代试听。

## 三句误差链

固定文本「こんにちは。今日はいい天気ですね。午後は一緒に公園を散歩しませんか？」。区分自动时长和固定 177 帧。原 CUDA 177.5524 跨到 178 帧，Vulkan 177.4104，Python 177.433422。注入 Python 文本编码后两端时长预测器三层、投影和标量一致。CUDA 加入 K8、无偏置 BF16 直出与 768 维 Welford 次序修复后，不注入也恢复为 177.433422，25 层文本输出逐位相同。验证仅限该实验组合。

- probe_sdpa 实测 ATen 有效调用 127/127 为 Efficient。长句掩码维度 2×1×1×1621，11 个无效位置，首分支实际 1610 个键。使用真实 1500×1610、20 头、每头 64 的紧凑输入，同步测得 Python Efficient 439.113 µs，cuDNN 188.825 µs 但 1920000 项中 1058 项不同，此安装未编入 PyTorch Flash。Rust CUDA K8 为 443.718 µs，Vulkan efficient8 为 711.176 µs。两端短形状集合与长形状共 4907520 项逐位一致，含图重放。旧 efficient 在短集合差 929/2987520。
- audit_euler 在 226560 项中验证，先把时间差舍入 BF16 后结果完全一致，原路径差 6835 项。只修该处使三句波形 SNR 降至 6.47 dB。早期 efficient 和时间差组合为 6.50 dB，注入条件 KV 与调制参数后 20.54 dB，再注入逐步输入 57.87 dB。注入逐步输入和速度后最终 latent 精确，波形 97.78 dB，与单独注入最终 latent 一致。
- CUDA K8、bf16out 与时间差组合得到 177.43597 帧和 24.805 dB，最大波形差 0.4009，仍超限。按真实 CFG 批次预计算时间表并合并 CFG 投影后，首步时间特征、调制、12 块输入及输出、末端归一化全部逐位相同。末端 354×32×1280 带偏置投影仍差 3791/11328，整句 8.19 dB。改为先 BF16 输出再加偏置仍差 2165，与禁用 reduced reduction 的 PyTorch 仅差 1 项。下一步检查 split-K 次序。
- Vulkan 保序路径在 10 项短句重放和三句 BF16、FP32 固定噪声下与旧版 WAV SHA256 一致。历史波形超限未解决。独立的时间指数实验把 timestep 差异从 30/20480 降至 0，时间表仍差 3/153600。三句首块真实 MLP 四项单独注入时 MMA_TAIL 逐位通过，常规 FP32 顺序 w1、w3 分别差 1198 和 1222 项。

用 capture_rf.py --step N 对应 Rust 的 IRO_TRACE_STEP=N。rf_out_norm 与 rf_out_proj 指采样器末端，out_proj 指 DACVAE。ablate.py 做逐阶段注入，candidates.py 同时检查生产 WAV、无图逐层、自动时长。只在同一个步号和同一批次布局下解释误差。

## 分段归约复现

2e21658 的 CUDA 候选采用 IRO_CUDA_GEMM=bf16ref、IRO_CUDA_FLASH=k8，IRO_CUDA_WELFORD、IRO_BF16_DT、IRO_BATCH_CFG、IRO_CFG_TABLE、IRO_MONO7、IRO_COMPACT_TAIL 均设 1。PyTorch 12.8 系列 cuBLASLt 速度投影对 52–532 行做 BF16 部分和，偏置加在汇总结果舍入后。CUDA 13.3 的同名偏置融合不能直接复现。分离后 1–768 全行数和补充 16 组至 3000 行的结果及图重放逐位匹配。10 项短回归（9 项 FP32 和 1 项 BF16）通过。三句第 21 步起偏离，生产 WAV 40.435 dB、峰差 0.03378，图与追踪差 1 个 PCM 单位。

15454a5、d7e4fe2 对应 bf16dit 改动。实测 2319 次投影调度，CFG 关闭后 177 行 QKV 及回投使用分段，354 行不分段。三句全部 40 步速度、latent 逐位一致。192 对原阈值通过，浮点波形峰差 3.994e-6、116.716 dB。生产 WAV 97.767 dB、峰差 1/32768、余弦 0.999999999916、LSD 0.00303 dB。

同一三句在 Vulkan 1e0245f 实验组合也恢复时长 177.433422，前 20 步一致，生产 WAV 40.712 dB、峰差 0.02829，与追踪 WAV 逐位相同。该组合设置 IRO_VULKAN_SDPA=efficient8，IRO_VULKAN_WELFORD、IRO_VULKAN_TIME、IRO_VULKAN_TEXT_SPLIT、IRO_VULKAN_RF_SPLIT、IRO_VULKAN_MMA_TAIL、IRO_VULKAN_RMS1280、IRO_VULKAN_ROPE、IRO_BF16_DT、IRO_BATCH_CFG、IRO_CFG_TABLE 均为 1。

新增 long.py 采用相同 110 词元、固定 1500 帧，记录 17 项实数张量和 2880000 个 PCM 样本。数值对照关闭 PyTorch 两种 TF32。CUDA bf16ref 与 Python 对照中，IDs、初始噪声逐位相同，文本相对 L2 0.00749，最终 latent 0.27942，波形 SNR 6.013 dB，生产和追踪 WAV 逐位一致但二者均超限。注入同一文本编码后首步速度仍偏差 30116 项，继续定位。
