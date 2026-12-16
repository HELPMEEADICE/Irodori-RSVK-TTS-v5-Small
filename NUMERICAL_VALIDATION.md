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

## 60 秒误差链的后续修复

见 [阶段矩阵](benchmarks/phase2-numeric.csv)。CUDA 文本塔的 110 行首层 QKV 有 57/253440 项差异。audit_mma.py 的离线诊断显示，两次交错的 K16 累加能复现先前 Rust 全部结果，单累加器能复现全部 Python 结果。11b3bb1 选择相应 cuBLASLt 配置。随后第 10–12 层发现 6 个 GeGLU 中间值不同，CUDA 12.8 与 13.3 的 erf 近似差异可传播至残差。f326ce7 的 GPU 实验检查 65280 个有限 BF16 编码，非有限输入在测试构造时替换为零。a5b2e5e 校准带偏置的投影后，25 层与文本输出均逐位相同，但条件 KV 仍差 33 和 26 项。6e27245 调整 512 维条件投影后，长句 17 项中的全部非波形检查点、最终 latent 和采集的两层注意力均一致。

Vulkan 的一处文本末端 RMSNorm 差异会扩大为首个条件 K 有 130 项不同。602dfc9 校准后恢复文本一致，699c425 按对应 GEMV 形状选择归约顺序。三句 40 步全部一致。60 秒的七个采样状态、四个速度、最终 latent 与 Python 逐位一致。CUDA 和 Vulkan 的 FP32 波形 SNR 分别 117.237 与 117.671 dB。生产 PCM16 与 Python 的 SNR 分别 98.387 和 98.508 dB，峰差均为一个 PCM 单位，图和逐层 WAV 在各端逐位相同，无削波和接缝异常。60 秒的速度只采集第 0、19、20、39 步，未逐步保存全序列。

在 7.08 秒三句的 Python、CUDA 和 Vulkan 样本中，听到的停顿与语调一致，未察觉爆音或断裂。仅为本次三条样本的主观检查，未进行多人盲听。

Intel 集显设备 1 通过 compute 单测，通用路径 BF16、tile 2048、2 秒同噪声 こんにちは 生成 96000 样本，setup 1299.82 ms，冷请求 18728.10 ms。AMD 未实测。

## 额外 BF16 用例与首次偏差

- 31d3de7 的逐步注入定位到标签第 11、20 步的输入投影，K=32 时分别仅 2、1 项发生差异。累加顺序会改变加偏置后的 BF16 舍入。286eb8b 修复标签但附带的小矩阵分派使续写恶化至 9.05 dB。1b18abc 撤除其余分派，只剩续写潜变量最大绝对误差 0.3671875 超限。1f8a900 按实测投影形状匹配流水级数，未单独消除该超限。
- 8bf189f 的响度审计发现参考 FIR 使用融合乘加，IIR 分离。原实现 96000 点有 95853 点不完全一致，最大差 3.58e-7。按原参考顺序后输入逐位一致，CUDA 续写通过。Vulkan 相同预处理下参考编码 BF16 差异从 66 降到 53 项，但后半程放大致波形仅 6.73 dB。注入 encoder_6 或 reference_latent 后 26.65 dB，注入 prefix 后 22.45 dB 且最大误差仍超限。此实验保留为 IRO_LUFS_FMA=1。977af40 仅默认改变验证通过的 CUDA 参考路径，其他设备沿用先前算法。
- 977af40 回归覆盖参考、标签、续写、描述和交替引导，双端 10 项均满足原阈值，分别核对 34、36、37、32、32 对张量和 WAV。该结果不表示所有参考编码器输出按位相同。
