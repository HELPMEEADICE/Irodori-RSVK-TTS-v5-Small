# 第二阶段实测与瓶颈排序

2026-12-17，Windows x64，Rust 1.100 GNU release，RTX 5080 Laptop 16 GiB，WDDM 621.47，CUDA Toolkit 13.3。恢复点 phase2-base-71b3ee8。对照使用 PyTorch 2.10.0+cu128、cuDNN 91002。原模型、BF16 主干、FP32 DACVAE、48 kHz、40 步、线性时间表、默认独立 CFG、无参考音频、benchmarks/long.txt、60 秒固定 1500 帧、不剪尾。每条 2,880,000 样本，seed 从 42 递增。计时到同步回读音频，WAV 封装与 HTTP 单独测量。Python 允许 cuDNN TF32、matmul TF32 关，Rust FP32 解码禁用 TF32。

~~~powershell
# 每轮使用新的输出目录，依次执行
./benchmarks/stress.ps1 -Backend python -Case long -Reference $reference -Out $out -Telemetry
./benchmarks/stress.ps1 -Backend cuda -Case long -Out $out -Telemetry
./benchmarks/stress.ps1 -Backend vulkan -Case long -Out $out -Telemetry
./benchmarks/summarize.ps1 -Out $out
~~~

每引擎三预热、十次正式值。p50 取中间两项均值，p95、p99 取向上取整的顺序统计量，因此十次测量中均等于最大值。标准差取总体。首条为第一次预热，setup 另列在原始 JSON。各列独立聚合。原始基线见 [CSV](benchmarks/phase2-base.csv)。NVIDIA 遥测包含升温过程，三组共 206 个样本，温度范围 53.5–86.66 °C。驱动、应用池、CUDA 默认池和工作集的统计范围不同，不相加。

|后端|首次 ms|中位 ms|RF ms|解码 ms|活跃 / 预留 MiB|驱动查询 MiB|工作集峰值 MiB|
|---|---:|---:|---:|---:|---:|---:|---:|
|Python|2901.32|1684.817|1238.245|439.141|3759 / 4608|5888.75|无|
|CUDA|4582.01|3362.029|2468.648|890.822|1615.82 / 2353.78|3714.75|3136.97|
|Vulkan|9514.12|8574.555|7145.568|1428.536|1618.85 / 2365.07|2545.79|2627.54|
|Vulkan 保序优化|6090.00|5169.474|4348.388|819.297|1604.11 / 2223.30|2370.04|2628.67|

CUDA 默认池预留峰值 2432 MiB。60 秒三后端没有分配重试。Vulkan 新结果见 [CSV](benchmarks/phase2-vk.csv)。

## 算子级诊断

单次冷请求、无逐层追踪。设置 IRO_NO_GRAPH=1，CUDA 设置 IRO_CUDA_EVENTS=shapes，Vulkan 设置 IRO_VULKAN_TIMESTAMPS=serial。单次诊断内部按算子族或所列实际形状汇总，单位毫秒。探针改变执行开销，不能与生产计时相加。

|CUDA 降序|GPU ms|
|---|---:|
|QK 两种长度|487.362|
|PV 两种长度|413.918|
|Softmax 两种长度|359.027|
|7 点残差卷积 SGEMM，33024×192 与 66048×96|366.43|
|门控投影 3000 或 1500 × 3680 × 1280|332.549|
|3600 次 1500 × 1280 × 1280|305.795|
|末级单声道展开与 GEMM，58 次|45.279|

注意力合计 1260.307 ms。另一次启图诊断记录 24764 个自研核、13214 个 BLAS 调用，库内部核数未计入。D2D 3260 次共 16016521376 B，H2D 2518081352 B，D2H 11520000 B，应用分配 732 次，独立工作区 64 MiB。stream 同步 765 次，分析额外同步 1 次。两次捕获 CPU 5.846 ms，37 次重放事件合计 2262.55 ms。

|Vulkan 降序|GPU ms|
|---|---:|
|打包门控投影 3000 和 1500 × 3680 × 1280|2789.665|
|子组注意力 1500 × 1610 / 1500 × 1500，20 头|1194.054|
|协作矩阵 1500 × 1280 × 1280|613.099|
|三种膨胀率 33024 × 192 卷积|约 386|
|协作矩阵 3000 × 1280 × 3680|274.130|

普通形状时间戳在流水线重叠时曾给出 1.4 微秒的可疑归因，舍弃。serial 引入 67318 个额外屏障与 33659 次诊断提交。另一次正常启图统计为 27207 dispatch、22425 屏障、8494 描述符更新、125 次提交与等待、两次捕获 CPU 1.351 ms、37 次重放。36 页峰值 2556579840 B，另有暂存 33554432 B，复制 16031266976 B。

IRO_VULKAN_CAPS=1 配合 devices 枚举。NVIDIA 子组 32、BF16 K16 协作矩阵可用、性能查询扩展不可用。Intel RaptorLake-S Mobile 子组 32，无 BF16 协作矩阵，支持性能查询；保留通用路径。无 AMD 实卡。未取得的硬件计数器和库内部临时读写量均不可从计时反推。
