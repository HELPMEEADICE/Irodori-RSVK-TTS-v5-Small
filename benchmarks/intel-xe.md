# Intel 核显 Vulkan 实测

2026-12-18，Intel(R) RaptorLake-S Mobile Graphics Controller，PCI 8086:A788，Windows 驱动 32.0.101.7095，设备 1，Vulkan 1.4，子组 32。可用 shaderFloat16，无 BF16 或协作矩阵扩展。对照为 c770d31，优化版为 5f85438。两个版本均为双端 Release，使用独立、固定的可执行文件。

## 端到端结果

|输出|首请求，秒|热态，秒|热态加速|热态 RTF|
|---|---:|---:|---:|---:|
|2 秒|18.99 → 8.99|17.49 → 7.10|2.46×|8.75 → 3.55|
|10 秒|70.59 → 32.57|68.80 → 30.56|2.25×|6.88 → 3.06|
|60 秒|453.87 → 239.91|451.10 → 237.94|1.90×|7.52 → 3.97|

每个长度新开进程，先跑一次首请求，再跑一次热态，包含 GPU 同步和读回。每格只有一次观测，不估计分位数或稳定方差。首请求含按需载权，不含进程初始化，未清空驱动缓存。关闭时间戳、事件、追踪和哈希诊断。主模型 BF16，卷积 FP32，codec_math=fp32，decoder_tf32_scope=off，40 步，48 kHz，tile 4096，预算 6144 MiB，不剪尾。冷、热种子分别为 42、43。2 秒用「こんにちは」和同一个外部噪声（Python BF16 基础用例），10 秒用默认「こんにちは。今日はいい天気ですね。」，60 秒用 [long.txt](long.txt)，后两组用内建噪声。两版本按相同状态比较。

[完整 CSV](intel-xe.csv) 包含初始化、准备、RF、解码、总时间、RTF、输出长度和内存。setup_ms 为进程一次性耗时，热态行重复标识所属进程。应用峰值和保留峰值均为进程累计池计数。驱动堆用量及预算为请求后查询，主机 RSS 也在请求后采样，另列进程峰值。统一内存下这些数值不可相加。RF 和解码串行共用一个固定 32 MiB Vulkan 工作区，保持图描述符地址稳定。60 秒热态驱动堆和 RSS 分别增约 64 MiB，应用池峰值持平。

## 实现与取舍

- 仅对通过测试的 A788 非 MMA 设备默认启用，另检查子组、工作组、共享内存和存储缓冲区上限。可分别设置 IRO_VULKAN_TILED_RF=0 和 IRO_VULKAN_XE_CONV=0 复核原路径。管线或工作区不可用时继续使用通用 GPU 内核。其他设备的默认调度、CUDA 和解码数学选择不变。
- RF 的三种 (N,K) 组合为 (1280,1280)、(3680,1280)、(1280,3680)，覆盖 16–3000 行。沿 K 打包两枚 BF16，再以带一列填充的 16×16 共享内存转置。每组 16×4 线程输出 64×32，每线程计算 4×8，连续读 uvec4 激活和 uvec2 权重，按原 K 顺序做 FP32 FMA。内循环无需边界分支或工作组屏障。图内仅在输入、工作区、内核及形状匹配，且两处均未被写入时复用打包结果。
- 七点卷积先转为按通道连续的时间序列，两端各补 32 个零，覆盖 dilation=9 的 27 点边界，尾块只写有效样本。按原通道和抽头顺序累加。超过工作区容量的形状保持原调度。
- 2 秒独立诊断使用 IRO_VULKAN_TIMESTAMPS=shape 和 IRO_NO_GRAPH=1。五个热点 RF 形状合计从 14321 ms 降至 5017 ms，另需打包约 47 ms。七点卷积从 2168 ms 降至 1027 ms，另需转置约 9 ms。注意力约 125 → 122 ms，GEMV 约 6 → 7 ms，RMSNorm 约 74 → 69 ms。时间戳引入额外屏障，不计作正式性能。长句 RF 仍占热态约 80%，尚无长句逐算子采样，不能把短句分布直接外推。
- 筛选中，直接扩展 fma_mlp、32×64 共享分块均慢于最终方案。conv96 和融合 residual7/residual1 的算子对照通过，但没有端到端收益。mono7 在单行输入相差两个浮点编码单位，norm64 首元素不一致。保留原始单声道、归一化和注意力实现。该设备既往 shuffle QK 测试失败，不能单凭子组大小放行。

## 复现

在设置 IRODORI_MODELS 后，使用同一份 Release，按序执行。每个版本使用新的输出目录。短句外部噪声、模型和合成音频均不入库。

```powershell
$exe='target/release/irodori.exe'
& $exe benchmark --backend vulkan --device 1 --dtype bf16 --seconds 2 --text 'こんにちは' --noise golden/suite/python/bf16/noise.f32 --warmup 1 --runs 1
& $exe benchmark --backend vulkan --device 1 --dtype bf16 --seconds 10 --warmup 1 --runs 1
./benchmarks/stress.ps1 -Backend vulkan -Device 1 -Exe $exe -Case long -Warmup 1 -Runs 1 -Out $out
$env:IRO_VULKAN_DEVICE='1'
cargo test --release --offline -p iro-vulkan --lib compare_tiled_rf -- --ignored --nocapture
cargo test --release --offline -p iro-vulkan --test compute --test conv7 -- --ignored --test-threads=1 --nocapture
Remove-Item Env:IRO_VULKAN_DEVICE
```

## 数值和回归

- Intel 设备 1 的 compute、七点卷积和 RF 专项测试通过。六组矩阵包含 50、65、100、500、1500 和 3000 行，含偏置，两种输出舍入状态均逐位相同。2 秒 Python BF16 Golden 按原阈值通过 192 对。独立比较 c770d31 和 5f85438 的 549 个同噪声追踪及 WAV 文件，无缺失，全部逐位相同。生产和追踪 WAV 的 SHA256 均为 `933d57b5238f79e42c50289251d2b437f0b771f4adac692fef33ffe2764a7b75`。相对 Python 的生产 WAV 峰差 0.050171，余弦 0.999350，SNR 28.86 dB。96,000 样本，RMS 0.1343、峰值 0.8202、无满幅样本。短句试听未察觉爆音。
- 设备 0 为 NVIDIA GeForce RTX 5080 Laptop GPU，驱动 32.0.16.2147。scripts/test.ps1 -GPU 的双端算子与 decode_seams 通过，decoder_modes.py 的 18 项与 [vae7-modes.csv](vae7-modes.csv) 一致。check-reuse.ps1 默认设备双端各 21 个变长请求，CUDA / Vulkan 实际淘汰 3 / 227 次，回收前后逐请求的浮点与 WAV SHA256 一致。哈希测试未计入性能。

## 隔离的 FP16 试验

在 5f85438 的独立源码快照中，仅在 A788 且 IRO_XE_HALF_EXPERIMENT=1 的试验程序上启用 shaderFloat16。以 --dtype fp16 和同一 2 秒外部噪声，使用 f16vec4 做 RF 乘法、FP32 依序加和。对照为未修改的 5f85438 FP16 存储路径，均为 FP32 解码、TF32 关闭。与 BF16 主表分开比较。

|FP16 路径|首请求，秒|热 RF，秒|热解码，秒|热总时间，秒|热 RTF|
|---|---:|---:|---:|---:|---:|
|原 FP32 FMA|18.66|15.32|1.59|16.91|8.46|
|原生半精度乘法|15.83|12.55|1.58|14.13|7.07|

相对原 FP16 路径，549 个文件无缺失或非有限数，最大相对 L2 为 0.00709（velocity_39），latent 峰差 0.008301、相对 L2 为 0.001555。生产 WAV 峰差 0.003662，余弦 0.999997，SNR 51.83 dB，峰值 0.83875，无满幅样本，瞬态检测未标记异常，试听未察觉爆音。仅作单样本探索，参照 BF16 误差限，未建立独立 FP16 Golden。实验同时引入分块和乘法舍入，不能单独归因于硬件半精度。它比原 FP16 路径快约 1.20 倍，但仍慢于保序 BF16，未纳入正式代码。

## 设备 0 对照和额外场景

设备 0 另用同一外部噪声的 2 秒输入，双端 BF16、codec_math=fp16_acc32、decoder_tf32_scope=off，40 步、48 kHz。各后端按旧、新、新、旧顺序独立启动，每进程预热 2 次、正式 5 次。每版本 10 次热态请求总时间中位数，CUDA 90.42 → 86.71 ms，Vulkan 191.11 → 190.07 ms。所有记录 reference_schedule=true。未观察到退化，小幅波动不作提速结论。

Intel 附加回归沿用原阈值。以下分别列出与 Python Golden、与本机旧版的对照。

- BF16 标签通过 36 对。相对 Python 的生产 WAV 峰差 0.194305，接近 0.20 门槛。
- BF16 续写的 37 对中，浮点音频和两份 WAV 对 Python 峰差超限，生产 WAV 峰差 0.252808、余弦 0.996805。旧版也超限，新旧版本 37 个文件逐位一致。两版均输出 48 帧、92,160 个样本，优化版峰值 0.7378，未削波。
- 三句日文自动时长 4 对通过，预测 177.142503 帧，实际 177 帧。固定 7.08 秒、同噪声与 Python 的相对 L2 从 velocity_16、step_28 起分别超限，最终 latent 相对 L2 为 0.140439，生产 WAV 峰差 1.37802、余弦 0.883825、SNR 6.34 dB。追踪与生产 WAV 相同，339,840 个样本，峰值 0.9818，无满幅样本。续写和三句均实际试听，未察觉明显爆音。以上不能视作通过跨实现数值验收。

新旧版本标签用例 36 个文件全部逐位相同。三句固定时长相对 Python 有 66/192 对超限。复测 c770d31 的生产 WAV 与 5f85438 的生产 WAV 同为 SHA256 `be79a710c5d820d98e48780e710db904540eca4a166ae8d1c6c8d03caeaf5dda`，说明该波形偏差在本次优化前已存在。未放宽阈值，也未用新结果替换 Golden。10 秒和 60 秒为性能与样本数验证，没有对这两组逐层比较或做主观听审。
