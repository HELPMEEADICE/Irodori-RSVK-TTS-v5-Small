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

## 长投影与条件掩码

15f7524 所用 CUDA K8 联合投影和 Vulkan AdaLN、UP96 分别完成长句同噪声核对。CUDA 修复前的 QKV 实验在追踪模式走展开路径，生产模式漏掉了门控 sigmoid 舍入。修复后生产、追踪 WAV 两两相等，分别对 Python 为 98.387 和 98.508 dB。差异限于 1 个 PCM16 码阶。双端三句的最终潜变量均逐位一致，WAV 为 97.767 / 98.184 dB，自动预测均为 177.433422。首版短句仍有非零差异，对应生产 WAV 为 33.35 / 35.97 dB。

后续消融 3b60995 对 12 层续写注入相同的 Q/K/V，原掩码 PyTorch 与 Python 前向对齐，紧排 PyTorch 则与 Vulkan 的 737280 项逐位对齐，二者相差 14390 项。屏蔽位改变了分块归约边界。84e6acb、fd5fb2f 为实验性恢复路径，未计入冻结版本。

## 非默认续写实验记录

5631806 在屏蔽位置、前缀分段投影和 FIR 融合同时开启时，Vulkan 参考语音和续写两项均过，续写 WAV 从 26.19 变为 26.81 dB。CUDA 参考语音通过，续写从 35.23 降到 6.70 dB，前缀逐位相同，attention_0 出现首差，最终潜变量相对 L2 从 0.0111 增至 0.127。波形误差能量约 99.43% 集中在开头 0.32 秒。各开关均未作为此次发布的默认改动。三句 CUDA 的追踪和实际回放最大相差 1 个 PCM 码阶，60 秒固定长句同端追踪与回放逐位相同。

Sway 在两端 FP32 的 cosf 与参考设备有舍入差异。audit_cfg.py --schedule-proof 可在 CPU 检查 41 个时间点。第 10、15、19、29、30、33 项时间差最大 1.19e-7，不能把宿主端重放的差异解释成 Euler 流程错误，原测试阈值保留。

## 15f7524 冻结回归

[32 项明细](benchmarks/phase2-regression.csv) 合计 5012 对，原始 20 项、额外 10 项 BF16 和两条长句均过阈值。三句另列在 phase2-validation.csv 的 final 组。听取三句的 Python 与双端生产文件，停顿及末尾相近，未发现明显爆音或断裂。仅为该样本的试听，无盲测或群体音质评分。

对短句在第 8 步注入 Python 输入，Vulkan 无条件分支在 block_all_10 的第 97 行第 202 列（从零计数）首次出现 5.96875 对 5.9375，下一层扩至 334 项，velocity_8 差 15 项，step_9 差 3 项。未通过逐位要求的紧凑协作矩阵实验已中止，不参与测速。

## 发行复核与试验失败

9109bdc 以三种 Windows x64 包运行四次冒烟，同后端单端与双端文件 SHA256 一致。双端各 15 项 HTTP 矩阵与 15f7524 的输出哈希相同。独立 [60 秒验证](benchmarks/phase2-release-numerics.csv) 每端核验 17 个张量及追踪、生产 WAV。最终 latent 逐位相同，FP32 波形 SNR 117.237 / 117.671 dB，生产 PCM 98.387 / 98.508 dB，各 288 万采样，生产与追踪 WAV 逐位一致。FP32、BF16 两种主模型分别触发实际 FP32 解码，103、106、449、1500 帧共 16 组接缝检查通过。1500 帧 CUDA 全波最大误差 3.43e-6，接缝最大 4.09e-7，Vulkan 均为零。

复核 15f7524 的 32 项记录时，88 个分块边界无报警。额外 BF16 Vulkan ref 样点 14345（约 0.299 秒）相对参考的一阶差分误差为 0.01229858，约为局部 RMS 的 10.48 倍，属启发式瞬态候选，未判定是否可听。FP32 tag 两端样点 53413 与 Python 一致，0.9999787 量化至 PCM 正轨，不能据此判定浮点越界。

[试验明细](benchmarks/phase2-experiments.csv) 保留所有失败项。恢复掩码空位的 CUDA 续写仅 6.70 dB，早期 QKV 的长句仅 13.43 dB。权重归一化单测中两端对 13136320 项均与参考一致，Vulkan Snake 另对 51200 项通过。组合试验在纯文本长句通过，参考音频和续写仍有偏差。Vulkan ref 自动时长由 39 变为 38 帧，噪声要求 4864 字节而原件为 4992 字节，运行被拒绝，记为 incomplete，未截取噪声。CUDA ref 虽有 30.04 dB，仍有四项超限。Vulkan 续写 9.17 dB。三项实验均保持关闭。

### 前缀 SDPA 取证

a5f847c 的 tools/golden/probe_prefix.py 使用实际 13×768 单条有效 patch，PyTorch 2.10.0+cu128、cuDNN 91002，关闭 TF32。默认补齐到 64 和不分桶均实测调用 cuDNN，首块 9984 项全同。强制 Efficient Attention 时，Q/K/V 和 gate 相同，SDPA 第 9 行第 0 头通道 29 从 0.2177734375 变为 0.21875。输出投影、MLP 归一化及首块末分别偏离 47、8、235 项。注入相同参考 latent 后 Vulkan 旧实验路径与 Efficient 首块逐位一致。该结果只适用于上述前缀形状，不能从纯文本 RF 的 SDPA 后端推断。

### 9109bdc 全套重跑

用 SHA256 为 `fcb64239b125be817b423e759aaeb9b80d2c28d0902277b3be984f2fda428965` 的双端发行程序另起输出目录。20 项套件、10 项额外 BF16 和 2 项长句的 run.json 均与该程序一致。20 项由 fce8c58 在每次合成前后复核。32 项共 5012 对，原阈值全部通过，未跳过。由实际结果独立生成的 [发行回归表](benchmarks/phase2-release-regression.csv) 与 [15f7524 回归表](benchmarks/phase2-regression.csv) 逐字节相同，包括相对 Python 的误差、个别追踪与生产差异以及生产 WAV 的 SHA256。两次均保留上述瞬态候选。

## 参考输入和续写的后续对照

[10 项逐例记录](benchmarks/phase2-encoder.csv) 基于同一批 BF16 参考输入与初始噪声，不含注入。各实验的生产及追踪 WAV 哈希均相同。以下为开发版数据，不替换发行版的 32 项验收。

1. 41b7f77 的前缀专用 K16 路径。单独取证时只回灌 reference_latent，8 层前缀 79872 项、首步 12 个 block_all 共 1474560 项、40 组速度场和 41 组状态全部与 Python 逐位一致。无注入的 k16vk 同时设 IRO_VULKAN_ENCODER_K16、IRO_VULKAN_PREFIX、IRO_VULKAN_MASKED、IRO_LUFS_FMA 为 1，续写的最大误差 0.209106 超限，PCM 23.84 dB。
2. k16wnvk 再设 IRO_VULKAN_WEIGHT=1 和 IRO_VULKAN_SNAKE=1。参考编码和续写潜变量逐位对齐，PCM 95.35 dB。ref 中剩余差异首见 speaker 的摘要行，其余 13 行相同。参考项目 model.py 的 _prepend_masked_mean_token 对分子和分母分别做 BF16 舍入。按此复算首行 768 项全同。续写的 out_proj 仅左侧 25 帧不同。参考 inference_runtime.py 的 history.to(latents) 在拼接前转换历史精度，复算 25600 项均吻合。
3. e2e0689 的 spk2 加 IRO_SPEAKER_MEAN=1、IRO_HISTORY_DTYPE=1。Vulkan 续写最终潜变量逐位一致，PCM 104.24 dB。ref 为 38.67 dB，潜变量相对 L2 仍有 0.00950。两项通过，需更多说话人和长度覆盖。CUDA 同时启用 IRO_CUDA_ENCODER_LT、IRO_CUDA_WEIGHT_NORM、IRO_CUDA_ENCODER_K16、IRO_CUDA_PREFIX_LT、IRO_CUDA_MASKED、IRO_LUFS_FMA 及以上两个共享开关，ref 36.98 dB，续写 27.11 dB。nospan 仅关闭 IRO_CUDA_MASKED，分别 39.24 和 28.65 dB。两种组合续写均比发行版 35.23 dB 低，不能默认启用。
4. CUDA 追踪显示续写的参考编码、前缀、静态 KV、时间表和 attention_in_0 全同。首个动态投影 Q/K/V 分别有 11、20、11 项不同，注意力原始输出相差 139 项，输出投影扩大到 3519 项。对首层 wv 的 61440 个值做独立复算，K16 单累加复现参考结果，两组交错累加复现 CUDA 结果。

## TF32 启用前验收（2026-12-17）

[首次 32 项](benchmarks/phase2-tf32-all.csv)使用允许全部卷积 TF32 的候选版。CUDA FP32 主模型的 tag 与 continuation 的 PCM 最大误差分别为 0.00192261、0.00140381，kv 的 decoder_10 相对 L2 为 0.001215885，均高于原有 0.001 门槛。记录保留，未修改阈值。

[分层复测表](benchmarks/phase2-tf32-checks.csv)含 32 项、5012 对、8,567,040 个音频样本。保留首批的 Vulkan 16 项与未改动的 CUDA BF16 扩展及 60 秒 6 项，替换整组 CUDA 基础 10 项为新二进制复测。各行标明二进制 SHA，首批无 scope 字段，按实际开关补记 all / off。CUDA 显式 IRO_CUDA_TF32=1，尚未切换默认模式。32/32 通过，追踪和生产 PCM 逐位相同，不表示与 Python 逐位相同。

9 项 FP32 主模型仅允许后两级残差卷积 TF32，tag、continuation 最大误差降至 0.00030518、0.00012207，kv 的 decoder_10 相对 L2 降至 0.00009862。10 项复测共 2025 个非解码张量与首次候选及严格版 SHA 一致。tag 保留 Python 同位置的正满刻度。BF16 长句对照 Python 同噪声，最终潜变量逐位相同，PCM SNR 66.883 dB、最大误差 0.002716、LSD1024 0.03532，严格 FP32 解码 SNR 98.387 dB。TF32 有清晰可测的误差，不能当作逐位兼容模式。

实际抽听覆盖 TF32 长句开头、中段和末尾、参考音色、风格、交替 CFG、标签、续写及 KV 短句。对照 Python 与严格版选段，没有听到明显新增的爆音、断裂或音色变化。长句末尾听感偏短，在严格版本也存在。抽听为非盲选段，未做 MOS 或全语料听评。

### 自动选择与三句日文（01420b1）

[九项模式验证](benchmarks/phase2-tf32-switch.csv)在支持 TF32 的 CUDA 与 Vulkan 双后端主机通过。使用 tools/golden/decoder_modes.py，传入双端包 --exe 和结果 --out。显式 FP32、旧配置及驱动禁用回退均复现严格版同噪声 SHA。自动、缺键及显式 TF32 均复现验收版 SHA。强制不可用的模式返回错误。

[三句日文](benchmarks/phase2-tf32-passage.csv)预测 177.433422 帧，取 177，339840 个样本。固定同噪声下文本、各采样步和最终潜变量与 Python 逐位一致，默认生产 PCM SNR 68.103 dB、最大误差 0.001221，LSD1024 为 0.02616。与 Python 完整对照试听，发音和停顿未听出明显差异。

额外三句测试的原追踪命令使用 --tile 0，生产默认 4096，二者 PCM 最大差 0.00061035、SNR 70.024 dB。分别反向验证两种宽度，追踪与生产在 0 下的 SHA256 均为 c4c5fa53b3b623b0a568fa6391a06b1e0aeb65ec157e6efedef6885606bdaf12，在 4096 下均为 09671bfbca078ad7fac303f4f771709833129ee9b1253f79137833769fdeda7d。差异随卷积分块改变，同一宽度下图重放与无图追踪一致。整段解码与分块解码不逐位相同。

## Vulkan 四子组回归（2026-12-17）

重新核对两套模型文件与 models-lock.json，使用只读参考工程重新生成禁用 TF32 的 Python Golden，40 步、48 kHz、同一初始噪声、不剪尾。基础套件 21331d0 双端 20 项，最终 1f9c583 双端扩展 BF16 10 项及 long 2 项。基础套件的短输入没有触发后加的 3001–4500 行分段。两阶段合计 5012 对，32/32 通过原阈值，32 项追踪与生产 WAV SHA256 均一致，全部命中既有 phase2-tf32-checks.csv 的生产哈希。详见[按版本及精度分列](benchmarks/vulkan-cta-numerics.csv)。CUDA 数值套件使用自动解码，codec_math=tf32，decoder_tf32_scope 为 BF16 的 all 或 FP32 的 late。Vulkan 始终 fp32/off。两端性能对照另用 fp32/off。

- 60 秒 Vulkan 的 17 个张量中，除最终波形外，包括 7 组状态和 4 组速度的各项与 Python 逐位相同。FP32 波形相对 L2 为 1.30746e-6，SNR 117.67 dB。生产 PCM SNR 98.51 dB，最大差 1 LSB，LSD1024 0.00380 dB，无满轨和瞬态报警。另用 21331d0 重放，得到同一 SHA256。
- BF16 参考、标签、续写、描述、交替引导的 Vulkan 生产 PCM 相对 Python 分别为 36.75、27.38、26.19、24.13、34.98 dB。标签峰差 0.196289，接近 0.20 阈值。仍有历史差异，未改变验收条件。FP32 续写 83.50 dB。
- [三句及自动时长](benchmarks/vulkan-cta-passage.csv)独立于上述 32 项。双端均预测 177.433422 帧，输出 177 帧、339840 样本。Vulkan 逐步速度、状态及最终潜变量一致，生产 PCM 98.18 dB，峰差 1 LSB，整段追踪与生产分块逐位一致。CUDA 自动 TF32 的生产 PCM 68.10 dB，追踪 tile 0 与生产 4096 的峰差 0.00061035，复现已有分块差异。
- GPU 回归在 BF16、FP32 主模型及严格解码下，每端按 103、106、119、120、121、207、208、209、449、1500 帧核对 20 组接缝。Vulkan 整波及接缝峰差均零，CUDA 整波最大 3.427267e-6、接缝 4.093163e-7。打包投影及 MLP 单测同时检查真实 dispatch 和图重放，覆盖 289、1023、3001、4500 等边界。
- 对照抽听 Python 与 Vulkan 的长句 0–4、28–32、56–60 秒，以及三句、BF16 参考音色、标签、续写、描述和 FP32 续写。选段未听出新增爆音、断裂或明显音色变化。固定时长末尾收得较快，参考也有。非盲抽听，不能替代多人听评。

另用 benchmarks/check-vulkan.ps1 指定 -Baseline、-Exe、-Voice、-Out 分别回放 1d1d013 和 1f9c583。[14 组生产哈希](benchmarks/vulkan-cta-hashes.csv)均匹配，包括变长后回到 1 秒、60 秒原文和同文加参考。固定 40 步、48 kHz，核验两种 SHA256，诊断请求不计入性能表。
