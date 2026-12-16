# 数值回归

这些脚本只供开发验证使用。Rust 程序不调用 Python。示例路径均相对于源码根目录，假设参考项目与本项目处于同一父目录。请按实际位置调整 `$ref`，使用参考项目随附的 Python 3.11 以上环境，并先核对原始模型哈希。请单独安排 GPU 时间，避免和性能测试同时运行。

```powershell
$ref = '..\Irodori-TTS-v5-Small-API'
$py = "$ref\build_venv\python.exe"
.\tools\verify-models.ps1 -Models "$ref\models" -LockFile "$ref\models-lock.json"
cargo build --release --locked
.\tools\golden\compare-suite.ps1 -Reference $ref -Plan
.\tools\golden\compare-suite.ps1 -Reference $ref -Backend both -Replay
$run = Get-ChildItem golden/suite -Directory -Filter '20*' | Sort-Object Name -Descending | Select-Object -First 1
$baseline = Join-Path 'golden/suite' $run.Name
& $py -B tools/golden/results.py $baseline | ConvertFrom-Csv | Format-Table case,errors,pairs,audio_snr_db,exact_replay
```

默认输出到 `golden/suite`，可用 `-Out` 调整。基础 2 秒单端单份追踪约 459 MiB，完整双端和 Python 追踪建议预留 25 GiB。每次运行新建结果目录，旧目录由使用者自行管理。每个案例都使用种子 42、40 步、原始采样率 48 kHz、FP32 编解码、不剪尾。Python 禁用 cuBLAS 和 cuDNN TF32。每种精度只启动一次参考进程，每次请求清除输入缓存并还原捕获函数，全部参考进程退出后才逐一启动 Rust。

| 参数 | 覆盖内容 |
| --- | --- |
| `fp32`、`bf16` | 日语「こんにちは」2 秒 |
| `ref` | 将 Python FP32 WAV 用作参考，自动预测时长 |
| `continuation` | 以上述 WAV 续写，单独追踪预测时长的新文本和采样用完整文本 |
| `tag` | 嵌套语速和耳语标签、方括号单元、去标签分支与时长预测 |
| `caption`、`alternating` | 声线和风格描述，独立或轮流引导 |
| `sway` | 非默认时间表、截断系数、引导强度和时间区间 |
| `rescale`、`kv` | 时间分数重缩放、参考音频条件的部分层 KV 缩放 |

除 `bf16` 外均为 FP32 主模型。`-Plan` 只打印展开的命令。`-Refresh` 重建所选案例的参考数据。`-ReuseOnly` 强制使用已有套件参考数据，缺失或不兼容时退出。缓存身份记录捕获脚本和参考源码哈希、模型清单哈希、模型文件大小和时间戳、参数及依赖的 WAV 哈希。重用时校验所需张量和 WAV 的 SHA256。若 Python 包、驱动或设备变化，请用 `-Refresh`，模型内容另用 `verify-models.ps1` 校验。旧版手工捕获可继续使用 `compare.py`，不能作为缺少身份信息的自动缓存。

Rust 通过 `--noise` 读取每个案例的 Python 初始噪声，按实际主模型精度保存为小端 FP32。逐层追踪使用 `--tile 0`，关闭图重放，避免分块覆盖中间张量。加 `-Replay` 会在相同参数和噪声下再跑一次无追踪、默认分块路径并对比 WAV，适用时由后端启用图重放。脚本只检查精度，性能请另用无追踪基准。

## 回归阈值

所有必需文件都必须存在，元素数量相同、非空且无 NaN 或 Inf。全部词元 ID 和初始噪声必须逐字节一致。脚本检查每个分支的编码层、首步每个注意力与 Transformer 块、40 步速度和 41 个状态、最终 latent、编解码各级以及 FP32 音频与 PCM16 WAV。

| 主模型 | 所有张量最大相对 L2 | 最终 latent 最大绝对误差 | 波形最大绝对误差 | 波形最低余弦 |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 0.001 | 0.003 | 0.001 | 0.999999 |
| BF16 | 0.10 | 0.35 | 0.20 | 0.995 |

以上为这组输入的工程报警值。达标后仍需试听，尤其关注音色、语调、连续性和接缝。`summary.json` 汇总错误，单项结果在 `report.json`、`stats.json`、`spectral.json` 和 `audio.wav`。时频诊断采用 512、1024、2048 点 STFT，突变标记只供听审定位。超限或推理错误会使脚本返回失败。可再单独检查已定位的分块接缝。

```powershell
& $py -B tools/golden/audio.py golden/suite/python/fp32/audio.wav "$baseline/cuda-fp32/replay.wav" --boundary 65536
```

## 新构建快速复测

保留上一步通过的完整 `-Replay` 目录及同级 `python/` 缓存。若已有多次测试，请将 `$baseline` 指向想比较的那一次。基线目录中应包含 `summary.json`、各项 `report.json` 和 `replay.wav`。替换 `$exe` 为待测程序后执行下列命令。

```powershell
$exe = '.\dist\irodori-both\irodori.exe'
$opts = @('-B','-X','utf8','tools/golden/replay.py','--reference',$ref,'--baseline',$baseline)
& $py @opts --exe $exe --plan
& $py @opts --exe $exe
$latest = Get-ChildItem golden/suite -Directory -Filter 'replay-*' | Sort-Object Name -Descending | Select-Object -First 1
$check = Join-Path 'golden/suite' $latest.Name
& $py @opts --check-existing $check | ConvertFrom-Csv | Format-Table case,exact,samples,error
```

`--plan` 在 CPU 上核对缓存、旧报告及基线文件并打印命令。`--check-existing` 只读取指定目录中的 WAV 和统计文件，输出 CSV。两者都不会启动 GPU。正常运行复用原始噪声、文本、采样参数与参考 WAV，依次启动两个后端各 10 次，无需重新运行 PyTorch 或保存逐层追踪。可用 `--backend cuda --cases fp32 bf16` 只复测部分项目，离线复核时也传入相同选择。

默认在基线目录旁创建 `replay-时间-随机串/`，可用 `--out` 改变其父目录。`run.json` 记录程序 SHA256 和任务列表。每个案例保存 `replay.wav` 与 `replay-stats.json`。新旧 Rust 的同后端 WAV 文件 SHA256 必须相同，且实际精度、后端、采样率、步数和种子必须符合预期。程序失败或检查不符时返回非零退出码。若变更内核后输出有差异，请重跑逐层回归并试听。

## 附加多句诊断

使用开发 Python 运行以下命令，在同一份 177 帧噪声下逐后端比较，不同精度各自生成 Python 参考。逐层套件以外的这个输入目前有波形超限，脚本返回 1 并保留 CSV。输出目录另选新路径可保留旧结果。可传 `--existing` 指向此前生成的六个对照文件所在目录，仅做 CPU 复核。

~~~powershell
& "$ref/build_venv/python.exe" -B -X utf8 tools/golden/passage.py --reference $ref --out golden/passage
~~~

## 实测 CSV 的区别

| 仓库记录 | 生成方式与读法 |
| --- | --- |
| [benchmarks/passage.csv](../../benchmarks/passage.csv) | 补充三句测试结果，按原短句的波形阈值给出 within_short_limits。 |
| [benchmarks/optimized.csv](../../benchmarks/optimized.csv) | 逐词元上传等改动后的 60 秒长句复测。 |
| [benchmarks/results.csv](../../benchmarks/results.csv) | `benchmarks/summarize.ps1` 汇总性能基准。按引擎、场景和时长分组，`first_ms` 为首次预热合成，`n` 为预热后计时次数，`p50_ms` 等为耗时分位数。显存和 RSS 的统计口径见 [PERFORMANCE.md](../../PERFORMANCE.md)。 |
| [benchmarks/accuracy.csv](../../benchmarks/accuracy.csv) | `results.py` 从完整套件报告导出。本次 20 项共 4,630 对数据。以 Python 为基准，`latent_*`、`audio_*`、`wav_*`、`replay_*` 依次比较最终 latent、FP32 波形、追踪 WAV 和无追踪 WAV。`exact_replay` 比较同一 Rust 程序同一后端的追踪和无追踪 WAV。`flagged_blocks` 是需听审的瞬态候选数量。 |
| [benchmarks/replay.csv](../../benchmarks/replay.csv) | `replay.py` 的新旧构建复测记录。20 项 `exact` 均为 True，表示同后端新旧 WAV 的 SHA256 一致。检查时还应确认 `error` 为空。`total_ms` 是单次引擎合成时间，`wall_s` 包含进程启动和文件写入，`peak_bytes` 是应用池活跃峰值。 |

本地完整套件目录中的 `results.csv` 若由 `results.py` 导出，对应仓库的 `accuracy.csv`。快速复测目录中自动生成的 `results.csv` 对应仓库的 `replay.csv`。两者均与性能基准表分开保存。

## 第二阶段数值诊断

以下示例沿用上文的开发解释器、参考工程和待测程序。只读原始权重和参考工程。先执行 `passage.py` 生成固定长度对照，保留其失败记录。各命令写入新目录，不覆盖旧实验。请在主维护者分配的 GPU 时段依次运行。

~~~powershell
$base = "golden/passage/bf16"
$extra = "golden/phase2/rf-bf16"
& $py -B -X utf8 tools/golden/capture_rf.py --reference $ref --base $base --out $extra --text-mlp
& $py -B -X utf8 tools/golden/ablate.py --base $base --extra $extra --backend cuda --models "$ref/models" --exe $exe --out golden/phase2/ablate-cuda
& $py -B -X utf8 tools/golden/audit_euler.py $base golden/phase2/ablate-cuda/baseline
~~~

`capture_rf.py` 只接受无参考、固定时长、默认 CFG 的 40 步文本样本。关闭 TF32，重新执行无图 Python 模型，与原始捕获的初始噪声、最终 latent、FP32 音频逐字节核对。三者任一不符时禁止拼接。输出含 40 行正余弦和时间嵌入、[72,40,1280] AdaLN 表、首步各块全部 CFG 行、条件 KV、文本与主分支注意力 Q/K/V/Y。RF K/V 只去掉完全掩蔽的键，布局为 [有效行,头数,64]。选择 `--text-mlp` 还会记录文本每层 MLP 的归一化、输入投影、门控乘积和输出投影。

`ablate.py` 每次新建进程，使用 `--tile 0` 和无图追踪，不用于性能数据。报告比较的是各注入点**覆盖之前**的 Rust 值。脚本核对 SHA256、实际注入名称和执行参数，输出每组的 `report.json`、`spectral.json`、音频和汇总 CSV。任一等长波形未满足原短句波形报警值时退出 1。注入组只用于诊断，不能作为生产路径的验收。可通过 `--modes` 选择下表中的一个或多个模式。

| 模式 | 注入位置 |
|---|---|
| baseline、embedding、text、text_layers | 不注入、初始嵌入、编码后文本、各层入口 |
| text_qkv、text_y、attn_qkv | 每层文本 QKV、文本 SDPA 输出、RF 首步主分支 QKV |
| text_norm、text_norm_y | 文本每层两处 LayerNorm，再加文本 SDPA 输出。需要带 `--text-mlp` 的补充追踪 |
| timestep、time、mods、kv、kv_mods | 正余弦、时间嵌入、调制表、文本 KV、KV 和调制表 |
| steps、step_inputs、velocity | 每步状态、再补齐 KV 和调制表、每步状态与原始速度 |
| blocks、attention | 首步所有块输入及 KV 和调制表、首步注意力输入及 KV |
| latent、decoder | 最终 latent、从 latent 到每级解码输出全部注入 |
| duration、duration_text、duration_y | 自动时长、时长预测器输入对齐、文本 SDPA 输出对齐 |
| reference | 向参考音频编码器之后注入相同 latent，仅配合短句套件的 FP32 ref 使用 |

时长模式要另传 `--base` 指向使用 `capture.py --predict` 的自动时长对照。仅比较词元、文本和时长，避免对不同长度的音频做逐点度量。若用 `duration_y`，请确保补充张量与自动时长对照来自相同的文本和精度。解码模式按层进行大文件复制，预留额外磁盘空间。参考模式不需要补充张量。

`audit_euler.py` 只在 CPU 上复核既有追踪。适用默认纯文本、线性调度、独立 CFG、40 步、无重缩放的样本。每步均取该程序自己的输入状态和速度，统计步长差分保留 FP32 或先舍入 BF16 时，复算的下一状态与实测不一致的元素数。默认要求 BF16 步长逐位一致，`--precision fp32` 要求 FP32 步长逐位一致。旧版本的 BF16 追踪会返回非零。请用未注入的追踪做此检查。

## Python SDPA 取证和单算子比较

~~~powershell
& $py -B -X utf8 tools/golden/probe_sdpa.py --reference $ref --out artifacts/phase2/probe-long.json --save-layer golden/phase2/long-rf
& $py -B -X utf8 tools/golden/bench_sdpa.py --trace golden/phase2/long-rf --out artifacts/phase2/torch1500
& $py -B -X utf8 tools/golden/bench_sdpa.py --trace $extra --out artifacts/phase2/torch177
~~~

`probe_sdpa.py` 以与 Python 压力基准相同的引擎配置运行首条长句。CPU ATen 记录给出实际选中的实现、参数形状和是否正在捕获图。包括预热和图捕获调用，不能用作图重放的内核总数或性能数据。数学模式字段记录框架设置，不说明某个卷积是否实际发出了 TF32 指令。`--save-layer` 导出首个无图预热的 RF 条件行，可与 CUDA 的 `sdpa` 示例共用。

`bench_sdpa.py` 独立指定 PyTorch 的 Efficient、Flash、cuDNN 三种 SDPA 后端。不可用时记录原始错误。默认比较 RF 第 0 层，加 `--kind text` 测文本，无法作为无掩码运行的局部窗口会被拒绝。仅测试紧凑有效键，预热 5 次，首尾同步，报告 100 次无图调用的平均墙钟微秒。参考输出取自原有完整掩码调用。结果包含布局、分支合并方式及图调度变化以外的单算子差异，不能直接换算端到端加速比。

## 候选配置与投影诊断

~~~powershell
& $py -B -X utf8 tools/golden/candidates.py --exe $exe --models "$ref/models" --backend cuda --out golden/phase2/matrix --variant default --variant dt:IRO_BF16_DT=1
& $py -B -X utf8 tools/golden/probe_projection.py --models "$ref/models" --trace $extra --out golden/phase2/projections
~~~

`candidates.py` 默认读取 `golden/suite/python/bf16`、`golden/passage/bf16` 和 `golden/natural`，可用 `--short`、`--passage` 和 `--duration` 替换。最后一组来自使用三句文本和 `--predict --precision bf16 --no-tf32` 的 `capture.py`。加 `--plan` 只在 CPU 校验输入并打印矩阵。脚本清除环境中继承的 `IRO_*` 实验开关，每个候选独立传 `--variant 名称:开关=值,开关=值`。名称限字母、数字、下划线和半角连字符。每项固定长度先执行默认分块的生产路径，再执行 `--tile 0` 的无图追踪。分别检查与 Python 的差异，另列追踪与生产路径之间的 SHA256 和 WAV 差异。时长项独立核对 Token IDs、文本编码、时长 logits、预测帧数与舍入后的长度。保留全部报告、关键张量与 WAV，加 `--keep-traces` 保留完整张量。短句报警阈值沿用 `suite.py`，任一超限返回 1。

`probe_projection.py` 取相同 BF16 输入，分别比较单分支与双分支 V 投影、不同输出类型、归约选项、逐步及合批时间表和低秩调制。可用 `--rust` 提供含 `attention_in_0` 的 Rust 追踪目录。比较前检查第一层注意力输入，禁止混用不同输入。低秩调制均从相同的 Python 时间表重新计算。候选与 Rust 的差异仍可能包含 Rust 上游时间表误差，只有在同表注入时才可解释为单独的低秩调制误差。

### 三句投影消融记录

2026-12-17，RTX 5080 Laptop，参考 PyTorch 2.10.0+cu128，BF16 主模型、FP32 DACVAE、关闭 TF32。输入为 `passage.py` 的 177 帧三句、40 步、seed 42。使用 326d60d 的投影诊断工具重新计算，对照既有 Python 逐层追踪的真实激活。下表是与参考值逐位不同的元素数。V 投影只统计首步主分支的动态 177 行，条件 KV 排除在外。

| 计算 | 行数及约定 | 不同 / 总数 |
|---|---|---:|
| V 投影 | 354 行，联合两个 CFG 分支，BF16 或 FP32 输出再舍入 | 0 / 226560 |
| V 投影 | 177 行，直接 BF16 输出，允许低精度归约 | 61291 / 226560 |
| V 投影 | 177 行，禁用低精度归约或 FP32 输出再舍入 | 85 / 226560 |
| 时间嵌入 | 逐步 1 行、逐步 2 行、40 行、80 行 | 48、39、39、41902 / 153600 |
| AdaLN 表 | 输入同一时间嵌入，逐步 1 行、逐步 2 行、40 行 | 301、443、110133 / 3686400 |
| 时间嵌入及 AdaLN 表 | 按原每步 CFG 行数重组 | 0 / 153600 和 0 / 3686400 |

最后一行按 Python 捕获的 `t_i` 张量形状选取各步结果，本组前 20 步各 2 行、后 20 步各 1 行。新捕获在 `manifest.json` 的 `cfg_rows` 中保留实际行数，投影脚本据此输出 `cfg` 行。该结果只证明这台机器和这批输入的逐位一致性，切换设备、库版本或投影形状后需重新核验。Rust 的 `bf16out` 候选用相同的首层输入得到 V 投影 69 个不同值，时间嵌入 49 个，调制表 3416 个，行数以外仍有库算法、偏置处理和舍入差异待分离。

### 首处偏差定位

`compare.py` 在比较相同长度的有限值时，额外记录逐位不同的值数 `different_values` 和第一处偏差 `first_difference`，索引从零开始。PCM 以解码后的 FP32 值比较，文件 SHA256 另报。对三句 BF16 的文字分支，先用相同 QKV 对照，再比较邻接层的前后输出。以下是上述同卡样本的不同阶段追踪。

1. CUDA Efficient 归约将第一层 SDPA 的 3166 个差异降至零，随后首个差异出现在 MLP 输出投影，10752 个元素中有 3450 个不同。改用直接 BF16 输出后，该层的 10752 个值逐位一致。
2. K8 注意力和直接 BF16 输出同时启用时，编号 0–3 的文本块均逐位一致。第 4 层注意力前的 LayerNorm 仅索引 6675 不同，Python 为 −0.236328125，Rust 为 −0.2353515625。随后 QKV 有 59 个偏差，SDPA 输出有 85 个，MLP 输入投影有 8448 个。只注入 Python 文本编码输出后，两端三个时长块、token logits 和总时长均逐位一致。
3. [PyTorch 2.10 的 CUDA LayerNorm](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/cuda/layer_norm_kernel.cu#L172-L229) 采用向量化 Welford 归约。e70251c 实验把首个偏差推迟到第 10 层的 MLP 归一化，仅索引 8399 不同。首步联合 CFG 投影的主分支动态 Q/K/V 各 226560 个值均逐位相同，条件 KV 仍受上游文本差异影响。
4. e41efad 修正跨 warp 合并时的乘加顺序。4f85a54 阶段启用 K8、直接 BF16 输出、Welford、联合 CFG、按 CFG 行数计算的时间表与 BF16 步长后，25 个文本块输出、两处时间表、首步所有 RF 块输出均逐位一致。GeGLU 仍有 7 个内部差异，未传播到块输出。自动时长与 Python 一致，为 177.433422 帧。最终速度投影仍差 3791 / 11328，该组生产 WAV 仅 8.19 dB，保留超限。

### 偏置先后与指定步追踪

~~~powershell
& $py -B -X utf8 tools/golden/capture_rf.py --reference $ref --base $base --out golden/phase2/ffn-bf16 --rf-mlp 0
& $py -B -X utf8 tools/golden/probe_projection.py --models "$ref/models" --trace golden/phase2/ffn-bf16 --out golden/phase2/bias --bias
& $py -B -X utf8 tools/golden/probe_output.py --models "$ref/models" --base $base --extra golden/phase2/ffn-bf16 --rust $rustTrace --out golden/phase2/outproj
~~~

最后一条命令要求 `$rustTrace` 指向所选步 `block_all_11` 与 Python 逐位一致的追踪目录。`capture_rf.py --step N` 支持选择第 0 至 39 步的 RF 注意力和整块追踪，仍执行全部 40 步。默认第 0 步。另存 `rf_out_norm` 和 `rf_out_proj` 供定位。可选 `--rf-mlp N` 导出指定块的三组线性权重、输入、输出和 SwiGLU 结果，按 FP32 展开原 BF16 值。该选项生成的权重仅作本机开发诊断，禁止提交或分发。

相同 BF16 三句输入的实测结果显示，不同层的偏置处理无法共用一种规则。AdaLN 升维按原 CFG 行数、FP32 加偏置后再转 BF16，与参考 3686400 个值全部一致。若在偏置前先转 BF16，则差 265410 个。首步 RF 输出的矩阵则为 354 × 1280 乘 1280 × 32。在 PyTorch 开启 BF16 低精度归约许可时，`F.linear`、带向量偏置的 `addmm`、直接 BF16 输出的 `mm` 再加 BF16 偏置都与参考速度逐位一致。保留 FP32 输出再加偏置与当时的 Rust 结果逐位一致。将 FP32 输出先转 BF16 再加偏置仍差 2164 个值。投影脚本记录归约许可和实测结果，不能据此断定 cuBLAS 选择了哪种内部算法。

在 `candidates.py` 的结果表查看 `first_velocity_diff` 和 `first_step_diff`，索引从零开始，空白表示该组逐位相同。以关闭 CFG 后的首步为例，以下命令通过 `--extra` 内的清单自动设置 `IRO_TRACE_STEP`。注入前先保存本端计算值，因此在 `out_norm` 行检查 `rf_out_norm`，在 `out_proj` 行检查 `rf_out_proj`。禁止把这些注入行当成生产数值或性能。

~~~powershell
& $py -B -X utf8 tools/golden/capture_rf.py --reference $ref --base $base --out golden/phase2/step20 --step 20
& $py -B -X utf8 tools/golden/ablate.py --models "$ref/models" --backend cuda --base $base --extra golden/phase2/step20 --out golden/phase2/step20-cuda --modes baseline step_inputs out_norm out_proj
& $py -B -X utf8 tools/golden/probe_output.py --models "$ref/models" --base $base --extra golden/phase2/ffn-bf16 --rust $rustTrace --out golden/phase2/outrows --profile-rows 25 50 100 125 160 177 200 250 354 500 750 1000 1125 1500 2250 3000
~~~

最后一条命令用首步归一化向量重复或截断至 M 行，保持权重和偏置不变。除原始 M 外，这些形状仅用于确定库调度。根据 [cuBLASLt 日志选项](https://docs.nvidia.com/cuda/archive/12.8.1/cublas/index.html#cublaslt-logging) 在导入 PyTorch 前启用日志。2026-12-17 同卡、cuBLAS 12.8.4、PyTorch 2.10.0+cu128、BF16、K=1280、N=32，`cublaslt.log` 的 `[Trace][cublasLtMatmul]` 记录如下。所有行采用算法 21、FP32 计算、BF16 输出、偏置尾处理、1 MiB 工作区上限。

| 行数 M | tile | stages | numSplitsK |
|---|---|---|---|
| 25、50、1500、3000 | 32×32 | 128×2 | 未报告拆分 |
| 750、1000、1125、2250 | 16×16 | 128×2 | 未报告拆分 |
| 100、125、160、177、250、354 | 32×32 | 128×1 | 9 |
| 200、500 | 32×32 | 128×1 | 8 |

开启低精度归约的两组拆分配置使用 `REDUCTION_SCHEME_OUTPUT_TYPE`，重复输入的输出均与 354 行 Python 原始投影逐位一致。未报告拆分的两组配置则都与禁用低精度归约的矩阵偏置 `addmm` 结果逐位相同。仅对 354 行关闭低精度归约许可时，库仍报告同一 tile、stages 和 9 个拆分，归约变为 `REDUCTION_SCHEME_COMPUTE_TYPE`。上述数据不能外推成其他显卡、库版本或任意 M 的调度规则。

### 连续扫描投影行数

第一条命令同时保存 `out_proj_weight.f32`、`out_proj_bias.f32` 和每种形状的输出，用于两端离线微测。权重、逐行结果和原始日志仅存本机。后两条命令分开执行，以便在 Python 退出、库日志写完后再生成 CSV。CSV 中 `M` 是合并 CFG 后的总行数，`N` 是输出宽度，`K` 是输入宽度。完整日志中的单条调用若缺少拆分字段，则在 CSV 中保留空白。完全缺失的调用不可推断。

~~~powershell
& $py -B -X utf8 tools/golden/probe_output.py --models "$ref/models" --base $base --extra golden/phase2/ffn-bf16 --rust $rustTrace --out golden/phase2/outbound --profile-rows @(1..768)
& $py -B -X utf8 tools/golden/probe_dit.py --models "$ref/models" --trace golden/phase2/ffn-bf16 --log golden/phase2/dit.log
& $py -B -X utf8 tools/golden/probe_dit.py --log golden/phase2/dit.log --csv golden/phase2/dit.csv
~~~

上述环境中，输出投影的 768 个结果按相同输入逐位比较，M=52–532 与原 354 行的 BF16 拆分归约一致，M=1–51、533–768 与矩阵偏置 `addmm` 禁用低精度归约时一致。日志中 M=52–192、225–416、481–491、513–532 的 `numSplitsK` 为 9，M=193–224、417–480、492–512 为 8。M=1 的算法未在直接 `cublasLtMatmul` 调用中确认。

无偏置投影扫描的 2319 条调用覆盖三个矩阵形状，每个形状逐一测 M=1–768 及 1000、1125、1500、2250、3000。下表列出报告 `REDUCTION_SCHEME_OUTPUT_TYPE` 的所有行数范围。均使用算法 21 和 stages 32×4。拆分数 4、6 对应 256×64 分块，其余对应 128×128 分块。

| 无偏置投影 | N × K | 拆分数 2 | 拆分数 3 | 拆分数 4 | 拆分数 6 |
|---|---|---|---|---|---|
| Q、K、V、gate、Wo 的矩阵形状 | 1280 × 1280 | 257–288 | 161–256 | 无 | 无 |
| MLP W1、W3 | 3680 × 1280 | 65–96 | 无 | 无 | 无 |
| MLP W2 | 1280 × 3680 | 257–288 | 161–256 | 129–160 | 97–128 |

第 20 步关闭 CFG 后，三句样例的 M 从 354 切到 177。此时 Rust 的首层注意力输入已和参考逐位一致，而动态 V 有 59712 个不同值。把同一输入与模型权重交给 PyTorch 的 177 行投影，结果与第 20 步动态 V 的 226560 个值完全一致。这一偏差出现在首个 MLP 前。

### 60 秒同噪声对照

以下命令只需首次生成一次 Python 数据。输入为 `benchmarks/long.txt`、原始模型、BF16 主干、FP32 DACVAE、固定 1500 帧、seed 42、40 步、默认独立 CFG、无参考音频、不剪尾、关闭 TF32。Python 生成与 Rust 回放分进程执行。复用前校验参数、17 个张量和整个 WAV 的 SHA256。保留首步、CFG 切换前后和末步的速度，以及对应更新前后的采样状态。完整保留 2880000 个 FP32 样本和 PCM16 波形。Rust 追踪仍使用实际分块，临时张量比较后释放，仅长期保留生产 WAV、各指标与日志。

~~~powershell
& $py -B -X utf8 tools/golden/long.py --golden golden/phase2/long60 --capture $ref
& $py -B -X utf8 tools/golden/long.py --golden golden/phase2/long60 --verify
& $py -B -X utf8 tools/golden/long.py --golden golden/phase2/long60 --models "$ref/models" --exe $exe --backend cuda --out golden/phase2/cuda-long
& $py -B -X utf8 tools/golden/long.py --golden golden/phase2/long60 --models "$ref/models" --exe $exe --backend vulkan --out golden/phase2/vk-long
~~~

`--capture` 需新目录并独占 GPU，`--verify` 仅读取文件。生产与追踪串行执行，均使用同一份噪声。结果文件 `report.json` 含 Python 与追踪、Python 与生产、追踪与生产的误差。`spectral.json` 含 512、1024、2048 点频谱、削波与瞬态检查。若统计中未明示紧凑分块策略，会检查两种可能的接缝位置并在 `candidate_compact_layouts` 标记。指标沿用 `suite.py` 的 BF16 阈值，任一超限返回非零。

### 诊断开关的范围

- `candidates.py` 和 `long.py` 先清除继承的 `IRO_*` 变量，再从 `--variant 名称:IRO_变量=值,IRO_变量=值` 设置明确候选，未指定时走编译版本默认路径。两者禁止从候选参数注入、改追踪范围或强制关图。短句及 177 帧矩阵使用无图整段解码，长句使用无图分块解码，各自另跑一次生产路径。生产结果单独与 Python 比较。
- `ablate.py` 继承后端实验选项，自行设置 `IRO_TRACE_STEP`、`IRO_TRACE_FILTER` 和临时 `IRO_INJECT_DIR`。仅用于无图归因。不得将手动注入和图优化混用。每步使用同一份 Python 输入可能掩盖前序误差，须同时查看未注入的基线。
- `probe_dit.py` 与 `probe_output.py --profile-rows` 只在各自进程内启用库日志。行数扫描重用真实输入，适合对照分段归约，不能代表该长度的完整推理。所有带追踪、剖析、导出或注入的耗时均不用于性能验收。

### 复测文本、单行投影与实际分块

~~~powershell
& $py -B -X utf8 tools/golden/capture_rf.py --reference $ref --base $base --out golden/phase2/ffn20 --step 20 --rf-mlp 0 --also golden/suite/python/bf16 golden/phase2/ffn-short 0
& $py -B -X utf8 tools/golden/capture_rf.py --reference $ref --base golden/phase2/long60 --out golden/phase2/long-blocks --blocks 2
& $py -B -X utf8 tools/golden/probe_text.py --reference $ref --golden golden/phase2/long60 --out golden/phase2/long-text
& $py -B -X utf8 tools/golden/probe_dit.py --log golden/phase2/long-text/text.log --csv golden/phase2/long-text/text.csv
& $py -B -X utf8 tools/golden/audit_mma.py --models "$ref/models" --golden golden/phase2/long-text --rust $rustLongTrace --all
& $py -B -X utf8 tools/golden/probe_gemv.py --models "$ref/models" --out golden/phase2/gemv --activations
& $py -B -X utf8 tools/golden/probe_gemv.py --out golden/phase2/gemv --check-activations golden/phase2/norm-bf16 golden/phase2/long-text
~~~

- `--also BASE OUT STEP` 在同一精度的模型上追加一个文本请求，每次重新注册并清除追踪钩子，逐次核验 noise、latent、audio。短句 0 步与三句 20 步实测均逐位通过。`--blocks 2` 只限制详细导出的块数，模型仍执行完整 40 步、12 个 RF 块。60 秒实测保存 127 个附加张量。
- `probe_text.py` 复用真实 token ID，先核验文本编码与投影结果，再扫描 M=1–256 的 7 组矩阵。输出 304 个张量及调度日志。25 层 110 行文本的 GeGLU 输出投影均为算法 21、128×64、32×6、拆分 5 路。该矩阵 M=2–16、17–29、30–128、129–160 分别报告 9、2、5、3 路，其余实测行数未拆分。包含 Wi 6144×768 在内的另 6 组均未拆分。
- `audit_mma.py` 仅在 CPU 对已知投影的数值做离线验证，要求两端输入相同。每组对齐到最大指数并保留 26 个有效位，再向零舍入为 FP32。修复前的 CUDA 对照，首层 QKV 253440 个值有 57 处差异。按 K16 顺序单累加的模拟结果与 Python 全同，每组 32 项拆为两个 K16 交错累加再相加与该次 Rust 全同。K8 单累加模拟与 Python 差 40、与 Rust 差 96。这些数据是对舍入顺序的实验判别，实际指令序列须另行验证。
- `probe_gemv.py` 生成 5 种单行矩阵、每种独立 16 次的本机测试数据。所有结果与 FP32 输出加偏置再转 BF16 一致。直接导出的权重不得分发。`--activations` 按全部 BF16 位模式检查 GELU 和 SiLU，非有限输入位置填零并排除在有效域外。以真实 Wi 激活做 GELU 查表、乘门值再舍入，25 层三句 1075200 个值、长句 8448000 个值均与实际 GeGLU 输出逐位相同。
- `benchmark.py --no-cudnn-tf32` 只关闭 PyTorch 的 cuDNN TF32 许可。每行记录 `matmul_tf32`、`cudnn_tf32` 和 `cudnn_version`。许可状态无法证明某次卷积采用何种指令，默认与关闭组应分别保存、同输入交替测量。

### 导出可提交的数值汇总

~~~powershell
& $py -B -X utf8 tools/golden/long.py --golden golden/phase2/long60 --models "$ref/models" --exe $exe --backend cuda --out golden/phase2/long-matrix --variant default --variant "compact:IRO_COMPACT_TAIL=1"
& $py -B -X utf8 tools/golden/summarize.py --run short=$suiteDir --run passage=$candidateDir --run long=golden/phase2/long-matrix --out benchmarks/numerical-check.csv
~~~

`summarize.py` 只用 CPU，按 `--run 标签=目录` 读取带 `summary.json` 的 suite 批次、带 `run.json` 的候选矩阵或单次 60 秒结果，也支持多组长句的 `results.csv` 目录。重新核对实际 WAV 的 SHA256。CSV 仅含便携标签、指标、状态和摘要值，不拷贝异常文本或本地路径。未测量项目留空，原报告超限标为 `fail`，缺少文件或 WAV 损坏标为 `incomplete`，任一情况均返回非零。长句的 `first_step_diff` 和 `first_velocity_diff` 仅指已保存步骤中的首处差异。`pcm_path` 与 `lsd_path` 分别注明 PCM 指标与频谱来源。新版 `long.py` 优先按 `last.compact_tail` 选取实际分块接缝。

### 五组独立 BF16 回归

~~~powershell
& $py -B -X utf8 tools/golden/bf16_cases.py --reference $ref --golden golden/phase2/bf16-extra --plan
& $py -B -X utf8 tools/golden/bf16_cases.py --reference $ref --golden golden/phase2/bf16-extra --capture
& $py -B -X utf8 tools/golden/bf16_cases.py --reference $ref --golden golden/phase2/bf16-extra --verify
& $py -B -X utf8 tools/golden/bf16_cases.py --reference $ref --golden golden/phase2/bf16-extra --exe $exe --out golden/phase2/bf16-eval --backend both
~~~

复用原始套件的 `ref`、`tag`、`continuation`、`caption`、`alternating` 输入，分别检查参考音频、标签时长、续写、声音和风格描述、交替 CFG。原始 20 项套件不变。附加回归固定使用 BF16 主干、FP32 DACVAE、40 步、seed 42、禁用 TF32，保留原参数、自动时长与每个用例的初始噪声。参考音频默认只读 `golden/suite/python/fp32/audio.wav`，也可通过 `--audio` 显式指定已有参考。输入指纹必须匹配。

`--plan` 和 `--verify` 仅用 CPU。首次 `--capture` 在新目录内用临时完整追踪验证后，按用例保留 30–35 个张量及 PCM16 波形，随后释放临时文件。两端回放依次运行无图整段及生产分块，核验同一噪声、条件、步状态、最终 latent、FP32 音频和两份 WAV。时长跨帧导致无法对齐时保留失败。全部指标直接调用原 `suite.compare` 与 `LIMITS["bf16"]`，同样支持 `summarize.py --run extra=golden/phase2/bf16-eval` 汇总。

文本末端定位可在 `probe_text.py` 追加 `--final-only`，仅存 9 个张量，含 final norm、两个残差投影、SiLU、主投影和残差归一化，跳过逐层导出和行数扫描。核对条件 KV 投影时使用 `probe_dit.py --models "$ref/models" --trace golden/phase2/long60 --kv --rows @(1..256) --log golden/phase2/textkv.log`，日志与 M=110、220 的主分支输入重复投影仅用于检查调度及舍入差异。

### 标签分支的完整轨迹

~~~powershell
$tag = "golden/phase2/bf16-extra/python/tag"
$extra = "golden/phase2/tag-rf"
& $py -B -X utf8 tools/golden/capture_rf.py --reference $ref --base $tag --out $extra --all-steps
& $py -B -X utf8 tools/golden/audit_euler.py $tag --extra $extra --tag --per-step
& $py -B -X utf8 tools/golden/ablate.py --models "$ref/models" --exe $exe --base $tag --extra $extra --out golden/phase2/tag-cuda --backend cuda --temporal --modes baseline steps tag_inputs
& $py -B -X utf8 tools/golden/audit_euler.py golden/phase2/tag-cuda/baseline --tag --per-step
~~~

先核对 `bf16_cases.py` 目录 `run.json` 的二进制哈希。更换二进制或后端时选择新目录。第一条命令补齐 40 次实际速度评估与 41 个步边界，重复的记录必须与基础捕获的哈希一致。索引从 0 开始。每步 CFG 行数记录于 `cfg_rows`。独立标签分支使用带标签文本、无文本、去标签文本三种条件。参考实现先应用文本差值，再应用标签与文本系数之差。默认线性调度下，该系数在第 0–11 步为 2，第 12–19 步为 −3，随后不启用两种引导。离线 `audit_euler.py --tag` 用本端记录的每步速度验证 CFG 与更新次序。注入模式 `steps` 每步固定输入，`tag_inputs` 再固定两类文本 KV 与调制表。注入后的波形只能用于误差归因。

### 指定采样步的输入投影

~~~powershell
& $py -B -X utf8 tools/golden/capture_rf.py --reference $ref --base $tag --out golden/phase2/tag11 --step 11 --rf-mlp 0 --also $tag golden/phase2/tag20 20
& $py -B -X utf8 tools/golden/replay_step.py --models "$ref/models" --backend cuda --exe $exe --base $tag --trajectory $extra --detail golden/phase2/tag11 --out golden/phase2/tag11-cuda
& $py -B -X utf8 tools/golden/audit_mma.py --models "$ref/models" --golden golden/phase2/tag11 --rust golden/phase2/tag11-cuda --input-root $extra --input step_11 --output in_proj --weight in_proj.weight --bias in_proj.bias --all
& $py -B -X utf8 tools/golden/probe_dit.py --trace $extra --models "$ref/models" --log golden/phase2/inproj.log --input step_11
& $py -B -X utf8 tools/golden/probe_dit.py --log golden/phase2/inproj.log --csv golden/phase2/inproj.csv
~~~

`replay_step.py` 只给选定步回灌一次 Python 输入。在盘的 `step_11.f32` 保留回灌前值，核验实际输入还须查 `trace.log` 与 `report.json` 的输入哈希。第 20 步的基础状态已在轻量捕获中，核验时改用 `--input-root $tag --input step_20`。两个原始 CUDA 投影在同一输入下分别差 2、1 项，各共 67,840 项。CPU 诊断显示单个 K16 累加器再加偏置符合 Python，两个交错 K16 累加器符合旧 CUDA。

RTX 5080 Laptop 上 PyTorch 2.10.0+cu128 对 BF16 32→1280 带偏置投影的 773 次记录均未拆分 K。M=1 采用算法 13，其余为算法 21。2–16 行选 16×16、128×1。17–672 行选 32×32，其中 17–51 行为 128×2，52–94、97–123、129–160 行为 64×1，其余为 32×1。673–768、1000 行选 64×64、32×6。1125、1500、2250、3000 行选 32×32、32×1。53、106、159 行的主分支复算都与标签第 11 步 Python 投影逐位一致。这些调度记录仅对应本机应用的版本与调用条件。

### 参考音频与续写

~~~powershell
$full = "golden/suite/python/continuation"
$cont = "golden/phase2/bf16-extra/python/continuation"
& $py -B -X utf8 tools/golden/audit_reference.py --base $full --rust $rustContinuation
& $py -B -X utf8 tools/golden/ablate.py --models "$ref/models" --backend vulkan --exe $exe --base $cont --extra $full --modes baseline pcm encoded reference prefix latent --out golden/phase2/continuation-diagnostic
~~~

`audit_reference.py` 仅用 CPU，支持 48 kHz 单声道 PCM16、目标 −16 LUFS、时长为 200 ms 的整数倍且不少于半秒。先核对原始采样，再分别比较两级滤波器前馈与反馈的计算次序，最后统计进入 BF16 编码器时不同的元素及四帧块。2 秒参考录音中，前馈使用融合乘加、反馈使用普通乘加与 Python 的两级输出逐位相同，归一化增益为 0.9619909525。

轻量续写可从同一参考音频的完整记录补入 `reference`，须先匹配 FP32 编码器末级和参考 latent 的哈希。各个模式独立运行，依次为不注入、输入波形、编码器末级、参考 latent、前缀状态、最终 latent。说话人条件用 `speaker` 代替 `prefix`。轻量记录缺少部分步时，不填首次偏离步数。CSV 中的 WAV 报警仅检查音频，正式验收仍查 `bf16_cases.py` 的全部检查项。

### CFG 掩码与 12 层 SDPA 复核

单请求在 `model.py` 的 `geometry` 和 `project_context` 中按相同顺序拼接键值与掩码。下表为本模型的实测宽度规则。每个分支保留整段宽度，包括中间全部被屏蔽的列。表中 T 为生成帧数，R 为参考帧数，H 为裁剪后实际保留的历史帧数。

| 顺序 | 段 | 存在时的宽度 | 缺省屏蔽宽度 |
|---|---|---|---|
| 0 | 动态帧 | T | 必需 |
| 1 | 文本 | 原词元数，启用标签分支时取与去标签词元数的较大值 | 必需 |
| 2 | 说话人 | 1 个汇总词元加 ceil(R/4) | 2 |
| 3 | 声音描述 | 含 `Voice: ` 前缀的词元数 | 4 |
| 4 | 风格描述 | 含 `Style: ` 前缀的词元数 | 4 |
| 5 | 前文音频 | ceil(H/4)，位置为 0、4、8 等，目标起点按帧计 | 1 |

缺省描述长度由 `tokenizer.py` 对空描述仍编码前缀得到，数值仅适用于本词表。空声纹为一个汇总词元和一个占位块。实际原始套件每段有效数与宽度可用下述 `--suite` 复算。短句主分支宽度为 50、2、2、4、4、1，共 63 行，有效 52 行。声纹参考为 39、2、14、4、4、1，共 64 行，有效 55 行。双描述为 50、2、2、7、7、1，共 69 行，有效 66 行。续写为 48、6、2、4、4、13，共 77 行，有效 67 行。

`rf.py` 的 independent 模式先放完整条件，再按文本、说话人、声音、风格、标签依次选择当前生效的分支。普通 drop 只把对应的掩码段置零。说话人噪声模式保留有效掩码，替换其状态。标签分支改用去标签文本并在右侧补零到共享宽度。前文音频不随 CFG 丢弃。alternating 在本步生效的条件间轮换，标签项随文本轮次。参考音频与声音描述互斥。上述规则来自 `conditions.py`、`model.py` 和 `rf.py`，套件覆盖其中部分组合。

~~~powershell
$rf = "golden/phase2/cont-rf"
& $py -B -X utf8 tools/golden/capture_rf.py --reference $ref --base $cont --out $rf --all-steps
& $py -B -X utf8 tools/golden/audit_masks.py --suite golden/suite/python --rf $rf --full $full
~~~

第一条命令额外用每层真实 Q/K/V 做两次单分支对照，均不参与模型前向。第一次保留原掩码，第二次去除屏蔽列并保持偏置跨度按 8 对齐。以下操作用独立 PowerShell 会话执行，逐层回灌时在 `feed` 目录保留输入，结束后关闭该会话，防止注入变量污染正式测试。

~~~powershell
$dst = "golden/phase2/cont-qkv-vk"
$feed = New-Item -ItemType Directory -Path "$dst/feed" -ErrorAction Stop
Copy-Item -LiteralPath "$cont/prefix.f32" -Destination $feed
$names = foreach ($i in 0..11) {
    foreach ($k in @("q","k","v")) {
        Copy-Item -LiteralPath "$rf/attn_${k}_$i.f32" -Destination $feed
        "attn_${k}_$i"
    }
    "attn_y_$i"
}
$cfg = (Get-Content "$cont/manifest.json" -Raw | ConvertFrom-Json).args
$env:IRO_INJECT_DIR = $feed.FullName
$env:IRO_TRACE_FILTER = $names -join ","
& $exe synthesize --models "$ref/models" --backend vulkan --dtype bf16 --seed 42 --steps 40 --no-trim --text $cfg.text --trace $dst --tile 0 --output "$dst/audio.wav" --noise "$cont/noise.f32" --continuation-wav $cfg.continuation_wav --original-text $cfg.original_text > "$dst/stats.json" 2> "$dst/trace.log"
& $py -B -X utf8 tools/golden/audit_masks.py --rf $rf --full $full --rust $dst --injected --expect compact
~~~

`audit_masks.py` 只在 CPU 上检查。启用 `--injected` 会核对 37 份注入文件哈希与日志。磁盘上的 Q/K/V 是注入前快照。只注入前缀时省去 `--injected`，仅输入完全一致的层可用于算子归因。旧 Vulkan 使用 `--expect compact`，验证保留真实掩码位置的候选用 `--expect dense`。与 Python 复算相比，原始位置的 12 层共 737,280 项全部相同，去掉第 54 至 63 列后差 14,390 项，其中首层差 1,192 项。逐层回灌后旧 Vulkan 与紧排结果全部一致。只回灌前缀时首层 Q/K/V 全等，第 1 至 11 层已受前序漂移影响。该实验只覆盖本次续写第 0 步主分支，不能代替无注入的完整音频验收。

### 前缀编码器的 1996 维投影

~~~powershell
& $py -B -X utf8 tools/golden/audit_mma.py --golden $rf --models "$ref/models" --prefix
& $py -B -X utf8 tools/golden/probe_dit.py --trace $rf --models "$ref/models" --prefix --rows @(1..160) --log golden/phase2/prefix-rows.log
& $py -B -X utf8 tools/golden/probe_dit.py --log golden/phase2/prefix-rows.log --csv golden/phase2/prefix-rows.csv
& $py -B -X utf8 tools/golden/audit_mma.py --golden $rf --models "$ref/models" --prefix --w2 golden/phase2/prefix-rows.m17.f32 --widths 0 400 416 448 512
~~~

仅第二条命令使用 GPU。第一条命令可选 `--export-weights`，将三个 BF16 权重展开为 FP32 小端测试文件，仅存于本地 Golden 下。首层实测 M=13，W1 和 W3 均以 K16、单一累加器复现 25,948 个元素。W2 的 9,984 个元素中，沿 K 不分段时差 3,045 项，每 256 项把部分和舍入 BF16、FP32 合计后再舍入时全等。独立的 960 次调度日志中，K=1996、N=768 的 M=2–16、17–128、129–160 行分别由算法 23 分为 8、5、3 路；反向形状为算法 23 不分段。分段数本身不能证明切点，其他行数需用对应输出复算。行数扫描的 W2 重复使用首层输入，其余五种形状使用常量输入。该扫描不测推理性能。
