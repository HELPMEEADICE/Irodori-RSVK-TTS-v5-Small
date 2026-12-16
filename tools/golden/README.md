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
