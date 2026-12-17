# Irodori RSVK TTS v5 Small

[![License: GPL v3](https://img.shields.io/badge/License-GPL%20v3-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-stable-orange?logo=rust)](https://www.rust-lang.org/)
[![Platform](https://img.shields.io/badge/platform-Windows%20x64-0078D6?logo=windows)](#从源码构建)
[![CUDA](https://img.shields.io/badge/GPU-CUDA-76B900?logo=nvidia&logoColor=white)](crates/cuda/README.md)
[![Vulkan](https://img.shields.io/badge/GPU-Vulkan-AC162C?logo=vulkan)](crates/vulkan/README.md)
[![Audio](https://img.shields.io/badge/audio-48%20kHz-8A2BE2)](#推理选项)

**默认解码**　`model.decoder_math` 默认是 `auto`。支持 TF32 的 NVIDIA CUDA 设备会自动使用 TF32 乘法，保留 FP32 累加和存储。Vulkan、较早 CUDA 设备和设置了 `NVIDIA_TF32_OVERRIDE=0` 的环境使用严格 FP32。旧配置若写了 `fp32` 会继续生效，改成 `auto` 即可启用自动选择。

**切换方式**　给合成、服务或基准命令加 `--decoder-math fp32` 可恢复严格解码，加 `--decoder-math auto` 可覆盖旧配置。显式 `--decoder-math tf32` 在不支持时返回错误。优先顺序为命令行、CUDA 环境变量 `IRO_CUDA_TF32=0/1`、配置文件。通过启动日志、`/healthz` 或推理统计的 `codec_math` 和 `decoder_tf32_scope` 核查实际选择。主模型 BF16 允许全部适用的解码卷积使用 TF32，主模型 FP32 只对后两级残差卷积启用。若要两者都用严格 FP32，请同时指定 `--dtype fp32 --decoder-math fp32`。

**CUDA 混合解码（实验）**　使用 `--backend cuda --dtype bf16 --decoder-math fp16_acc32` 或配置 `model.decoder_math: fp16_acc32`。仅启用 SM 12.0，要求 cuBLASLt 通过 HMMA、FP16 输入、FP32 累加和矩阵布局检查。默认仍按能力启用 TF32。严格对照请显式指定 `--decoder-math fp32`。见[同噪声实测](PERFORMANCE.md)。

**Vulkan 混合解码（实验）**　使用 `--backend vulkan --dtype bf16 --decoder-math fp16_acc32`，也可以将 `model.decoder_math` 设为 `fp16_acc32`。仅在已验证的 RTX 5080 Laptop 参考调度且驱动支持 FP16 协作矩阵时可用。不支持时显式报错。仅改变 VAE 解码中部分卷积的乘法精度，FP32 累加，音频可能与严格解码有细微差异。Vulkan 的 `auto` 仍为严格 FP32。见[性能](PERFORMANCE.md)和[同噪声对照](NUMERICAL_VALIDATION.md)。

**第二阶段实测**　Windows x64、RTX 5080 Laptop、BF16、40 步、48 kHz、不剪尾，固定 60 秒长句，预热 3 次测 10 次，计至完整波形回读。[发行代码 `01420b1`](benchmarks/phase2-tf32-auto.csv) 的 CUDA 自动 TF32 中位 1.475 秒，Vulkan 严格 FP32 中位 2.952 秒。此前严格 FP32 解码版 `9109bdc` 的 CUDA 为 1.766 秒。TF32 对照 Python 同噪声长句的 PCM SNR 为 66.88 dB，存在可测的波形差异。见[性能与显存](PROFILING.md)、[优化记录](OPTIMIZATION.md)和[同噪声验证](NUMERICAL_VALIDATION.md)。

Rust 原生单机日语语音合成。主模型和 DACVAE 可分别走 CUDA 或 Vulkan 构建的同一条推理路径。运行时无需 Python、PyTorch、网络或权重转换程序。Windows x64 为本次验证平台。当前性能与误差见 [PERFORMANCE.md](PERFORMANCE.md)，实现范围见 [PROGRESS.md](PROGRESS.md)。

**精度提示**　固定 seed 不保证跨设备噪声一致。旧版[三句超限记录](benchmarks/passage.csv)已保留。实测设备双端 BF16 参考路径现均预测 177.433422 帧，自动取 177，固定同噪声的最终潜变量与 Python 逐位相同。参考音频和续写仍可能因编码舍入及条件掩码产生差异。详见[逐项验证](benchmarks/phase2-validation.csv)。需要更高精度时可用 `--dtype fp32`，耗时和显存都会增加。

## GitHub Actions 构建与下载

在 Actions 选择 **Build portable packages**，点击 **Run workflow**。完成后在 Artifacts 中按后端、系统和架构直接下载所需的 `.7z`，每个包都有独立下载项。发布 Release（含预发布）时，工作流会为对应标签重新构建，全部成功后上传 10 个独立的 `.7z` 和 `SHA256SUMS`。重跑会替换同名附件。

| 平台 | x86_64 | ARM64 |
| --- | --- | --- |
| Windows | cuda、vulkan、both | vulkan |
| Linux | cuda、vulkan、both | cuda、vulkan、both（CUDA 使用 SBSA） |

包名如 `irodori-both-linux-arm64.7z`。各包请分别解压，按下文准备模型。Linux 解压后执行 `chmod +x irodori irodori-monitor start-*.sh`，再运行对应的 `./start-cuda.sh`、`./start-vulkan.sh` 或合并版的 `./start-auto.sh`。直接调用 Linux CUDA 命令行时请用 `LD_LIBRARY_PATH="$PWD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./irodori devices` 加载随包库。

**Rust and CUDA checks** 在推送、拉取请求和手动运行时执行格式、Cargo 和 Clippy 检查。含 CUDA 的目标使用 NVRTC 编译内核。ARM64 由 x86_64 主机交叉编译。CI 校验解压后的文件摘要，在 x86_64 上另测 `--help`，实卡推理仍需单独验收。

## 从便携目录开始

解压后在含有 irodori.exe 的目录运行。双后端包的 CUDA 路径需要能加载 CUDA 13.3 PTX 的驱动和随包的 cuBLAS、cuBLASLt。Vulkan 单后端包只需支持相关 Compute 特性的显卡驱动。请先运行 devices 确认编号。默认选择 CUDA，初始化失败时尝试 Vulkan。指定后端后不会切换到另一后端。

~~~powershell
.\irodori.exe devices
.\irodori.exe synthesize --backend cuda --text "こんにちは。今日はいい天気ですね。" --seed 42 --output test.wav
.\irodori.exe synthesize --backend vulkan --device 0 --text "また明日。" --seconds 2 --no-trim --output vk.wav
.\irodori.exe synthesize --backend cuda --reference-audio test.wav --text "元気ですか。" --output clone.wav
.\irodori.exe serve --backend auto
~~~

双击 start-auto.cmd、start-cuda.cmd 或 start-vulkan.cmd 即可在单个窗口启动监控和本地服务。单后端包只带对应启动器。按 Q 或 Ctrl+C 同时关闭监控及其启动的服务。启动器会切到程序目录。命令行的相对路径以当前工作目录为准。参考声音请使用有权使用的录音。

### 原始模型目录

压缩包不含模型。将下列文件原样放到程序旁，或用 `--models D:\models`、环境变量 `IRODORI_MODELS` 指定同样的根目录。程序只映射原始文件，运行时请勿替换它们。版本及 SHA-256 见 [models-lock.json](models-lock.json)。

~~~text
models/
  Irodori-TTS-v5-Small/
    model.safetensors
    tokenizer/tokenizer.json
    tokenizer/tokenizer_config.json
  Semantic-DACVAE-Japanese-32dim/
    weights.pth
~~~

也支持 config.yaml 中分别配置 model.path 和 model.codec_path 两个目录。命令行模型根目录优先级最高，其次是环境变量。服务默认监听 127.0.0.1:9880，无身份验证，请保持仅本机访问。

## 推理选项

- 默认 BF16 主模型、FP32 编码、自动选择解码乘法精度、40 步 RF、独立 CFG、线性调度。可选 `--dtype fp32` 或 `--dtype fp16`。CUDA SM75 混合精度使用 FP16。统计输出的 dtype 表示实际精度。所有模型算子都在 GPU 上执行。
- 不指定秒数时走时长预测。默认检测末尾平坦 latent。固定长度回归请同时使用 `--seconds 60 --no-trim`。每帧 1,920 点，每秒 25 帧，单段上限 60 秒。续写须同时提供 `--continuation-wav` 和 `--original-text`，保留至少 1 秒的历史位置预算。
- 支持多次传入 `--reference-audio`、声音描述 `--voice-caption`、风格 `--style-caption`。优先使用单声道 WAV 或 FLAC。MP3、Ogg Vorbis、M4A/AAC 取决于容器及编码，AAC 可能保留编码延迟与尾部填充。
- `--steps` 指定步数。`--params` 接收其他采样字段的 JSON，例如 `'{"cfg_scale_text":3.0,"duration_scale":1.1}'`。`--noise` 只接收与目标帧数匹配的小端 FP32 原始矩阵 [T,32]。同一整数种子不保证跨驱动逐位相同。
- `--budget-mib 6144` 限制应用池的请求字节，不限制驱动、上下文及后端内部工作区。`--tile 4096` 是末两级前的分块宽度。`--tile 0` 禁用两级分块，仅用于短音频数值检查。长音频整段计算可能超出存储缓冲范围或显存。
- `--trace DIR` 保存大量 FP32 中间结果，禁用采样图重放。不得用追踪耗时评价性能。建议仅在独立目录中检查短句。
- 默认不开启 CUDA 实验性 Flash。环境变量 `IRO_CUDA_FLASH=1` 和 `IRO_CUDA_FLASH=pv16` 分别选择两种不同的注意力精度路径。`IRO_NO_GRAPH=1` 或 `IRO_NO_TABLE=1` 可单独关闭采样图或调制表。详细限制见 [CUDA](crates/cuda/README.md) 与 [Vulkan](crates/vulkan/README.md)。

## HTTP 和实时输入

~~~powershell
$body = @{text="おはようございます。"; seed=42; num_steps=40} | ConvertTo-Json
Invoke-WebRequest http://127.0.0.1:9880/v1/irodori/synthesize -Method Post -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body)) -OutFile api.wav
Invoke-RestMethod http://127.0.0.1:9880/healthz
~~~

### 只读终端监控

启动脚本默认运行 irodori-monitor，使用系统匿名管道连接同目录的 irodori 子进程。状态栏显示 IPC 和实际监听地址。原有 HTTP、WebSocket 合成接口保持可用。脚本参数会透传给 serve，例如 `start-auto.cmd --bind 127.0.0.1:9881`。服务收到本地重启请求时由监控重新拉起。关闭窗口后管道断开，服务在当前推理结束后退出。`irodori serve` 仍可独立运行。已有独立服务时直接运行监控程序即可使用 HTTP 连接，默认连接本机 9880 端口，不经过代理。建议使用 100×28 或更大的窗口，最低 76×22。

~~~powershell
# 单窗口启动（中文）
.\irodori-monitor.exe --lang zh --launch -- --backend auto
# 仅连接已有服务
.\irodori-monitor.exe --url http://127.0.0.1:9880 --interval 3000
~~~

Linux 使用 `./irodori-monitor`，源码可单独运行 `cargo run --release -p irodori-monitor -- --lang zh`。默认英文，中文模式保留部分技术字段的英文名。按 1/2/3 切换总览、历史、设备，↑/↓ 浏览记录，Home 返回最新，P 暂停轮询，R 刷新，? 帮助，Q 在连接已有服务时只退出监控，启动脚本模式下同时关闭子进程。默认间隔 1000 毫秒，空闲至少 2 秒，断线自动退避。只读取已有统计快照，显存数据随任务结束更新。

速度图按任务绘制，队列图最多显示最近 60 次采样。历史时间从服务启动起算，最多保留 256 个推理任务，分句可能产生多个任务。倍率按 48 kHz 原始样本时长除以推理耗时计算，不含排队、封装及网络时间。P50/P95 只统计窗口内成功任务。CUDA 的驱动用量及总量来自设备查询，Vulkan 为堆用量估计及预算，不能与应用池相加。

| 路径 | 用途 |
| --- | --- |
| GET /healthz、/stats、/devices | 队列、最近一次推理、显存统计、可用设备 |
| GET /monitor | 只读状态和任务历史。传入上次返回的 session 和 since=上次 jobs_finished 可增量读取，服务重启后返回当前窗口 |
| POST /v1/irodori/synthesize、GET 或 POST / | text、seed、seconds、num_steps、reference_audio、voice_caption、style_caption 等，返回 48 kHz 单声道 WAV、PCM、FLAC、Ogg Vorbis 或 MP3 |
| POST /v1/audio/speech | input 模式直接输出，兼容 text 模式的音频 ID 或 24 kHz NDJSON |
| GET /v1/voices、GET 或 POST /change_refer | 读 voices 子目录的 voice.json 及设置默认参考 |
| WS /api-ws/v1/realtime | session.update、input_text_buffer.append、session.finish、response.cancel |
| GET 或 POST /control | 本机可发 `{"command":"exit"}` 或 `{"command":"restart"}` |

非流式请求可用 `response_format` 或 `media_type` 选择 `wav`、`pcm`、`flac`、`ogg`、`mp3`。speech 的 text 模式仅支持 WAV，使用 `GET /v1/audio/{id}` 下载 24 kHz 音频。预设按请求刷新，配置项 `voices.default_voice` 选择默认名称，`audio.format` 和 `audio.speed` 设置输出默认值。显式 `style_caption` 优先于 emotion_text、emotion、emo_text、instructions、instruct。常见中文情绪短语转为日语，未识别的整句原样传递。

流式模式按文本短语依次完成 40 步推理，再发送该段。原生接口使用 `stream:true`，可设 `response_format:"pcm"`。多段 WAV 只发送一次头，读取到 EOF。WebSocket 客户端需响应 ping。取消在单段推理完成后检查。当前不提供 LoRA、离线声纹文件或多候选输出。HTTP 变速采用原生 WSOLA，与 FFmpeg atempo 的采样点有差异。服务启动时映射权重，首次使用各模块时按需上传，model.warmup 可启用预热。

## 从源码构建

使用 64 位 Rust Stable 和 Cargo。Windows 本机采用 MSYS2 UCRT64 GNU 工具链。Vulkan 构建需 glslangValidator，CUDA 开发构建运行时需 CUDA 13.3 NVRTC 和 cuBLAS。发行脚本在编译时嵌入 PTX 或 SPIR-V。

~~~powershell
cargo build --locked --release
cargo build --locked --release --no-default-features --features vulkan
cargo build --locked --release --no-default-features --features cuda
.\scripts\build.ps1 -Backend both -Zip
.\scripts\test.ps1 -CheckModels
.\scripts\test.ps1 -GPU
.\target\release\irodori.exe benchmark --backend cuda --seconds 1,5,10,20,30,45,60 --runs 3
.\benchmarks\stress.ps1 -Backend vulkan -Case long
~~~

使用 `-ModelSource .\models` 可把原始模型复制到新建的便携目录，不写入 ZIP。只在本机保留测试音频和 Golden。开发期 Python 对照见 [数值测试](tools/golden/README.md)。源码的架构与缓冲复用说明见 [ARCHITECTURE.md](ARCHITECTURE.md)。

## 许可证与模型

本项目源码以 [GNU GPL v3.0](LICENSE) 发布。原始模型权重不包含在仓库或发行 ZIP 中，其使用与分发需遵循各自上游条款：[Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) 和 [Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim)。上游许可证文本保留在 [licenses](licenses/)；第三方依赖亦有各自的许可条款。
