# 开发约定

- 恢复时先读 PROGRESS.md、ARCHITECTURE.md、PERFORMANCE.md，检查 git status -sb、git log --oneline 和 git remote -v。保留未提交工作。本仓库只做本地中文阶段提交，未授权不推送。
- Python 参考项目和原始权重只读。Python 仅用于对照、生成 Golden 与开发测试。运行时只使用 Rust 和原生 GPU，禁止 CPU 回退核心计算，禁止缩短、降步数或降采样率改善数据。任何精度变化都要有同噪声逐层和 WAV 对照。大文件、私有路径、模型、生成音频、Golden、缓存、target 和 dist 不入库，保留 Cargo.lock。
- 由主维护者负责共享接口、模型编排、编解码、API、集成、测试排程与 Git。按用户要求由三名子任务分别维护 crates/weights 与 tools/golden、crates/cuda、crates/vulkan。先约定算子签名和所有权。GPU 测试必须向主维护者排队，禁止各后端同时跑性能测试。
- Windows 使用稳定版 Rust x64 和 Cargo。双端构建运行 ./scripts/build.ps1 -Backend both。单端将 both 换为 cuda 或 vulkan。开发环境 CUDA 13.3、Vulkan glslangValidator。单端使用 --no-default-features --features cuda 或 vulkan，不要在单端检验时用 --workspace 引入另一个后端。
- 先运行 cargo fmt --all -- --check、cargo-clippy clippy --workspace --all-targets --offline -- -D warnings 和 ./scripts/test.ps1 -CheckModels。GNU 工具链本机用 cargo-clippy 防止 rustup 子命令误切 MSVC。设置 IRODORI_MODELS 或在根目录准备 models。./scripts/test.ps1 -GPU 需要实卡并执行接缝回归。组件追踪及回放见 tools/golden/README.md。
- 所有计时必须等待 GPU，追踪日志不用于性能数据。区分应用池、后端工作区、驱动查询及系统工作集，注明硬件、步数、精度、输入和代码版本。版本改动后用独立输出目录，保留旧结果。发布前运行 tools/smoke-package.ps1 和 tools/api/smoke.py 并校验 ZIP 内容。
- 第二阶段恢复时补读 OPTIMIZATION.md、PROFILING.md、NUMERICAL_VALIDATION.md。正式长句用 benchmarks/stress.ps1 的 long 场景，诊断事件、时间戳及追踪均需关闭。
- 版本 15f7524 的完整矩阵用 benchmarks/acceptance.ps1 串行生成。固定可执行文件和新输出目录，不在测量期间覆盖该文件。long 使用 benchmarks/long.txt，standard 使用短文本，二者分别比较。每次升级核对生产回放及追踪，特别检查 BF16 标签、续写和三句时长。

- 15f7524 为全矩阵对照，9109bdc 起在验证通过的设备默认启用跨请求回收。修改缓存或地址时运行 ./benchmarks/check-reuse.ps1 -Out <新目录>，核对发生实际回收及两种 SHA256。--verify-hashes 的记录属于诊断，勿纳入正式计时。初始模型检查与双端单独构建规则不变。

- 用户已授权 CUDA 解码默认按能力启用 TF32 乘法，保留 FP32 存储和累加。严格基线显式指定 --decoder-math fp32，不能只设 --dtype fp32。对比必须同时标明 codec_math 和 decoder_tf32_scope。验收包括原阈值回归、接缝、生产回放与实际试听。
