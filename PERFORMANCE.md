# 性能记录
本机 RTX 5080 Laptop，16303 MiB，WDDM 621.47，CUDA Toolkit 13.3，MSYS2 Rust 1.100 GNU x64。
参考 PERFORMANCE.md 的 60 秒中位 2.208 秒、预留约 5.1 GiB 是 Python 历史值。Rust 对比必须记录输入、精度、步数及同步时机。
CUDA 首条端到端对照：こんにちは，2 秒 96000 点，40 步，固定噪声来自同精度 Python seed 42。FP32 latent SNR 116.74 dB，波形 69.35 dB；BF16 latent SNR 37.42 dB，波形 30.95 dB。未启用 Flash。
