# 工程记录
已初始化本地 main。参考项目、权重头、采样路径及 DACVAE 实际层序已核查。当前在实现解析和两套设备接口。待验证全流程与数值差。
M1 实测通过两个单元测试和原始权重集成检查，覆盖 1027 + 317 张量及日语分词。
M2 CUDA 和 Vulkan 单算子测试已通过。Vulkan 同步在 Intel 核显做了基础测试。Golden 捕获脚本已生成日文 2 秒 40 步 FP32 和 BF16 参考数据。
组件对照：2 s FP32 こんにちは，Rust CUDA 文本条件最大绝对误差 7.153e-7，直接解码相同 latent 波形 SNR 69.35 dB、余弦 0.999999942。小块与整段 max 3.576e-7。PCM16 编码与参考音频测试通过。已修正分块测试覆盖层追踪文件的问题，需重跑。
Vulkan 在 RTX 5080 Laptop 上通过 40 步同噪声 2 秒端到端。关闭 Python cuDNN TF32 后，FP32 波形 SNR 为 CUDA 113.24 dB、Vulkan 110.67 dB。已实测参考音频路径（39 帧），默认 cuDNN 对照有明显 latent 偏差，需验证关闭 TF32 的参考编码。
M7 本机 CUDA 实测两轮启动和退出，单轮七个作业，覆盖 HTTP WAV、ID 下载、NDJSON、分句流、WebSocket 正常结束和取消。支持 WAV 和 PCM。
