# CUDA 后端

使用 cudarc 动态加载 Driver API 与 cuBLAS，在单个私有流上执行。所有卷积、权重归一化、类型转换、采样、噪声生成都由 GPU 完成。模型层保持时间轴在前的连续布局。权重投影使用行主序 X[m,k]、W[n,k]，按列主序 Wᵀ X 交给 cuBLAS。DACVAE 始终用 FP32 计算，未请求 TF32 快速数学模式。

## 构建和运行

常规构建在开机加载 CUDA 后端时通过 NVRTC 按设备架构编译。发行版可在构建机上提前编译 PTX 并嵌入程序。此时目标机器需要支持生成 PTX 版本的驱动、cuBLAS 和 cuBLASLt 动态库。CUDA 13.3 Windows 版本对应 cublas64_13.dll、cublasLt64_13.dll。常规版本另需 nvrtc64_130_0.dll、nvrtc-builtins64_133.dll。编译器和发行包不依赖 CUDA 头文件、cuDNN 或 PyTorch。

~~~powershell
$env:IRO_CUDA_EMBED_PTX = '1'
cargo build --release --no-default-features --features cuda
cargo test --release -p iro-cuda -- --ignored --nocapture --test-threads=1
~~~

测试需要显卡，nvrtc_build 单测总需要 NVRTC。显卡测试建议 SM80 或更新。可设置 IRO_CUDA_TEST_NOISE 指向参考程序使用 seed 42、50 帧、FP32 生成的 noise.f32，进行全量逐位比较。若设置 IRO_CUDA_PROFILE=1，conv 和 projections 测试会额外用长句形状测量一组重复调用的同步平均时间。

## 精度与优化

- SM80 及更新架构可使用 BF16，SM75 混合精度选择 FP16，显式 FP16 也可在更新的 GPU 使用。混合精度权重在 GPU 上打包，激活在关键位置取整后以 FP32 暂存。投影用 16 位输入与权重、32 位累加。FP16 的指数范围小于 BF16，长文本或特殊输入需要额外校验。
- 参考注意力拆为两次按头批处理的 GEMM 和一次稳定 softmax，按查询分片，保留全部合法键。IRO_CUDA_FLASH=1 可在 BF16 下改用内嵌的 64×64 分块 Tensor Core 内核，包含局部掩码与尾块处理。在线 softmax 及 BF16 概率舍入会产生数值差异。
- 流采样的 CUDA Graph 先记录已实际执行的 GPU 指令，再通过捕获重复提交的方式建立图。编排层负责更新固定地址的时间和步长，且须保证各个重放之间不读写图内部临时缓冲。每个实例最多保留一张图。释放存储、修改精度或扩展工作区时图失效。IRO_NO_GRAPH=1 可关闭图路径。
- 投影输入打包只占一个可复用工作区。Q、K、V 或 MLP 读取同一份激活时省去重复打包。写入原 ID、上传、释放、进入或离开图、工作区改作其他用途时都会清空复用标记。IRO_CUDA_REUSE_X=0 可用于对照。
- 七核残差卷积按 dilation 分相，重排为连续窗口。每次 SGEMM 只计算每隔七个位置的一组输出，七次调用覆盖全体时间点。跨块直接从原始输入读取感受野，只有真正的音频边界补零。默认在 96、192、384 通道且时间与通道乘积至少 2097152 的层使用。IRO_CUDA_CONV7=0 强制常规 im2col，设为 1 可在所有兼容层尝试。
- CUDA 工作区用于投影输入打包、注意力分片和七核卷积。七核卷积分支临时空间限制在 64 MiB，与其它分支共用同一分配。工作区随最大需求增长，按二次幂取整。主模型池统计不含后端工作区。CUDA 默认池 used、reserved 及其历史峰值包含异步分配的工作区，仍可能遗漏 cuBLAS 自管显存。驱动 free 与 total 也会受其他进程影响。
