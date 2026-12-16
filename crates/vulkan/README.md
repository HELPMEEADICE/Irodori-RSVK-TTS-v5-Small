# Vulkan 后端

## 独立构建与回归

构建时需要可执行的 `glslangValidator`，也可以将环境变量 `GLSLANG_VALIDATOR` 指向它的完整路径。
`build.rs` 生成的 SPIR-V 直接嵌入二进制。运行时只需对应厂商的 Vulkan 驱动与系统加载器。

在工作区根目录执行以下命令。GPU 回归和微基准会占用选中的设备，二者应串行运行。

```powershell
cargo test -p iro-vulkan --lib
cargo test -p iro-vulkan --test compute -- --ignored --nocapture
cargo test -p iro-vulkan --test conv7 -- --ignored --nocapture
$env:IRO_VULKAN_DEVICE = "1"
cargo test -p iro-vulkan --test compute -- --ignored --nocapture
Remove-Item Env:IRO_VULKAN_DEVICE
cargo run --release -p iro-vulkan --example profile
$env:IRO_VULKAN_NO_MMA = "1"
cargo run --release -p iro-vulkan --example profile
Remove-Item Env:IRO_VULKAN_NO_MMA
```

第二次回归适用于有两张 GPU 的机器。可用 `irodori devices` 查询编号。微基准固定使用设备 0，先预热一次，再记录七次独立提交并等待 fence 的中位耗时。它包含 CPU 录制和提交，不含管线初始化、上传和结果回读。输出校验和仅用于快速检查，误差断言在 `tests/compute.rs`。

## 计算路径

- 通用路径要求 Vulkan 1.1、计算队列、四个 storage buffer 绑定、128 个工作组线程和至少 16 KiB 工作组共享内存。枚举时排除 CPU 设备，优先独显。每个张量须满足该设备的 `maxStorageBufferRange`，超限会返回错误。
- 权重从用户提供的 FP32 字节上传。主模型的线性层可在 GPU 上按最近偶数舍入打包 BF16，每个 32 位字存两个权重。通用路径展开为 FP32 并用 FP32 累加。模型显式控制需要舍入的中间激活，DACVAE 保持 FP32。
- 对支持 BF16 协作矩阵的设备，查询驱动扩展、特性、子组大小和实际矩阵形状。当前使用 32 线程子组和 16×16×16 的 BF16 输入、FP32 累加。输出宽度须是 64 的倍数，内积长度须是 16 的倍数。设备、构建期编译器或张量形状不满足要求时使用通用计算着色器。单行及单通道线性层单独走矩阵向量乘法。
- SDPA 每次读入 16 个键值，用在线 softmax 累积最大值、分母和加权值，FP32 计算，不分配完整分数矩阵。支持 32 线程子组和 shuffle 的 NVIDIA 设备可在寄存器保存查询，每个工作组处理 32 个查询。Intel 核显实测该变体数值不符，其余厂商统一使用共享内存处理 16 个查询。设置 `IRO_VULKAN_NO_SHUFFLE=1` 可禁用前者。
- 可选 FP16 模式用 GLSL 显式实现 IEEE 最近偶数舍入，权重和激活仍在 GPU 上处理，使用通用着色器、FP32 累加。FP16 与 BF16 范围不同，请分别校验精度。
- 初始噪声按每个标量一个子序列计算 Philox4x32-10 和 Box-Muller。用 `IRO_VULKAN_NOISE_GOLDEN` 指定 seed 42 的 Python CUDA FP32 初始噪声绝对路径时，`compute` 额外比较该噪声文件（最多 48000 个值）。设备数值精度、高斯变换和 CUDA 设备原生调度会影响逐位一致性，跨后端逐层验证使用同一份初始噪声。
- DACVAE 残差中的 7 点卷积用共享内存直接从输入加载膨胀窗口，使用和展开后 GEMM 相同的 FP32 累加顺序。设置 `IRO_VULKAN_NO_CONV7=1` 可强制使用 im2col 路径。在算子测试中设置 `IRO_VULKAN_PROFILE=1` 可对 5 组实际通道和膨胀系数进行对照，计时为连续 7 次算子调用并等待 fence 的平均耗时。
- 64 MiB 显存页按设备要求对齐并子分配，释放时合并相邻空闲区。超过 32 MiB 的张量单独分配。主程序维护跨请求的张量池。本后端的显存页、32 MiB 主机暂存区和驱动开销不包含在逻辑张量字节数中。若支持 `VK_EXT_memory_budget`，`driver_memory` 返回设备本地堆的进程用量估计与动态预算，单位为字节。集显通常使用共享系统内存。
- 普通命令每批最多 1024 条，批内独立描述符集在 fence 完成后复用。采样阶段可将固定地址、固定形状的调度序列录制到二级命令缓冲区。期间若发生主机传输或释放张量，取消录制。每段最多 8192 个算子，只保留一份当前可执行图，上一份在其最后的提交完成后释放。设置 `IRO_NO_GRAPH=1` 可以关闭上层图复用。
- 在 RTX 5080 Laptop 和 Intel RaptorLake-S Mobile 上运行过算子测试。AMD 与其他厂商尚未实测。端到端验证和音质差异以项目根目录的验证记录为准。
