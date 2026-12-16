# 开发约定
恢复时先读 PROGRESS.md、ARCHITECTURE.md、PERFORMANCE.md 和 git status / log。
参考 Python 目录和原始权重只读。禁止提交模型、音频、个人配置及生成缓存。
最终推理只使用 Rust 和原生 GPU 后端。不能用缩短音频、减少步数或 CPU 算子回退改善数据。
主维护者负责共享接口、模型编排、编解码、API、测试排程及分阶段中文 Git 提交。
三名子任务分别维护 crates/weights 与 tools/golden、crates/cuda、crates/vulkan。测试 GPU 前向主维护者排队。
使用稳定 Rust，cargo test --workspace，cargo build --release。单后端使用 --no-default-features --features cuda 或 vulkan。
优化须保留前后同输入对照，计时先同步 GPU。
