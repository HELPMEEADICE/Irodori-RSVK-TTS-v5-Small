//! Optional offline PTX embedding for portable releases. The compiler runs
//! on the build host only. No CUDA driver or hardware is needed at build time.
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use std::{env, fs, path::PathBuf};

fn main() {
    println!("cargo:rustc-check-cfg=cfg(embedded_ptx)");
    println!("cargo:rerun-if-env-changed=IRO_CUDA_EMBED_PTX");
    println!("cargo:rerun-if-changed=kernels/ops.cu");
    println!("cargo:rerun-if-changed=kernels/flash.cu");
    if env::var("IRO_CUDA_EMBED_PTX").as_deref() != Ok("1") {
        return;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    for arch in ["compute_75", "compute_80"] {
        let image = compile_ptx_with_opts(
            concat!(
                include_str!("kernels/ops.cu"),
                "\n",
                include_str!("kernels/flash.cu")
            ),
            CompileOptions {
                arch: Some(arch),
                name: Some("ops.cu".into()),
                fmad: Some(false),
                ..Default::default()
            },
        )
        .expect("compile embedded PTX");
        fs::write(out.join(format!("{arch}.ptx")), image.to_src()).expect("write embedded PTX");
    }
    println!("cargo:rustc-cfg=embedded_ptx");
}
