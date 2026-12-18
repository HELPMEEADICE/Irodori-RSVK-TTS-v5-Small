use std::{env, fs, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=GLSLANG_VALIDATOR");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let compiler = env::var_os("GLSLANG_VALIDATOR").unwrap_or_else(|| "glslangValidator".into());
    for entry in fs::read_dir("shaders").unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|p| p.to_str()) != Some("comp") {
            continue;
        }
        let dest = out.join(path.file_name().unwrap()).with_extension("spv");
        let mma = path.ends_with("vae_linear.comp")
            || path.ends_with("vae7.comp")
            || path.ends_with("mma.comp")
            || path.ends_with("mma16.comp")
            || path.ends_with("short.comp")
            || path.ends_with("short_split.comp")
            || path.ends_with("mlp_gate.comp")
            || path.ends_with("mlp_down.comp")
            || path.ends_with("mlp_cta.comp")
            || path.ends_with("attn_proj.comp")
            || path.ends_with("attention_mma.comp");
        let api = if mma { "vulkan1.2" } else { "vulkan1.1" };
        if path.ends_with("mlp_cta.comp") {
            let wide = out.join("mlp_cta64.spv");
            let status = Command::new(&compiler)
                .args(["-V", "--target-env", api, "-DPANEL64=1", "-o"])
                .arg(&wide)
                .arg(&path)
                .status()
                .expect("unable to compile K64 CTA");
            if !status.success() {
                fs::write(wide, []).unwrap();
            }
        }
        if path.ends_with("adaln.comp") {
            let status = Command::new(&compiler)
                .args(["-V", "--target-env", api, "-DPACK_ADALN=1", "-o"])
                .arg(out.join("adaln_pack.spv"))
                .arg(&path)
                .status()
                .expect("unable to compile packed AdaLN");
            assert!(status.success(), "packed AdaLN compilation failed");
        }
        let status = Command::new(&compiler)
            .args(["-V", "--target-env", api, "-o"])
            .arg(&dest)
            .arg(&path)
            .status()
            .expect("Vulkan build needs glslangValidator (or set GLSLANG_VALIDATOR to its path)");
        if mma && !status.success() {
            println!("cargo:warning=BF16 cooperative matrix unavailable with this GLSL compiler, building generic Vulkan GEMM");
            fs::write(&dest, []).unwrap();
            continue;
        }
        assert!(
            status.success(),
            "GLSL compilation failed: {}",
            path.display()
        );
    }
}
