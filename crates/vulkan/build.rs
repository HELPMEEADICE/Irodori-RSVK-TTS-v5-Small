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
        let status = Command::new(&compiler)
            .args(["-V", "--target-env", "vulkan1.1", "-o"])
            .arg(&dest)
            .arg(&path)
            .status()
            .expect("Vulkan build needs glslangValidator (or set GLSLANG_VALIDATOR to its path)");
        assert!(
            status.success(),
            "GLSL compilation failed: {}",
            path.display()
        );
    }
}
