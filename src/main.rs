use anyhow::{ensure, Result};
use clap::{Parser, Subcommand};
use irodori::{
    audio,
    engine::{devices, Engine, Reference, Request},
};
use serde_json::{json, Value};
use std::{fs, path::PathBuf};
#[derive(Parser)]
#[command(version, about = "Native Irodori v5 Small inference")]
struct Opt {
    #[arg(long, global = true)]
    backend: Option<String>,
    #[arg(long, global = true)]
    models: Option<PathBuf>,
    #[arg(long, global = true, default_value_t = 0)]
    device: usize,
    #[arg(long,global=true,value_parser=["fp32","bf16","fp16"])]
    dtype: Option<String>,
    /// Decoder math. Auto selects TF32 on supported CUDA GPUs, FP32 elsewhere.
    /// Experimental fp16_acc32 is available on supported CUDA and Vulkan devices with BF16.
    #[arg(long, global = true, value_parser = ["auto", "fp32", "tf32", "fp16_acc32"])]
    decoder_math: Option<String>,
    #[arg(long, global = true, default_value_t = 6144)]
    budget_mib: usize,
    #[arg(long, global = true, default_value_t = 4096)]
    tile: usize,
    #[arg(long, global = true)]
    trace: Option<PathBuf>,
    #[arg(long, global = true, default_value = "config.yaml")]
    config: PathBuf,
    #[command(subcommand)]
    command: Action,
}
#[derive(Subcommand)]
enum Action {
    Devices,
    Synthesize {
        #[arg(long)]
        text: String,
        #[arg(long, default_value = "test.wav")]
        output: PathBuf,
        #[arg(long)]
        seconds: Option<f64>,
        #[arg(long)]
        seed: Option<u64>,
        #[arg(long, alias = "num-steps")]
        steps: Option<usize>,
        #[arg(long)]
        reference_audio: Vec<PathBuf>,
        #[arg(long)]
        continuation_wav: Option<PathBuf>,
        #[arg(long)]
        original_text: Option<String>,
        #[arg(long)]
        noise: Option<PathBuf>,
        #[arg(long)]
        voice_caption: Option<String>,
        #[arg(long)]
        style_caption: Option<String>,
        #[arg(long)]
        no_trim: bool,
        #[arg(long)]
        params: Option<String>,
    },
    Benchmark {
        #[arg(long, default_value = "こんにちは。今日はいい天気ですね。")]
        text: String,
        #[arg(long, default_value = "1,5,10,20,30,45,60", value_delimiter = ',')]
        seconds: Vec<f64>,
        #[arg(long, default_value_t = 3)]
        runs: usize,
        #[arg(long, default_value_t = 1)]
        warmup: usize,
        #[arg(long)]
        reference_audio: Option<PathBuf>,
        #[arg(long)]
        mixed: bool,
        /// Diagnostic check after GPU readback. Do not use for formal timings.
        #[arg(long)]
        verify_hashes: bool,
        /// External noise file, or directory of <seconds>.f32 files for mixed runs.
        #[arg(long)]
        noise: Option<PathBuf>,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    Serve {
        #[arg(long)]
        bind: Option<String>,
        #[arg(long, hide = true)]
        monitor_ipc: bool,
    },
}
fn main() -> Result<()> {
    let o = Opt::parse();
    if matches!(o.command, Action::Devices) {
        println!("{}", devices());
        return Ok(());
    }
    let cfg: Value = if o.config.exists() {
        serde_yaml::from_slice(&fs::read(o.config)?)?
    } else {
        json!({})
    };
    let model = &cfg["model"];
    let root = o
        .models
        .or_else(|| std::env::var_os("IRODORI_MODELS").map(PathBuf::from));
    let folder = |field: &str, default: &str| {
        if let Some(root) = &root {
            return root.join(default);
        }
        if let Some(dir) = model[field].as_str() {
            return PathBuf::from(dir);
        }
        PathBuf::from(model["directory"].as_str().unwrap_or("models")).join(default)
    };
    let main_dir = folder("path", "Irodori-TTS-v5-Small");
    let codec_dir = folder("codec_path", "Semantic-DACVAE-Japanese-32dim");
    let backend = o
        .backend
        .as_deref()
        .or(model["device"].as_str())
        .unwrap_or("auto");
    let dtype = o
        .dtype
        .as_deref()
        .or(model["dtype"].as_str())
        .unwrap_or("bf16");
    ensure!(
        o.tile <= 65536 && (256..=131072).contains(&o.budget_mib),
        "invalid tile or budget"
    );
    let dtype = match dtype {
        "float32" => "fp32",
        "bfloat16" => "bf16",
        "float16" => "fp16",
        d => d,
    };
    let mut e = Engine::open_strict(
        &main_dir,
        &codec_dir,
        backend,
        o.device,
        dtype,
        o.budget_mib,
        o.tile,
        o.trace,
    )?;
    let config_math = || match model.get("decoder_math") {
        Some(value) => value
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("model.decoder_math must be a string")),
        None => Ok("auto"),
    };
    let requested = match o.decoder_math.as_deref() {
        Some(mode) => mode,
        None if e.backend_name() != "cuda" => config_math()?,
        None => match std::env::var("IRO_CUDA_TF32").as_deref() {
            Ok("1") => "tf32",
            Ok("0") => "fp32",
            Err(std::env::VarError::NotPresent) => config_math()?,
            _ => anyhow::bail!("IRO_CUDA_TF32 must be 0 or 1"),
        },
    };
    match requested {
        "auto" => e.set_decoder_tf32(e.supports_decoder_tf32())?,
        "tf32" => e.set_decoder_tf32(true)?,
        "fp32" => e.set_decoder_tf32(false)?,
        "fp16_acc32" => e.enable_fp16_decoder()?,
        _ => anyhow::bail!("invalid model.decoder_math"),
    }
    let decoder = e.decoder_math();
    eprintln!(
        "setup {:.2} ms (weights loaded on demand), decoder math {decoder}",
        e.setup_ms
    );
    match o.command {
        Action::Devices => unreachable!(),
        Action::Synthesize {
            text,
            output,
            seconds,
            seed,
            steps,
            reference_audio,
            continuation_wav,
            original_text,
            noise,
            voice_caption,
            style_caption,
            no_trim,
            params,
        } => {
            let mut r: Request = serde_json::from_str(params.as_deref().unwrap_or("{}"))?;
            r.text = text;
            r.seconds = seconds.or(r.seconds);
            r.seed = seed.or(r.seed).or(cfg["inference"]["seed"].as_u64());
            if let Some(n) = steps.or(cfg["inference"]["num_steps"].as_u64().map(|n| n as usize)) {
                r.sampler.num_steps = n;
            }
            if !reference_audio.is_empty() {
                r.reference_audio = Some(Reference::Files(reference_audio))
            }
            r.voice_caption = voice_caption.or(r.voice_caption);
            r.style_caption = style_caption.or(r.style_caption);
            r.continuation_wav = continuation_wav.or(r.continuation_wav);
            r.original_text = original_text.or(r.original_text);
            if no_trim {
                r.trim_tail = false
            }
            let y = e.synth(&r, noise.as_deref())?;
            fs::write(output, audio::wav(&y)?)?;
            println!("{}", e.info());
        }
        Action::Benchmark {
            text,
            seconds,
            runs,
            warmup,
            reference_audio,
            mixed,
            verify_hashes,
            noise,
            seed,
        } => {
            ensure!(runs > 0 && !seconds.is_empty(), "no benchmarks");
            for group in 0..if mixed { 1 } else { seconds.len() } {
                let mut metrics = vec![];
                for i in 0..warmup + runs {
                    let sec = seconds[if mixed { i % seconds.len() } else { group }];
                    let req = Request {
                        text: text.clone(),
                        seed: Some(seed + i as u64),
                        seconds: Some(sec),
                        trim_tail: false,
                        reference_audio: reference_audio.clone().map(Reference::File),
                        ..Default::default()
                    };
                    let file = noise
                        .as_ref()
                        .filter(|p| p.is_dir())
                        .map(|p| p.join(format!("{sec}.f32")));
                    let y = e.synth(&req, file.as_deref().or(noise.as_deref()))?;
                    ensure!(y.len() == (sec * 48000.) as usize, "length mismatch");
                    let mut info = e.info();
                    if verify_hashes {
                        use sha2::{Digest, Sha256};
                        info["last"]["diagnostic"] = json!(true);
                        info["fp32_sha256"] = json!(format!(
                            "{:x}",
                            Sha256::digest(bytemuck::cast_slice::<f32, u8>(&y))
                        ));
                        info["wav_sha256"] =
                            json!(format!("{:x}", Sha256::digest(audio::wav(&y)?)));
                    }
                    info["warmup"] = json!(i < warmup);
                    info["seconds"] = json!(sec);
                    println!("{info}");
                    if i >= warmup {
                        metrics.push(e.last["total_ms"].as_f64().unwrap())
                    }
                }
                metrics.sort_by(f64::total_cmp);
                let quant = |q: f64| metrics[((q * runs as f64).ceil() as usize).saturating_sub(1)];
                let median = (metrics[(runs - 1) / 2] + metrics[runs / 2]) / 2.;
                println!(
                    "{}",
                    json!({"median_ms":median,"p95_ms":quant(0.95),"p99_ms":quant(0.99),"runs":runs,"mixed":mixed,"seconds":seconds[group],"codec_math":decoder})
                );
            }
        }
        Action::Serve { bind, monitor_ipc } => {
            let bind = bind.unwrap_or_else(|| {
                format!(
                    "{}:{}",
                    cfg["server"]["host"].as_str().unwrap_or("127.0.0.1"),
                    cfg["server"]["port"].as_u64().unwrap_or(9880)
                )
            });
            if model["warmup"] == true {
                e.synth(
                    &Request {
                        text: "こんにちは！".into(),
                        seed: Some(42),
                        ..Default::default()
                    },
                    None,
                )?;
            }
            if serve(e, &bind, &cfg, monitor_ipc)? {
                std::process::exit(75);
            }
        }
    }
    Ok(())
}
mod server;
mod stream;
use server::serve;
mod compressed;
mod emotion;
