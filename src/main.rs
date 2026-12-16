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
    #[arg(long,global=true,value_parser=["fp32","bf16"])]
    dtype: Option<String>,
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
        #[arg(long)]
        noise: Option<PathBuf>,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    Serve {
        #[arg(long)]
        bind: Option<String>,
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
    let root = o.models.unwrap_or_else(|| {
        std::env::var_os("IRODORI_MODELS")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(model["directory"].as_str().unwrap_or("models")))
    });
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
    let mut e = Engine::open(
        &root,
        backend,
        o.device,
        dtype != "fp32",
        o.budget_mib,
        o.tile,
        o.trace,
    )?;
    eprintln!("setup {:.2} ms (weights loaded on demand)", e.setup_ms);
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
                    let y = e.synth(&req, noise.as_deref())?;
                    ensure!(y.len() == (sec * 48000.) as usize, "length mismatch");
                    let mut info = e.info();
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
                    json!({"median_ms":median,"p95_ms":quant(0.95),"p99_ms":quant(0.99),"runs":runs,"mixed":mixed,"seconds":seconds[group]})
                );
            }
        }
        Action::Serve { bind } => {
            let bind = bind.unwrap_or_else(|| {
                format!(
                    "{}:{}",
                    cfg["server"]["host"].as_str().unwrap_or("127.0.0.1"),
                    cfg["server"]["port"].as_u64().unwrap_or(9880)
                )
            });
            serve(e, &bind)?
        }
    }
    Ok(())
}
use tiny_http::{Header, Response, Server};
fn serve(mut e: Engine, bind: &str) -> Result<()> {
    let server = Server::http(bind).map_err(|e| anyhow::anyhow!("{e}"))?;
    let stopping = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let shutdown = stopping.clone();
    ctrlc::set_handler(move || shutdown.store(true, std::sync::atomic::Ordering::Release))?;
    eprintln!("http://{bind}");
    while !stopping.load(std::sync::atomic::Ordering::Acquire) {
        let Some(mut req) = server.recv_timeout(std::time::Duration::from_millis(200))? else {
            continue;
        };
        let response = (|| -> Result<_> {
            let path = req.url().split('?').next().unwrap_or_default();
            let status = match path {
                "/healthz" | "/health" | "/stats" => Some(e.info()),
                "/devices" => Some(devices()),
                "/" | "/v1/irodori/synthesize" | "/v1/audio/speech" => None,
                _ => return Ok(Response::from_data(b"not found".to_vec()).with_status_code(404)),
            };
            let (mime, bytes) = if let Some(o) = status {
                ("application/json", serde_json::to_vec(&o)?)
            } else {
                use std::io::Read;
                let mut body = vec![];
                req.as_reader().take(1_048_577).read_to_end(&mut body)?;
                ensure!(body.len() <= 1_048_576, "request too large");
                let r: Request = serde_json::from_slice(&body)?;
                let y = e.synth(&r, None)?;
                ("audio/wav", audio::wav(&y)?)
            };
            Ok(Response::from_data(bytes)
                .with_header(Header::from_bytes("Content-Type", mime).unwrap()))
        })()
        .unwrap_or_else(|err| {
            Response::from_data(json!({"detail":err.to_string()}).to_string().into_bytes())
                .with_status_code(400)
        });
        if let Err(err) = req.respond(response) {
            eprintln!("HTTP: {err}")
        }
    }
    Ok(())
}
