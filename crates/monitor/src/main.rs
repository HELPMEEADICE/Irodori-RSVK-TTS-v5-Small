use clap::Parser;
use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use serde_json::Value;
use std::{
    collections::VecDeque,
    io,
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};
mod ipc;
mod ui;

#[derive(Parser)]
#[command(about = "Read-only Irodori inference monitor")]
struct Options {
    /// Start the sibling service with inherited pipes. Pass serve arguments after --.
    #[arg(long, conflicts_with = "url")]
    launch: bool,
    #[arg(last = true, requires = "launch")]
    serve_args: Vec<std::ffi::OsString>,
    #[arg(long, default_value = "http://127.0.0.1:9880")]
    url: String,
    #[arg(long,default_value_t=1000,value_parser=clap::value_parser!(u64).range(250..=60000))]
    interval: u64,
    #[arg(long,default_value="en",value_parser=["en","zh"])]
    lang: String,
}
#[derive(Default)]
struct App {
    data: Value,
    rows: VecDeque<Value>,
    queue: VecDeque<u64>,
    page: u8,
    offset: usize,
    paused: bool,
    help: bool,
    error: String,
    zh: bool,
}
fn n(v: &Value) -> u64 {
    v.as_u64().unwrap_or(0)
}
fn f(v: &Value) -> f64 {
    v.as_f64().unwrap_or(0.)
}
impl App {
    fn waiting(&self) -> u64 {
        n(&self.data["pending"]).saturating_sub(u64::from(self.data["inference_busy"] == true))
    }
    fn update(&mut self, mut v: Value) {
        if v["session"] != self.data["session"] {
            self.rows.clear();
            self.queue.clear();
            self.offset = 0;
        }
        if let Value::Array(rows) = v["history"].take() {
            for row in rows {
                if self.rows.len() == 256 {
                    self.rows.pop_front();
                }
                self.rows.push_back(row);
                if self.offset > 0 {
                    self.offset = (self.offset + 1).min(self.rows.len() - 1);
                }
            }
        }
        self.data = v;
        if self.queue.len() == 60 {
            self.queue.pop_front();
        }
        self.queue.push_back(self.waiting());
        self.error.clear();
    }
}
fn fetch(agent: &ureq::Agent, url: &str) -> Result<Value, Box<dyn std::error::Error>> {
    let bytes = agent
        .get(url)
        .call()?
        .body_mut()
        .with_config()
        .limit(512 * 1024)
        .read_to_vec()?;
    let v: Value = serde_json::from_slice(&bytes)?;
    if !v["session"].is_u64() || !v["history"].is_array() {
        return Err("Expected /monitor API".into());
    }
    Ok(v)
}
enum Input {
    Key(Event),
    Data(Result<Value, String>),
    Stop,
    Exited,
}
fn run(term: &mut ratatui::DefaultTerminal, opt: Options) -> io::Result<()> {
    let (send, recv) = mpsc::channel();
    let keys = send.clone();
    thread::spawn(move || {
        while let Ok(ev) = event::read() {
            if keys.send(Input::Key(ev)).is_err() {
                return;
            }
        }
        let _ = keys.send(Input::Stop);
    });
    let mut service = if opt.launch {
        Some(ipc::Service::start(&opt.serve_args, send.clone())?)
    } else {
        None
    };
    let (request, urls) = mpsc::sync_channel::<String>(1);
    if !opt.launch {
        let send = send.clone();
        thread::spawn(move || {
            let agent: ureq::Agent = ureq::Agent::config_builder()
                .proxy(None)
                .max_redirects(0)
                .timeout_global(Some(Duration::from_secs(3)))
                .build()
                .into();
            for url in urls {
                if send
                    .send(Input::Data(fetch(&agent, &url).map_err(|e| e.to_string())))
                    .is_err()
                {
                    break;
                }
            }
        });
    }
    let mut a = App {
        zh: opt.lang == "zh",
        ..Default::default()
    };
    let mut next = Instant::now();
    let mut busy = false;
    let mut retry = 1;
    let mut dirty = true;
    loop {
        if dirty {
            term.draw(|frame| ui::draw(frame, &a, &opt))?;
            dirty = false;
        }
        let msg = if busy || a.paused {
            recv.recv().unwrap_or(Input::Stop)
        } else {
            match recv.recv_timeout(next.saturating_duration_since(Instant::now())) {
                Ok(x) => x,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
                Err(_) => {
                    if let Some(child) = &mut service {
                        if let Err(e) =
                            child.poll(n(&a.data["session"]), n(&a.data["jobs_finished"]))
                            && e.kind() != io::ErrorKind::BrokenPipe
                        {
                            return Err(e);
                        }
                    } else {
                        let url = format!(
                            "{}/monitor?session={}&since={}",
                            opt.url.trim_end_matches('/'),
                            n(&a.data["session"]),
                            n(&a.data["jobs_finished"])
                        );
                        if request.send(url).is_err() {
                            break;
                        }
                    }
                    busy = true;
                    continue;
                }
            }
        };
        match msg {
            Input::Stop => break,
            Input::Exited => {
                if !service.as_mut().unwrap().restart()? {
                    break;
                }
                service = Some(ipc::Service::start(&opt.serve_args, send.clone())?);
                a = App {
                    zh: a.zh,
                    ..Default::default()
                };
                busy = false;
                next = Instant::now();
            }
            Input::Data(result) => {
                busy = false;
                if a.paused {
                    continue;
                }
                let delay = match result {
                    Ok(v) => {
                        retry = 1;
                        let idle =
                            v["pending"] == 0 && v["jobs_finished"] == a.data["jobs_finished"];
                        a.update(v);
                        if idle {
                            opt.interval.max(2000)
                        } else {
                            opt.interval
                        }
                    }
                    Err(e) => {
                        a.error = e;
                        retry = (retry * 2).min(10);
                        opt.interval.max(retry * 1000)
                    }
                };
                next = Instant::now() + Duration::from_millis(delay);
            }
            Input::Key(Event::Key(k)) if k.kind != KeyEventKind::Release => match k.code {
                KeyCode::Char('q' | 'Q') => break,
                KeyCode::Char('c') if k.modifiers.contains(KeyModifiers::CONTROL) => break,
                KeyCode::Char(c @ '1'..='3') => {
                    a.page = c as u8 - b'1';
                    a.help = false;
                }
                KeyCode::Char('p' | 'P') => {
                    a.paused = !a.paused;
                    next = Instant::now();
                }
                KeyCode::Char('r' | 'R') => next = Instant::now(),
                KeyCode::Char('?') => a.help = !a.help,
                KeyCode::Esc => a.help = false,
                KeyCode::Down => a.offset = (a.offset + 1).min(a.rows.len().saturating_sub(1)),
                KeyCode::Up => a.offset = a.offset.saturating_sub(1),
                KeyCode::Home => a.offset = 0,
                _ => continue,
            },
            Input::Key(Event::Resize(..)) => (),
            _ => continue,
        }
        dirty = true;
    }
    Ok(())
}
fn main() -> io::Result<()> {
    let opt = Options::parse();
    if !opt.url.starts_with("http://")
        || opt.url.contains(['?', '#', '@'])
        || opt.url.chars().any(char::is_control)
    {
        return Err(io::Error::other("Expected http://host:port"));
    }
    let mut term = ratatui::try_init()?;
    let result = run(&mut term, opt);
    ratatui::restore();
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn cursor_reset_and_queue() {
        let mut a = App::default();
        for id in 1..=300 {
            a.update(json!({"session":1,"history":[{"id":id}],"pending":3,"inference_busy":true}));
        }
        assert_eq!((a.rows.len(), a.queue.len(), a.waiting()), (256, 60, 2));
        assert_eq!(a.rows[0]["id"], 45);
        a.update(json!({"session":2,"history":[],"pending":0,"inference_busy":true}));
        assert!(a.rows.is_empty());
        assert_eq!(a.waiting(), 0);
    }
    #[test]
    fn render_all_sizes() {
        let opt = Options::parse_from(["monitor"]);
        let mut a = App::default();
        for (w, h) in [(60, 16), (76, 22), (116, 34)] {
            let mut term =
                ratatui::Terminal::new(ratatui::backend::TestBackend::new(w, h)).unwrap();
            for zh in [false, true] {
                a.zh = zh;
                let row = json!({"samples":48000,"total_ms":50,"ok":true,"id":1});
                a.update(json!({"last":row,"history":[row],"session":1,"backend":"cuda"}));
                for page in 0..3 {
                    a.page = page;
                    term.draw(|frame| ui::draw(frame, &a, &opt)).unwrap();
                    if w >= 76 {
                        let buf = term
                            .backend()
                            .buffer()
                            .content
                            .iter()
                            .map(|c| c.symbol())
                            .collect::<String>();
                        assert!(buf.contains(["20.00×", "0.0500", "TF32"][page as usize]));
                    }
                }
            }
        }
    }
}
