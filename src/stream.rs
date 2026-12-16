//! Phrase-level streaming for the non-causal RF model. A committed phrase
//! is always synthesized in full. Only legacy NDJSON/WS use 24 kHz audio.
use anyhow::{bail, ensure, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};
use std::{collections::VecDeque, time::Duration};
use tiny_http::{Header, ReadWrite, Request, Response};
use tungstenite::{
    handshake::derive_accept_key,
    protocol::{Role, WebSocketConfig},
    Message, WebSocket,
};

fn split(text: &str, flush: bool) -> (Vec<String>, String) {
    let chars: Vec<_> = text.chars().collect();
    let mut rest = &chars[..];
    let mut phrases = Vec::new();
    let stop = |c: char| "。！？!?；;\n".contains(c);
    while !rest.is_empty() {
        let mut end = None;
        for (i, &c) in rest.iter().take(40).enumerate() {
            let next = rest.get(i + 1);
            if stop(c) {
                let mut j = i + 1;
                while rest.get(j).is_some_and(|&x| stop(x)) {
                    j += 1;
                }
                while rest.get(j).is_some_and(|&x| "」』”".contains(x)) {
                    j += 1;
                }
                end = Some(j);
                break;
            }
            if (c == '.' && next.is_none_or(|x| x.is_whitespace()))
                || (i >= 6 && "、，,".contains(c) && !next.is_some_and(|x| x.is_numeric()))
            {
                end = Some(i + 1);
                break;
            }
        }
        let n = match end {
            Some(n) if n <= 40 => n,
            _ if rest.len() >= 40 => rest[12..40]
                .iter()
                .rposition(|&c| c == ' ')
                .map_or(40, |i| i + 13),
            _ if flush => rest.len(),
            _ => break,
        };
        let phrase = rest[..n].iter().collect::<String>();
        if phrase.chars().any(char::is_alphanumeric) {
            phrases.push(phrase.trim().to_owned());
        }
        rest = &rest[n..];
    }
    (phrases, rest.iter().collect())
}

pub fn segment(text: &str) -> Vec<String> {
    split(text, true).0
}

/// First 21 taps of the symmetric default scipy.signal.resample_poly(1,2)
/// filter. firwin(41, 0.5, window=("kaiser", 5.0)) rounded to FP32.
#[allow(clippy::excessive_precision)]
fn downsample(samples: &[f32]) -> Vec<f32> {
    const K: [f32; 21] = [
        -7.1589711e-19,
        -0.00105145876,
        1.85429988e-18,
        0.00250896672,
        -3.49414532e-18,
        -0.00489483448,
        5.60645111e-18,
        0.00855655875,
        -8.09101339e-18,
        -0.0139899729,
        1.07811321e-17,
        0.0220231209,
        -1.34596778e-17,
        -0.0343401805,
        1.58846008e-17,
        0.055288285,
        -1.78202067e-17,
        -0.100930199,
        1.90692974e-17,
        0.316700339,
        0.500258744,
    ];
    (0..samples.len())
        .step_by(2)
        .map(|i| {
            let mut y = 0.;
            for j in i.saturating_sub(20)..(i + 21).min(samples.len()) {
                y += samples[j] * K[20 - j.abs_diff(i)];
            }
            y
        })
        .collect()
}

pub fn pcm24(samples: &[f32]) -> Result<Vec<u8>> {
    let mut data = irodori::audio::wav(&downsample(samples))?;
    data.drain(..44);
    Ok(data)
}

pub fn ndjson(samples: &[f32]) -> Result<Vec<u8>> {
    let data = STANDARD.encode(pcm24(samples)?);
    let mut bytes = serde_json::to_vec(&json!({"output":{"audio":{"data":data}}}))?;
    bytes.push(b'\n');
    Ok(bytes)
}

#[derive(Default)]
struct Input {
    pending: String,
    ready: VecDeque<String>,
    total: usize,
    count: usize,
    finished: bool,
    cancelled: bool,
}

impl Input {
    fn flush(&mut self, force: bool) -> Result<()> {
        let (phrases, tail) = split(&self.pending, force);
        self.pending = tail;
        self.count += phrases.len();
        ensure!(self.count <= 128, "Too many phrases");
        self.ready.extend(phrases);
        Ok(())
    }

    fn accept(&mut self, event: Value) -> Result<()> {
        match event["type"].as_str() {
            Some("response.cancel" | "session.cancel") => self.cancelled = true,
            _ if self.finished => bail!("Session already finished"),
            Some("session.finish") => self.finished = true,
            Some("input_text_buffer.append") => {
                let text = event["text"].as_str().context("Expected text")?;
                self.total += text.chars().count();
                ensure!(self.total <= 4096, "Session exceeds 4096 characters");
                self.pending.push_str(text);
            }
            _ => bail!("Expected text or session.finish"),
        }
        self.flush(self.finished)
    }
}

type Socket = WebSocket<Box<dyn ReadWrite + Send>>;

fn send(ws: &mut Socket, event: Value) -> Result<()> {
    ws.send(Message::Text(event.to_string().into()))?;
    Ok(())
}

fn read(ws: &mut Socket) -> Result<Value> {
    loop {
        match ws.read()? {
            Message::Text(data) => return Ok(serde_json::from_str(&data)?),
            Message::Ping(_) => ws.flush()?,
            Message::Pong(_) => continue,
            _ => bail!("Expected WebSocket text message"),
        }
    }
}

/// tiny_http exposes one blocking duplex stream. A ping marks a boundary
/// in the peer's send queue. Read all earlier events (especially cancel)
/// before delivering audio or committing the remaining text.
fn drain(ws: &mut Socket, input: &mut Input) -> Result<()> {
    let token = (input.total as u64).to_be_bytes();
    ws.send(Message::Ping(token.to_vec().into()))?;
    loop {
        match ws.read()? {
            Message::Text(data) => {
                // Even after cancellation, consume the pong to our ping.
                // Dropping the socket with unread bytes can reset TCP on
                // Windows before response.done reaches the client.
                if !input.cancelled {
                    input.accept(serde_json::from_str(&data)?)?;
                }
            }
            Message::Pong(bytes) if bytes.as_ref() == token => return Ok(()),
            Message::Pong(_) => continue,
            Message::Ping(_) => ws.flush()?,
            _ => bail!("Expected WebSocket text message"),
        }
    }
}

fn session(ws: &mut Socket, mut synth: impl FnMut(&str, &Value) -> Result<Vec<f32>>) -> Result<()> {
    send(
        ws,
        json!({"type":"session.created","session":{"capabilities":{
            "continuous_text_to_audio":true,"streaming_granularity":"phrase"
        }}}),
    )?;
    let update = read(ws)?;
    let settings = &update["session"];
    ensure!(
        update["type"] == "session.update"
            && settings["continuous"] == true
            && settings["response_format"] == "pcm"
            && settings["sample_rate"] == 24000,
        "Expected continuous 24 kHz PCM session"
    );
    send(ws, json!({"type":"session.updated","session":settings}))?;
    let mut input = Input::default();
    while !input.cancelled {
        if let Some(phrase) = input.ready.pop_front() {
            let samples = synth(&phrase, settings)?;
            drain(ws, &mut input)?;
            if !input.cancelled {
                let delta = STANDARD.encode(pcm24(&samples)?);
                send(ws, json!({"type":"response.audio.delta","delta":delta}))?;
            }
        } else if input.finished {
            break;
        } else if input.pending.trim().chars().count() >= 8 {
            let before = input.total;
            std::thread::sleep(Duration::from_millis(350));
            drain(ws, &mut input)?;
            if before == input.total {
                input.flush(true)?;
            }
        } else {
            input.accept(read(ws)?)?;
        }
    }
    let status = if input.cancelled {
        "cancelled"
    } else {
        "completed"
    };
    send(
        ws,
        json!({"type":"response.done","response":{"status":status}}),
    )?;
    send(ws, json!({"type":"session.finished"}))?;
    Ok(())
}

pub fn websocket(req: Request, synth: impl FnMut(&str, &Value) -> Result<Vec<f32>>) -> Result<()> {
    let header = |name: &'static str| {
        req.headers()
            .iter()
            .find(|h| h.field.equiv(name))
            .map(|h| h.value.as_str())
            .unwrap_or_default()
    };
    if header("Sec-Fetch-Site").eq_ignore_ascii_case("cross-site") {
        req.respond(Response::empty(403))?;
        return Ok(());
    }
    let key = header("Sec-WebSocket-Key");
    if req.method() != &tiny_http::Method::Get
        || !header("Upgrade").eq_ignore_ascii_case("websocket")
        || !header("Connection")
            .split(',')
            .any(|s| s.trim().eq_ignore_ascii_case("upgrade"))
        || header("Sec-WebSocket-Version") != "13"
        || STANDARD.decode(key).map_or(true, |x| x.len() != 16)
    {
        req.respond(Response::empty(400))?;
        return Ok(());
    }
    let accept =
        Header::from_bytes("Sec-WebSocket-Accept", derive_accept_key(key.as_bytes())).unwrap();
    let io = req.upgrade("websocket", Response::empty(101).with_header(accept));
    let config = WebSocketConfig::default()
        .max_message_size(Some(128 * 1024))
        .max_frame_size(Some(128 * 1024));
    let mut ws = WebSocket::from_raw_socket(io, Role::Server, Some(config));
    let result = session(&mut ws, synth);
    if let Err(err) = &result {
        let _ = send(
            &mut ws,
            json!({"type":"error","error":{"message":err.to_string()}}),
        );
    }
    let _ = ws.close(None);
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "set IRODORI_GOLDEN to a reference capture directory for a loopback WebSocket test"]
    fn realtime_loopback() -> Result<()> {
        use std::{net::TcpStream, path::PathBuf};
        let bytes =
            std::fs::read(PathBuf::from(std::env::var("IRODORI_GOLDEN")?).join("audio.f32"))?;
        let audio: Vec<f32> = bytemuck::cast_slice(&bytes).to_vec();
        let expected = STANDARD.encode(pcm24(&audio)?);
        for mode in ["finish", "idle", "cancel", "oversize"] {
            let server =
                tiny_http::Server::http("127.0.0.1:0").map_err(anyhow::Error::from_boxed)?;
            let addr = server.server_addr().to_ip().unwrap();
            let samples = audio.clone();
            let worker = std::thread::spawn(move || {
                let req = server.recv().unwrap();
                websocket(req, |_, _| Ok(samples.clone()))
            });
            let socket = TcpStream::connect(addr)?;
            socket.set_read_timeout(Some(Duration::from_secs(3)))?;
            let (mut client, _) =
                tungstenite::client(format!("ws://{addr}/api-ws/v1/realtime"), socket)?;
            fn receive(ws: &mut WebSocket<TcpStream>) -> Result<Value> {
                loop {
                    match ws.read()? {
                        Message::Text(v) => return Ok(serde_json::from_str(&v)?),
                        Message::Ping(_) => ws.flush()?,
                        frame => bail!("unexpected {frame:?}"),
                    }
                }
            }
            assert_eq!(receive(&mut client)?["type"], "session.created");
            client.send(Message::text(json!({"type":"session.update","session":{"continuous":true,"sample_rate":24000,"response_format":"pcm"}}).to_string()))?;
            assert_eq!(receive(&mut client)?["type"], "session.updated");
            let text = match mode {
                "idle" => "今日はとても楽しかったね".to_owned(),
                "oversize" => "あ".repeat(4097),
                _ => "こんにちは。".to_owned(),
            };
            client.send(Message::text(
                json!({"type":"input_text_buffer.append","text":text}).to_string(),
            ))?;
            if mode == "oversize" {
                assert_eq!(receive(&mut client)?["type"], "error");
                assert!(worker.join().unwrap().is_err());
                continue;
            }
            if mode == "idle" {
                assert_eq!(receive(&mut client)?["delta"], expected);
            }
            let end = if mode == "cancel" {
                "response.cancel"
            } else {
                "session.finish"
            };
            client.send(Message::text(json!({"type":end}).to_string()))?;
            if mode == "finish" {
                assert_eq!(receive(&mut client)?["delta"], expected);
            }
            let status = if mode == "cancel" {
                "cancelled"
            } else {
                "completed"
            };
            assert_eq!(receive(&mut client)?["response"]["status"], status);
            assert_eq!(receive(&mut client)?["type"], "session.finished");
            worker.join().unwrap()?;
        }
        Ok(())
    }
    #[test]
    fn punctuation_and_lookahead() {
        assert_eq!(
            segment("「あ！？」「い」\n... 英語. 1.23です。"),
            ["「あ！？」", "「い」", "英語.", "1.23です。"]
        );
        assert_eq!(
            segment("123456,789,そして、終わり。"),
            ["123456,789,", "そして、終わり。"]
        );
        assert_eq!(
            split("あ。い", false),
            (vec!["あ。".into()], "い".to_owned())
        );
        assert_eq!(segment(&"あ".repeat(81)).len(), 3);
    }
    #[test]
    fn scipy_polyphase() {
        let x = [0., 1., 0.5, -0.5, 0., 0., 0.];
        let y = downsample(&x);
        assert_eq!(y.len(), 4);
        for (a, b) in y
            .iter()
            .zip([0.36716545, 0.4084795, -0.25928038, 0.10575338])
        {
            assert!((a - b).abs() < 1e-7);
        }
        let line = ndjson(&x).unwrap();
        assert_eq!(line.last(), Some(&b'\n'));
        let json: Value = serde_json::from_slice(&line).unwrap();
        assert_eq!(
            STANDARD
                .decode(json["output"]["audio"]["data"].as_str().unwrap())
                .unwrap()
                .len(),
            8
        );
    }
    #[test]
    fn incremental() {
        let mut state = Input::default();
        for s in ["今日", "は。明日", "も"] {
            state
                .accept(json!({"type":"input_text_buffer.append","text":s}))
                .unwrap();
        }
        assert_eq!(state.ready, ["今日は。"]);
        state.accept(json!({"type":"session.finish"})).unwrap();
        assert_eq!(state.ready, ["今日は。", "明日も"]);
        assert!(state
            .accept(json!({"type":"input_text_buffer.append","text":"x"}))
            .is_err());
    }
}
