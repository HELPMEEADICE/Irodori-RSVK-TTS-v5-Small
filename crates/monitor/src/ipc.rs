//! Own exactly the service we spawned. Closing stdin signals shutdown even
//! when the terminal disappears without giving us a final keyboard event.
use super::Input;
use std::{
    ffi::OsString,
    io::{self, BufRead, BufReader, Write},
    process::{Child, Command, Stdio},
    sync::mpsc::Sender,
    thread,
};

pub struct Service {
    child: Child,
    errors: Option<thread::JoinHandle<String>>,
}

impl Service {
    pub fn start(args: &[OsString], send: Sender<Input>) -> io::Result<Self> {
        let exe = std::env::current_exe()?
            .with_file_name(format!("irodori{}", std::env::consts::EXE_SUFFIX));
        let mut cmd = Command::new(&exe);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
        }
        let mut child = cmd
            .args(["serve", "--monitor-ipc"])
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", exe.display())))?;
        let stdout = child.stdout.take().unwrap();
        let stderr = child.stderr.take().unwrap();
        let errors = thread::spawn(move || {
            let mut tail = std::collections::VecDeque::with_capacity(12);
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                if tail.len() == 12 {
                    tail.pop_front();
                }
                tail.push_back(line);
            }
            tail.into_iter().collect::<Vec<_>>().join("\n")
        });
        thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                let reply = serde_json::from_str(&line).map_err(|e| format!("IPC: {e}"));
                if send.send(Input::Data(reply)).is_err() {
                    return;
                }
            }
            let _ = send.send(Input::Exited);
        });
        Ok(Self {
            child,
            errors: Some(errors),
        })
    }
    pub fn poll(&mut self, session: u64, since: u64) -> io::Result<()> {
        writeln!(
            self.child.stdin.as_mut().unwrap(),
            r#"{{"session":{session},"since":{since}}}"#
        )
    }
    pub fn restart(&mut self) -> io::Result<bool> {
        let status = self.child.wait()?;
        let log = self.errors.take().unwrap().join().unwrap_or_default();
        match status.code() {
            Some(75) => Ok(true),
            Some(0) => Ok(false),
            _ => Err(io::Error::other(format!("irodori {status}\n{log}"))),
        }
    }
}
impl Drop for Service {
    fn drop(&mut self) {
        drop(self.child.stdin.take());
        let _ = self.child.wait();
    }
}
