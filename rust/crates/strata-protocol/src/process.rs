use std::collections::HashMap;
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};

use crate::{EngineCommand, EngineEvent, ProtocolError, Result};

#[cfg(windows)]
mod win_job {
    use std::ptr;
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };
    use windows_sys::Win32::System::Threading::{OpenProcess, PROCESS_ALL_ACCESS};

    pub struct JobGuard {
        handle: HANDLE,
    }

    // SAFETY: Windows kernel HANDLEs are thread-safe to transfer across threads.
    unsafe impl Send for JobGuard {}
    unsafe impl Sync for JobGuard {}

    impl JobGuard {
        pub fn attach(pid: u32) -> Option<Self> {
            unsafe {
                let job = CreateJobObjectW(ptr::null(), ptr::null());
                if job.is_null() {
                    return None;
                }
                let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
                info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                let ok = SetInformationJobObject(
                    job,
                    JobObjectExtendedLimitInformation,
                    &info as *const _ as *const _,
                    std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                );
                if ok == 0 {
                    CloseHandle(job);
                    return None;
                }
                let proc = OpenProcess(PROCESS_ALL_ACCESS, 0, pid);
                if proc.is_null() {
                    CloseHandle(job);
                    return None;
                }
                let assigned = AssignProcessToJobObject(job, proc);
                CloseHandle(proc);
                if assigned == 0 {
                    CloseHandle(job);
                    return None;
                }
                Some(Self { handle: job })
            }
        }
    }

    impl Drop for JobGuard {
        fn drop(&mut self) {
            unsafe {
                CloseHandle(self.handle);
            }
        }
    }
}

/// Async child process supervisor for `strata-poly`, `strata`, `strata-vision-worker`, or `fake-engine.py`.
pub struct EngineProcess {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    line_buf: String,
    pub max_context: i64,
    pub supports_stop: bool,
    pub info_lines: Vec<String>,
    #[cfg(windows)]
    _job: Option<win_job::JobGuard>,
}

impl EngineProcess {
    pub fn spawn(
        executable: impl AsRef<Path>,
        args: &[String],
        extra_env: Option<&HashMap<String, String>>,
    ) -> Result<Self> {
        let exe = executable.as_ref();
        let exe_str = exe.to_string_lossy();
        let mut cmd = if exe_str.ends_with(".py") {
            let py = std::env::var("PYTHON").unwrap_or_else(|_| "python".to_string());
            let mut c = Command::new(py);
            c.arg("-u").arg(exe).args(args);
            c
        } else {
            let mut c = Command::new(exe);
            c.args(args);
            c
        };

        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .kill_on_drop(true);

        if let Some(envs) = extra_env {
            for (k, v) in envs {
                cmd.env(k, v);
            }
        }

        let mut child = cmd.spawn()?;
        #[cfg(windows)]
        let _job = child.id().and_then(win_job::JobGuard::attach);

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| ProtocolError::Process("failed to open child stdin".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| ProtocolError::Process("failed to open child stdout".into()))?;

        Ok(Self {
            child,
            stdin,
            stdout: BufReader::with_capacity(64 * 1024, stdout),
            line_buf: String::with_capacity(256),
            max_context: 0,
            supports_stop: false,
            info_lines: Vec::new(),
            #[cfg(windows)]
            _job,
        })
    }

    pub async fn wait_ready(&mut self, timeout: Duration) -> Result<i64> {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
            if rem.is_zero() {
                return Err(ProtocolError::Timeout("waiting for READY".into()));
            }
            match self.next_event(Some(rem)).await? {
                EngineEvent::Ready {
                    max_context,
                    supports_stop,
                } => {
                    self.max_context = max_context;
                    self.supports_stop = supports_stop;
                    return Ok(max_context);
                }
                EngineEvent::Info(s) => {
                    self.info_lines.push(s);
                }
                EngineEvent::Err(msg) => {
                    return Err(ProtocolError::EngineError(msg));
                }
                EngineEvent::Eof => {
                    return Err(ProtocolError::Process(
                        "engine exited before READY".into(),
                    ));
                }
                _ => {}
            }
        }
    }

    pub async fn send_line(&mut self, line: &str) -> Result<()> {
        self.stdin.write_all(line.as_bytes()).await?;
        if !line.ends_with('\n') {
            self.stdin.write_all(b"\n").await?;
        }
        self.stdin.flush().await?;
        Ok(())
    }

    pub async fn send_command(&mut self, cmd: &EngineCommand) -> Result<()> {
        let line = cmd.format_line();
        self.send_line(&line).await
    }

    pub async fn next_event(&mut self, timeout: Option<Duration>) -> Result<EngineEvent> {
        self.line_buf.clear();
        let read_fut = self.stdout.read_line(&mut self.line_buf);
        let n = match timeout {
            Some(dur) => match tokio::time::timeout(dur, read_fut).await {
                Ok(res) => res?,
                Err(_) => return Err(ProtocolError::Timeout("reading engine stdout".into())),
            },
            None => read_fut.await?,
        };
        if n == 0 {
            return Ok(EngineEvent::Eof);
        }
        Ok(EngineEvent::parse_line(&self.line_buf))
    }

    pub async fn stop(&mut self) -> Result<()> {
        self.send_command(&EngineCommand::Stop).await
    }

    pub async fn quit(&mut self) {
        let _ = self.send_command(&EngineCommand::Quit).await;
        let _ = tokio::time::timeout(Duration::from_secs(3), self.child.wait()).await;
        let _ = self.child.kill().await;
    }

    pub fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }
}
