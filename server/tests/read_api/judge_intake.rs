//! The judge's intake (one-engine contract section 3, rules I1 to I8; lane 2S): a judge hands the server a rank's
//! report and a run's cross-rank object over the read API's listener, and the server stores and shows them as its
//! own detectors' (`src/judge.rs`, `src/ingest/judge_intake.rs`). The cases are
//! `sdk/tests/fixtures/one_engine/cases.json`'s (its `make_cases.py` writes it; `sdk/tests/test_judge_intake.py`
//! runs the same cases from pytest): each starts the binary on a records folder of its own and drives it with a
//! plain HTTP/1.1 client over a socket. Beside them, what the connections do after a judge's PUT: each answer
//! closes its connection, so a judge's many PUTs never fill the connections' cap, and a body holding blank lines is
//! not taken for request heads.

use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

const WAIT: Duration = Duration::from_secs(15);

fn document() -> Value {
    let text = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../sdk/tests/fixtures/one_engine/cases.json"),
    )
    .unwrap();
    serde_json::from_str(&text).unwrap()
}

/// The template with each `"{name}"` string replaced by its number.
fn fill(template: &Value, numbers: &[(&str, i64)]) -> Value {
    match template {
        Value::Object(members) => Value::Object(
            members
                .iter()
                .map(|(key, value)| (key.clone(), fill(value, numbers)))
                .collect(),
        ),
        Value::String(text) if text.starts_with('{') && text.ends_with('}') => {
            let name = &text[1..text.len() - 1];
            json!(numbers.iter().find(|(known, _)| *known == name).unwrap().1)
        }
        other => other.clone(),
    }
}

/// One answer: its status, its headers (names lowercased) and its body.
struct Answer {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Answer {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(known, _)| known == name)
            .map(|(_, value)| value.as_str())
    }

    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|error| panic!("{error}: {:?}", self.body))
    }
}

/// Sends one request on a connection of its own (`Connection: close`) and reads the answer to the connection's end.
fn send(
    address: &str,
    method: &str,
    path: &str,
    headers: &[(&str, String)],
    body: Option<&[u8]>,
    declared: Option<u64>,
) -> Answer {
    send_on(address, method, path, headers, body, declared, true)
}

/// [`send`], with `Connection: close` sent only when `close`: without it the read ends only when the server closes
/// the connection (within 5 s, or the read fails).
fn send_on(
    address: &str,
    method: &str,
    path: &str,
    headers: &[(&str, String)],
    body: Option<&[u8]>,
    declared: Option<u64>,
    close: bool,
) -> Answer {
    let mut stream = std::net::TcpStream::connect(address).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(if close { 30 } else { 5 })))
        .unwrap();
    let mut head = format!("{method} {path} HTTP/1.1\r\n");
    if close {
        head.push_str("Connection: close\r\n");
    }
    if !headers.iter().any(|(name, _)| name.eq_ignore_ascii_case("host")) {
        head.push_str(&format!("Host: {address}\r\n"));
    }
    for (name, value) in headers {
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    match (declared, body) {
        (Some(length), _) => head.push_str(&format!("Content-Length: {length}\r\n")),
        (None, Some(body)) => head.push_str(&format!(
            "Content-Length: {}\r\nContent-Type: application/json\r\n",
            body.len()
        )),
        (None, None) => {}
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes()).unwrap();
    if let (None, Some(body)) = (declared, body) {
        stream.write_all(body).unwrap();
    }
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).unwrap();
    parse_answer(&raw)
}

fn parse_answer(raw: &[u8]) -> Answer {
    let end = raw
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .unwrap_or_else(|| panic!("no head in {:?}", String::from_utf8_lossy(raw)));
    let head = std::str::from_utf8(&raw[..end]).unwrap();
    let mut lines = head.split("\r\n");
    let status = lines.next().unwrap().split(' ').nth(1).unwrap().parse().unwrap();
    let headers: Vec<(String, String)> = lines
        .filter_map(|line| line.split_once(':'))
        .map(|(name, value)| (name.trim().to_ascii_lowercase(), value.trim().to_string()))
        .collect();
    let mut body = raw[end + 4..].to_vec();
    if headers
        .iter()
        .any(|(name, value)| name == "transfer-encoding" && value == "chunked")
    {
        let mut plain = Vec::new();
        let mut rest = &body[..];
        loop {
            let at = rest.windows(2).position(|window| window == b"\r\n").unwrap();
            let size = usize::from_str_radix(std::str::from_utf8(&rest[..at]).unwrap().trim(), 16).unwrap();
            if size == 0 {
                break;
            }
            plain.extend_from_slice(&rest[at + 2..at + 2 + size]);
            rest = &rest[at + 2 + size + 2..];
        }
        body = plain;
    }
    Answer { status, headers, body }
}

/// One answer read from `stream` by its Content-Length (none for HEAD and 204), after `rest` already read: its
/// status, `Allow`, error code and `Connection`, and the bytes after it.
fn read_one(stream: &mut std::net::TcpStream, method: &str, mut data: Vec<u8>) -> (Value, Vec<u8>) {
    let mut piece = [0u8; 65536];
    let end = loop {
        if let Some(at) = data.windows(4).position(|window| window == b"\r\n\r\n") {
            break at;
        }
        let read = stream.read(&mut piece).unwrap();
        assert!(
            read > 0,
            "the connection ended before an answer: {:?}",
            String::from_utf8_lossy(&data)
        );
        data.extend_from_slice(&piece[..read]);
    };
    let head = String::from_utf8(data[..end].to_vec()).unwrap();
    let mut data = data[end + 4..].to_vec();
    let mut lines = head.split("\r\n");
    let status: u16 = lines.next().unwrap().split(' ').nth(1).unwrap().parse().unwrap();
    let headers: Vec<(String, String)> = lines
        .filter_map(|line| line.split_once(':'))
        .map(|(name, value)| (name.trim().to_ascii_lowercase(), value.trim().to_string()))
        .collect();
    let header = |name: &str| {
        headers
            .iter()
            .find(|(known, _)| known == name)
            .map(|(_, value)| value.clone())
    };
    let length = if method == "HEAD" || status == 204 {
        0
    } else {
        header("content-length").map_or(0, |length| length.parse().unwrap())
    };
    while data.len() < length {
        let read = stream.read(&mut piece).unwrap();
        assert!(read > 0, "the connection ended inside an answer");
        data.extend_from_slice(&piece[..read]);
    }
    let rest = data.split_off(length);
    let code = if !data.is_empty() && status >= 400 {
        serde_json::from_slice::<Value>(&data).unwrap()["error"]["code"].clone()
    } else {
        Value::Null
    };
    (
        json!({"status": status, "allow": header("allow"), "code": code, "connection": header("connection")}),
        rest,
    )
}

/// Whether `what` names a PUT on one of the intake's two paths, whose answer closes its connection.
fn intake_put(what: &str) -> bool {
    let Some(path) = what.strip_prefix("PUT /v1/judge/runs/") else {
        return false;
    };
    let path = path.split(' ').next().unwrap_or_default();
    let parts: Vec<&str> = path.split('/').collect();
    matches!(parts.as_slice(), [_, "cross-rank"] | [_, "ranks", _, "report"])
}

/// One case's records folder, store and server.
struct Harness {
    document: Value,
    case: Value,
    base: tempfile::TempDir,
    run: String,
    child: Option<Child>,
    address: String,
    /// watchdog.json's bytes as the last restart's stop left them.
    kept: Option<Vec<u8>>,
    /// PUTs left stalled inside their bodies (`stall`), and what the server wrote, both outputs.
    stalled: Vec<std::net::TcpStream>,
    said: Arc<Mutex<String>>,
}

impl Harness {
    fn new(document: &Value, case: &Value) -> Harness {
        let base = tempfile::Builder::new()
            .prefix("judge-")
            .tempdir_in(env!("CARGO_TARGET_TMPDIR"))
            .unwrap();
        let run = document["run"].as_str().unwrap().to_string();
        let records = base.path().join("records");
        std::fs::create_dir_all(&records).unwrap();
        for rank in 0..2 {
            let path = records.join(format!("{run}.rank{rank}.jsonl"));
            let mut text = String::new();
            for step in 0..document["steps"].as_i64().unwrap() {
                text.push_str(&fill(&document["record"], &[("rank", rank), ("step", step)]).to_string());
                text.push('\n');
            }
            std::fs::write(&path, &text).unwrap();
            if case["server"]["finished"] == true {
                let marker = fill(
                    &document["end_marker"],
                    &[("rank", rank), ("records_bytes", text.len() as i64)],
                );
                std::fs::write(records.join(format!("{run}.rank{rank}.end.json")), marker.to_string()).unwrap();
            }
        }
        Harness {
            document: document.clone(),
            case: case.clone(),
            base,
            run,
            child: None,
            address: String::new(),
            kept: None,
            stalled: Vec::new(),
            said: Arc::new(Mutex::new(String::new())),
        }
    }

    fn store(&self) -> PathBuf {
        self.base.path().join("store")
    }

    fn rank_folder(&self, rank: i64) -> PathBuf {
        self.store().join("runs").join(&self.run).join(format!("rank={rank}"))
    }

    fn command(&self, token: &Value) -> Command {
        let server = &self.case["server"];
        let mut command = Command::new(env!("CARGO_BIN_EXE_tensorquill-server"));
        for (key, _) in std::env::vars() {
            if key.starts_with("TENSORQUILL") {
                command.env_remove(key);
            }
        }
        command
            .env("XDG_STATE_HOME", self.base.path().join("state"))
            .env("XDG_CACHE_HOME", self.base.path().join("cache"))
            .env("TMPDIR", self.base.path());
        let full = self.document["token"].as_str().unwrap();
        match token.as_str() {
            Some("ok") => {
                command.env("TENSORQUILL_JUDGE_TOKEN", full);
            }
            Some("short") => {
                command.env("TENSORQUILL_JUDGE_TOKEN", &full[..31]);
            }
            _ => {}
        }
        if server["viewer"] == true {
            command
                .arg("--store")
                .arg(self.store())
                .args(["--http-listen", "127.0.0.1:0"]);
        } else {
            command
                .arg("--records")
                .arg(self.base.path().join("records"))
                .arg("--store")
                .arg(self.store())
                .args(["--watchdog-seconds", "0.3", "--flush-seconds", "0.2"]);
            if server["http"] != false {
                command.args(["--http-listen", "127.0.0.1:0"]);
            }
        }
        if server["no_detect"] == true {
            command.arg("--no-detect");
        }
        command
    }

    fn start(&mut self, token: &Value) {
        let mut child = self
            .command(token)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let said = Arc::new(Mutex::new(String::new()));
        self.said = said.clone();
        // Both outputs are read to their ends: the server stops when a line it writes finds its pipe closed.
        for out in [
            Box::new(child.stdout.take().unwrap()) as Box<dyn Read + Send>,
            Box::new(child.stderr.take().unwrap()),
        ] {
            let said = said.clone();
            std::thread::spawn(move || {
                for line in std::io::BufReader::new(out).lines().map_while(Result::ok) {
                    said.lock().unwrap().push_str(&(line + "\n"));
                }
            });
        }
        let began = Instant::now();
        self.address = loop {
            let text = said.lock().unwrap().clone();
            if let Some(address) = text
                .lines()
                .find_map(|line| line.strip_prefix("tensorquill-server http on "))
            {
                break address.trim().to_string();
            }
            assert!(began.elapsed() < WAIT, "the server did not start: {text}");
            std::thread::sleep(Duration::from_millis(20));
        };
        self.child = Some(child);
        self.wait_stored();
    }

    fn refused(&self) -> String {
        let output = self.command(&self.case["server"]["token"]).output().unwrap();
        assert!(!output.status.success(), "{output:?}");
        assert!(!String::from_utf8_lossy(&output.stdout).contains("http on"));
        String::from_utf8_lossy(&output.stderr).into_owned()
    }

    fn stop(&mut self) {
        if let Some(mut child) = self.child.take() {
            // SAFETY: a signal sent to the child this test started.
            unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
            assert_eq!(child.wait().unwrap().code(), Some(0));
        }
    }

    fn wait_stored(&self) {
        self.wait_stored_through(self.document["steps"].as_i64().unwrap() - 1, &[0, 1]);
    }

    /// Until each of `ranks` has a part whose last step is `last`.
    fn wait_stored_through(&self, last: i64, ranks: &[i64]) {
        let last = format!("-{last:08}.parquet");
        let began = Instant::now();
        let stored = |rank: i64| {
            std::fs::read_dir(self.rank_folder(rank))
                .into_iter()
                .flatten()
                .flatten()
                .filter(|attempt| attempt.file_name().to_string_lossy().starts_with("attempt="))
                .flat_map(|attempt| std::fs::read_dir(attempt.path()).into_iter().flatten().flatten())
                .any(|part| part.file_name().to_string_lossy().ends_with(&last))
        };
        while !ranks.iter().all(|rank| stored(*rank)) {
            assert!(began.elapsed() < WAIT, "the server did not store the records");
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn auth(&self, auth: &str) -> Option<String> {
        let token = self.document["token"].as_str().unwrap();
        match auth {
            "token" => Some(format!("Bearer {token}")),
            "wrong" => Some(format!("Bearer {}", self.document["wrong_token"].as_str().unwrap())),
            "basic" => Some(format!("Basic {token}")),
            "lower_bearer" => Some(format!("bearer {token}")),
            _ => None,
        }
    }

    fn request(&self, method: &str, path: &str, step: &Value, body: Option<&[u8]>, declared: Option<u64>) -> Answer {
        let mut headers = Vec::new();
        if let Some(value) = self.auth(step["auth"].as_str().unwrap_or("token")) {
            headers.push(("Authorization", value));
        }
        if let Some(host) = step["host"].as_str() {
            headers.push(("Host", host.to_string()));
        }
        if let Some(origin) = step["origin"].as_str() {
            headers.push(("Origin", origin.to_string()));
        }
        send(&self.address, method, path, &headers, body, declared)
    }

    fn get(&self, path: &str) -> Answer {
        send(&self.address, "GET", path, &[], None, None)
    }

    fn report_body(&self, step: &Value) -> Vec<u8> {
        if let Some(raw) = step["raw"].as_str() {
            return raw.as_bytes().to_vec();
        }
        if let Some(hex) = step["raw_hex"].as_str() {
            return (0..hex.len())
                .step_by(2)
                .map(|at| u8::from_str_radix(&hex[at..at + 2], 16).unwrap())
                .collect();
        }
        let mut body = json!({
            "schema_version": 1, "source": "tensorquill-server", "engine": "python", "run_id": self.run,
            "rank": step["rank"], "attempt": 1, "last_step": self.document["steps"].as_i64().unwrap() - 1,
            "incidents": [], "not_checked": [], "kind_checks": {},
        });
        for (key, value) in step["report"].as_object().into_iter().flatten() {
            if value == "$drop" {
                body.as_object_mut().unwrap().remove(key);
            } else {
                body[key] = value.clone();
            }
        }
        body.to_string().into_bytes()
    }

    fn check(&self, answer: &Answer, expect: &Value, what: &str) {
        let body = String::from_utf8_lossy(&answer.body);
        assert_eq!(
            i64::from(answer.status),
            expect["status"].as_i64().unwrap(),
            "{what}: {body}"
        );
        if answer.status == 204 {
            assert!(
                answer.body.is_empty() && answer.header("content-length").is_none(),
                "{what}"
            );
            assert!(answer.header("transfer-encoding").is_none(), "{what}");
        }
        if let Some(code) = expect["code"].as_str() {
            assert_eq!(answer.json()["error"]["code"], code, "{what}: {body}");
        }
        if let Some(names) = expect["names"].as_str() {
            let message = answer.json()["error"]["message"].as_str().unwrap().to_string();
            assert!(message.contains(names), "{what}: {message}");
        }
        if intake_put(what) {
            assert_eq!(answer.header("connection"), Some("close"), "{what}");
        }
        if answer.status == 401 {
            assert_eq!(answer.header("www-authenticate"), Some("Bearer"));
            assert!(!body.contains(self.document["token"].as_str().unwrap()));
        }
    }

    fn connect(&self) -> std::net::TcpStream {
        let stream = std::net::TcpStream::connect(&self.address).unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
        stream
    }

    /// A report PUT whose first 50 bytes alone are sent (`chunked`: as one chunk of the whole length).
    fn start_cut(&self, chunked: bool) -> std::net::TcpStream {
        let body = self.report_body(&json!({"rank": 0}));
        let mut head = format!(
            "PUT /v1/judge/runs/{}/ranks/0/report HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\n",
            self.run,
            self.address,
            self.document["token"].as_str().unwrap()
        );
        let mut sent = Vec::new();
        if chunked {
            head.push_str("Transfer-Encoding: chunked\r\n\r\n");
            sent.extend_from_slice(head.as_bytes());
            sent.extend_from_slice(format!("{:x}\r\n", body.len()).as_bytes());
        } else {
            head.push_str(&format!("Content-Length: {}\r\n\r\n", body.len()));
            sent.extend_from_slice(head.as_bytes());
        }
        sent.extend_from_slice(&body[..50]);
        let mut stream = self.connect();
        stream.write_all(&sent).unwrap();
        stream
    }

    fn step(&mut self, step: &Value) {
        let what = format!("{step}");
        match step["do"].as_str().unwrap() {
            "put_report" => {
                let run = step["path_run"].as_str().unwrap_or(&self.run).to_string();
                let rank = step["path_rank"]
                    .as_str()
                    .map_or_else(|| step["rank"].to_string(), str::to_string);
                let path = format!("/v1/judge/runs/{run}/ranks/{rank}/report");
                let began = Instant::now();
                let answer = self.request("PUT", &path, step, Some(&self.report_body(step)), None);
                self.check(&answer, &step["expect"], &format!("PUT {path} {what}"));
                if let Some(within) = step["within"].as_f64() {
                    assert!(began.elapsed().as_secs_f64() < within, "{what}: {:?}", began.elapsed());
                }
            }
            "raw" => {
                let mut lines = vec![
                    format!(
                        "{} {} HTTP/1.1",
                        step["method"].as_str().unwrap(),
                        step["path"].as_str().unwrap()
                    ),
                    format!("Host: {}", step["host"].as_str().unwrap_or(&self.address)),
                ];
                if let Some(origin) = step["origin"].as_str() {
                    lines.push(format!("Origin: {origin}"));
                }
                let mut stream = self.connect();
                stream
                    .write_all(format!("{}\r\n\r\n", lines.join("\r\n")).as_bytes())
                    .unwrap();
                let (found, _) = read_one(&mut stream, step["method"].as_str().unwrap(), Vec::new());
                assert_eq!(found, step["expect"], "{what}");
            }
            "pipelined" => {
                let first = &step["first"];
                let path = first["path"].as_str().unwrap().replace("{run}", &self.run);
                let mut head = format!(
                    "{} {path} HTTP/1.1\r\nHost: {}\r\n",
                    first["method"].as_str().unwrap(),
                    self.address
                );
                if first["auth"] == "token" {
                    head.push_str(&format!(
                        "Authorization: Bearer {}\r\n",
                        self.document["token"].as_str().unwrap()
                    ));
                }
                head.push_str(&format!(
                    "\r\nGET /v1/status HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
                    self.address
                ));
                let mut stream = self.connect();
                stream.write_all(head.as_bytes()).unwrap();
                let (one, rest) = read_one(&mut stream, first["method"].as_str().unwrap(), Vec::new());
                let (two, _) = read_one(&mut stream, "GET", rest);
                assert_eq!(json!([one["status"], two["status"]]), step["expect"], "{what}");
            }
            "cut_body" => {
                let how = step["how"].as_str().unwrap();
                let mut stream = self.start_cut(how.starts_with("chunked"));
                match how {
                    "close" | "chunked_close" => {}
                    "wait_close" => std::thread::sleep(Duration::from_secs(1)),
                    _ => {
                        if how == "half_close" {
                            stream.shutdown(std::net::Shutdown::Write).unwrap();
                        }
                        let began = Instant::now();
                        let (found, _) = read_one(&mut stream, "PUT", Vec::new());
                        let took = began.elapsed().as_secs_f64();
                        assert_eq!(found["status"], step["expect"]["status"], "{what}: {found}");
                        assert!(took < step["expect"]["within"].as_f64().unwrap(), "{what}: {took}");
                        assert_eq!(found["connection"], "close", "{what}");
                    }
                }
            }
            "split_half_close" => {
                let token = match step["auth"].as_str() {
                    Some("token") => self.document["token"].as_str(),
                    Some("wrong") => self.document["wrong_token"].as_str(),
                    _ => None,
                };
                for number in 0..step["repeat"].as_i64().unwrap() {
                    let body = self.report_body(&json!({"rank": 0, "report": {"n": number}}));
                    let mut head = format!(
                        "PUT /v1/judge/runs/{}/ranks/0/report HTTP/1.1\r\nHost: {}\r\nContent-Length: {}\r\n",
                        self.run,
                        self.address,
                        body.len()
                    );
                    if let Some(token) = token {
                        head.push_str(&format!("Authorization: Bearer {token}\r\n"));
                    }
                    head.push_str("\r\n");
                    let mut stream = self.connect();
                    stream.write_all(head.as_bytes()).unwrap();
                    std::thread::sleep(Duration::from_millis(20));
                    stream.write_all(&body).unwrap();
                    stream.shutdown(std::net::Shutdown::Write).unwrap();
                    let (found, _) = read_one(&mut stream, "PUT", Vec::new());
                    assert_eq!(found["status"], step["expect"], "{what}: try {number}: {found}");
                    if step["stored"] == true {
                        let stored: Value =
                            serde_json::from_slice(&std::fs::read(self.rank_folder(0).join("incidents.json")).unwrap())
                                .unwrap();
                        assert_eq!(stored["n"], number, "{what}: try {number}");
                    }
                }
            }
            "stall" => {
                for _ in 0..step["count"].as_i64().unwrap() {
                    let stream = self.start_cut(false);
                    self.stalled.push(stream);
                }
                std::thread::sleep(Duration::from_millis(300));
            }
            "append" => {
                let rank = step["rank"].as_i64().unwrap();
                let first = self.document["steps"].as_i64().unwrap();
                let path = self
                    .base
                    .path()
                    .join("records")
                    .join(format!("{}.rank{rank}.jsonl", self.run));
                let mut text = String::new();
                for number in first..first + step["steps"].as_i64().unwrap() {
                    text.push_str(&fill(&self.document["record"], &[("rank", rank), ("step", number)]).to_string());
                    text.push('\n');
                }
                let mut file = std::fs::OpenOptions::new().append(true).open(&path).unwrap();
                file.write_all(text.as_bytes()).unwrap();
                self.wait_stored_through(first + step["steps"].as_i64().unwrap() - 1, &[rank]);
            }
            "stop_while_stalled" => {
                let mut child = self.child.take().unwrap();
                let began = Instant::now();
                // SAFETY: a signal sent to the child this test started.
                unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
                assert_eq!(child.wait().unwrap().code(), Some(0));
                let took = began.elapsed().as_secs_f64();
                self.stalled.clear();
                assert!(took < step["within"].as_f64().unwrap(), "the stop took {took} s");
                // The output's readers end with the process's pipes.
                std::thread::sleep(Duration::from_millis(200));
                let said = self.said.lock().unwrap().clone();
                assert_eq!(said.matches(step["line"].as_str().unwrap()).count(), 1, "{said}");
            }
            "put_cross_rank" => {
                let run = step["path_run"].as_str().unwrap_or(&self.run).to_string();
                let path = format!("/v1/judge/runs/{run}/cross-rank");
                let answer = self.request("PUT", &path, step, Some(step["object"].to_string().as_bytes()), None);
                self.check(&answer, &step["expect"], &format!("PUT {path} {what}"));
            }
            "request" => {
                let path = step["path"].as_str().unwrap().replace("{run}", &self.run);
                let method = step["method"].as_str().unwrap();
                let answer = self.request(method, &path, step, None, None);
                self.check(&answer, &step["expect"], &format!("{method} {path}"));
            }
            "declared_length" => {
                let path = step["path"].as_str().unwrap().replace("{run}", &self.run);
                let answer = self.request("PUT", &path, step, None, step["length"].as_u64());
                self.check(&answer, &step["expect"], &format!("PUT {path} (declared)"));
            }
            "v1_status" => {
                let began = Instant::now();
                let answer = self.get("/v1/status");
                if let Some(within) = step["within"].as_f64() {
                    assert!(began.elapsed().as_secs_f64() < within, "{what}: {:?}", began.elapsed());
                }
                assert_eq!(answer.status, 200);
                assert_eq!(answer.json()["judge_intake"], step["expect"]["judge_intake"]);
            }
            "report" => {
                let answer = self.get(&format!("/v1/runs/{}/ranks/{}/report", self.run, step["rank"]));
                let expect = &step["expect"];
                assert_eq!(i64::from(answer.status), expect["status"].as_i64().unwrap(), "{what}");
                if answer.status == 200 {
                    let found = answer.json();
                    for key in ["last_step", "engine", "attempt_order", "incidents"] {
                        if expect.get(key).is_some() {
                            assert_eq!(found[key], expect[key], "{key}: {found}");
                        }
                    }
                    if let Some(behind) = expect.get("behind") {
                        assert_eq!(found.get("behind").cloned().unwrap_or(json!(false)), *behind, "{found}");
                    }
                    // `answer.json()` is serde_json's, which refuses what a strict parser refuses (`strict`).
                }
            }
            "incidents" => {
                let began = Instant::now();
                loop {
                    let answer = self.get(&format!("/v1/runs/{}/incidents", self.run));
                    let found = (answer.status == 200).then(|| {
                        let mut pairs: Vec<Value> = answer.json()["incidents"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|incident| json!([incident["rank"], incident["kind"]]))
                            .collect();
                        pairs.sort_by_key(|pair| pair.to_string());
                        Value::Array(pairs)
                    });
                    if found.as_ref() == Some(&step["expect"]["kinds"]) {
                        if let Some(sentences) = step["expect"].get("sentences") {
                            let mut said: Vec<Value> = answer.json()["incidents"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .map(|incident| json!([incident["rank"], incident["kind"], incident["sentence"]]))
                                .collect();
                            said.sort_by_key(|entry| entry.to_string());
                            assert_eq!(&Value::Array(said), sentences, "{what}");
                        }
                        break;
                    }
                    assert!(began.elapsed() < WAIT, "{what}: {found:?}");
                    std::thread::sleep(Duration::from_millis(100));
                }
            }
            "watchdog" => self.wait_watchdog(&step["expect"]),
            "restart" => {
                self.stop();
                self.kept = std::fs::read(self.store().join("runs").join(&self.run).join("watchdog.json")).ok();
                self.start(&step["token"]);
            }
            "watchdog_kept" => {
                std::thread::sleep(Duration::from_secs_f64(step["seconds"].as_f64().unwrap()));
                let now = std::fs::read(self.store().join("runs").join(&self.run).join("watchdog.json")).unwrap();
                assert_eq!(Some(now), self.kept, "watchdog.json was rewritten after the restart");
            }
            "stop" => self.stop(),
            "start" => self.start(&step["token"]),
            "block_report" => {
                std::fs::create_dir(self.rank_folder(step["rank"].as_i64().unwrap()).join("incidents.json")).unwrap()
            }
            "unblock_report" => {
                std::fs::remove_dir(self.rank_folder(step["rank"].as_i64().unwrap()).join("incidents.json")).unwrap()
            }
            "edit_stored_report" => {
                let path = self.rank_folder(step["rank"].as_i64().unwrap()).join("incidents.json");
                let mut stored: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
                for (key, value) in step["set"].as_object().unwrap() {
                    stored[key] = value.clone();
                }
                std::fs::write(&path, stored.to_string()).unwrap();
            }
            other => panic!("no step {other:?}"),
        }
    }

    fn wait_watchdog(&self, expect: &Value) {
        let path = self.store().join("runs").join(&self.run).join("watchdog.json");
        let began = Instant::now();
        loop {
            let seen = std::fs::read(&path)
                .ok()
                .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
                .map(|status| watchdog_view(&status, expect));
            if let Some(seen) = &seen {
                if expect
                    .as_object()
                    .unwrap()
                    .iter()
                    .all(|(key, value)| seen[key] == *value)
                {
                    return;
                }
            }
            assert!(
                began.elapsed() < WAIT,
                "watchdog.json: {seen:?} where {expect} was expected"
            );
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// What a `watchdog` step compares, read from the status.
fn watchdog_view(status: &Value, expect: &Value) -> Value {
    let reasons = status["run_state"]["reasons"].as_array().cloned().unwrap_or_default();
    let unknown = reasons.iter().find(|reason| reason["code"] == "ranks_unknown");
    let wanted = expect["reason_has"].as_str().unwrap_or_default();
    json!({
        "summary": status["summary"],
        "state": status["run_state"]["state"],
        "unknown_ranks": unknown.map_or(json!([]), |reason| reason["ranks"].clone()),
        "reason_has": unknown
            .filter(|reason| reason["detail"].as_str().unwrap_or_default().contains(wanted))
            .map_or(Value::Null, |_| json!(wanted)),
        "ranks_compared": status["ranks_compared"],
        "replica": status.get("replica").is_some(),
        "duplicate_batches": status.get("duplicate_batches").is_some(),
        "incident_kinds": status["incidents"].as_array().into_iter().flatten()
            .map(|incident| json!([incident["kind"], incident["class"]]))
            .collect::<Vec<_>>(),
    })
}

fn run_case(document: &Value, case: &Value) {
    let mut harness = Harness::new(document, case);
    if let Some(refused) = case["refused"].as_str() {
        let said = harness.refused();
        assert!(said.contains(refused), "{}: {said}", case["name"]);
        assert!(!said.contains(&document["token"].as_str().unwrap()[..31]), "{said}");
        return;
    }
    harness.start(&case["server"]["token"]);
    for step in case["steps"].as_array().unwrap() {
        harness.step(step);
    }
    harness.stop();
}

/// Every shared case, each on a server of its own, three at once. With six at once, one whole `cargo test` run had this
/// program's `a_long_scalar_series_leaves_health_answering` see 588 ms where its bound is 200 ms (Nov 30, 2026, M1 Pro,
/// debug build); it passed alone and in the program's next run.
#[test]
fn the_shared_cases_hold() {
    let document = document();
    let cases = document["cases"].as_array().unwrap().clone();
    let ran = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let failures = Arc::new(Mutex::new(Vec::new()));
    for chunk in cases.chunks(3) {
        std::thread::scope(|scope| {
            for case in chunk {
                let (document, failures, ran) = (&document, failures.clone(), ran.clone());
                scope.spawn(move || {
                    let name = case["name"].as_str().unwrap().to_string();
                    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_case(document, case)));
                    ran.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    if let Err(panic) = outcome {
                        let message = panic
                            .downcast_ref::<String>()
                            .cloned()
                            .or_else(|| panic.downcast_ref::<&str>().map(|text| text.to_string()))
                            .unwrap_or_default();
                        failures.lock().unwrap().push(format!("{name}: {message}"));
                    }
                });
            }
        });
    }
    // Every case of the file is run: none is passed over (until later on Nov 30, 2026, the two cases that
    // expected a start refused for want of `--no-detect` were, until `make_cases.py` wrote the file without them).
    assert_eq!(
        ran.load(std::sync::atomic::Ordering::SeqCst),
        document["cases"].as_array().unwrap().len(),
        "cases run against cases in the file"
    );
    let failures = failures.lock().unwrap();
    assert!(
        failures.is_empty(),
        "{} of {} cases failed:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}

/// Every answer code of I1 to I7 is in a case: 204, 400, 401, 403, 404, 405, 409, 413 and 503.
#[test]
fn every_answer_code_is_in_a_case() {
    let mut codes: Vec<i64> = document()["cases"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|case| case["steps"].as_array().cloned().unwrap_or_default())
        .filter(|step| {
            matches!(
                step["do"].as_str(),
                Some("put_report" | "put_cross_rank" | "request" | "declared_length")
            )
        })
        .map(|step| step["expect"]["status"].as_i64().unwrap())
        .collect();
    codes.sort_unstable();
    codes.dedup();
    assert_eq!(codes, [204, 400, 401, 403, 404, 405, 409, 413, 503]);
    let mut cut: Vec<i64> = document()["cases"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|case| case["steps"].as_array().cloned().unwrap_or_default())
        .filter(|step| step["do"] == "cut_body" && step.get("expect").is_some())
        .map(|step| step["expect"]["status"].as_i64().unwrap())
        .collect();
    cut.sort_unstable();
    cut.dedup();
    assert_eq!(cut, [400, 408]);
}

/// Each answer of the intake closes its connection, also for a client that asks to keep it (no `Connection: close`;
/// each read below ends only when the server closes): 300 PUTs in a row, each on a fresh connection (more than the
/// 128 connections the read API holds at once), leave a read answered at once, and a body holding blank lines
/// (pretty JSON with CRLF CRLF between its members) is taken and its connection closed at the answer, not held to
/// the header timeout as an unfinished request head would be.
#[test]
fn judge_puts_leave_no_connection_behind() {
    let document = document();
    let case = json!({"name": "connections", "server": {"token": "ok", "no_detect": true}});
    let mut harness = Harness::new(&document, &case);
    harness.start(&json!("ok"));
    let auth = vec![(
        "Authorization",
        format!("Bearer {}", document["token"].as_str().unwrap()),
    )];
    let report = json!({
        "schema_version": 1, "source": "tensorquill-server", "run_id": harness.run, "rank": 0, "attempt": 1,
        "last_step": 9, "incidents": [], "not_checked": [], "kind_checks": {},
    });
    let path = format!("/v1/judge/runs/{}/ranks/0/report", harness.run);
    let began = Instant::now();
    for _ in 0..300 {
        let answer = send_on(
            &harness.address,
            "PUT",
            &path,
            &auth,
            Some(report.to_string().as_bytes()),
            None,
            false,
        );
        assert_eq!(answer.status, 204);
    }
    let took = began.elapsed();
    let status = harness.get("/v1/status");
    assert_eq!(status.status, 200, "{}", String::from_utf8_lossy(&status.body));
    // Blank lines inside the body: the connection still ends with the answer.
    let pretty = serde_json::to_string_pretty(&report)
        .unwrap()
        .replace(",\n", ",\r\n\r\n");
    let asked = Instant::now();
    let answer = send_on(
        &harness.address,
        "PUT",
        &path,
        &auth,
        Some(pretty.as_bytes()),
        None,
        false,
    );
    assert_eq!(answer.status, 204);
    assert!(
        asked.elapsed() < Duration::from_secs(2),
        "the connection was held {:?}",
        asked.elapsed()
    );
    harness.stop();
    // 300 PUTs of a small report, each a new connection, a listing of the rank, a read of its attempts.json and a
    // write: 0.24 to 0.25 s in three runs of a debug build (Apple M1 Pro, 16 GB, Nov 30, 2026); bounded loosely here.
    assert!(took < Duration::from_secs(60), "{took:?}");
}

// --- Nov 30, 2026: the server with no detectors of its own ------------------------------------------------------

/// A case of this file's own, in the shared cases' shape (`server` and `steps`), run as they are.
fn own_case(server: Value, steps: Value) {
    run_case(&document(), &json!({"name": "own", "server": server, "steps": steps}));
}

/// The reason a rank with no current report reads unknown on a server without the judge's intake, as
/// `watchdog.rs`'s `NO_JUDGE` says it.
const NO_JUDGE: &str = "no judge has reported a current one for them: python -m tensorquill serve starts this server";
/// The same with the intake on (a judge attached that has not reported yet), as `watchdog.rs`'s `JUDGE_PENDING`.
const JUDGE_PENDING: &str = "its reports come from the judge, which has not yet reported a current one for them";

/// Since Nov 30, 2026: `--no-detect` changes nothing, and the intake needs only the
/// token and `--http-listen`. A server given the token without `--no-detect` starts with the intake on and takes a
/// report; one without `--http-listen` is refused naming that flag alone.
#[test]
fn the_intake_needs_only_the_token_and_the_http_listener() {
    own_case(
        json!({"token": "ok", "no_detect": false}),
        json!([
            {"do": "v1_status", "expect": {"judge_intake": true}},
            {"do": "put_report", "rank": 0, "expect": {"status": 204}},
            {"do": "watchdog", "expect": {"unknown_ranks": [1], "reason_has": JUDGE_PENDING}},
            {"do": "report", "rank": 0, "expect": {"status": 200, "last_step": 9, "engine": "python"}},
        ]),
    );
    let document = document();
    let case = json!({"name": "own", "server": {"token": "ok", "no_detect": false, "http": false}});
    let said = Harness::new(&document, &case).refused();
    assert!(said.contains("needs --http-listen"), "{said}");
    assert!(!said.contains("--no-detect"), "{said}");
}

/// What a bare server shows (no token: no intake, no judge), with `--no-detect` as old command lines give it or
/// without: every rank reads unknown, the reason naming the judge's command and no `--no-detect`, also after a
/// restart; the status carries an empty `ranks_compared` and no `replica` or `duplicate_batches`, as a server with
/// `--no-detect` wrote it before; a rank has no report to serve.
#[test]
fn a_bare_server_reads_every_rank_unknown_naming_the_judge_also_after_a_restart() {
    let bare = json!({"unknown_ranks": [0, 1], "reason_has": NO_JUDGE, "ranks_compared": [], "replica": false,
        "duplicate_batches": false});
    for no_detect in [false, true] {
        own_case(
            json!({"token": null, "no_detect": no_detect}),
            json!([
                {"do": "v1_status", "expect": {"judge_intake": false}},
                {"do": "watchdog", "expect": bare},
                {"do": "report", "rank": 0, "expect": {"status": 404}},
                {"do": "restart", "token": null},
                {"do": "watchdog", "expect": bare},
                {"do": "report", "rank": 1, "expect": {"status": 404}},
            ]),
        );
    }
}

/// A store whose reports the server's own detectors wrote (before Nov 30, 2026) is read and served: each rank's
/// `incidents.json` of that engine, at the newest part, is served by the read API as stored (no `engine` key), and
/// with the intake on a start takes it up (I8) and judges its rank by it; a bare server serves it and reads the
/// ranks unknown, as it takes nothing up.
#[test]
fn a_store_whose_reports_the_old_engine_wrote_is_read_and_served() {
    let document = document();
    let case = json!({"name": "old-engine", "server": {"token": "ok", "no_detect": false}});
    let mut harness = Harness::new(&document, &case);
    harness.start(&json!("ok"));
    harness.stop();
    for rank in 0..2 {
        let report = crate::old_engine_report::for_rank(&harness.run, rank);
        assert_eq!(
            (report["attempt"].as_i64(), report["last_step"].as_i64()),
            (Some(1), Some(9))
        );
        std::fs::write(
            harness.rank_folder(rank).join("incidents.json"),
            serde_json::to_vec_pretty(&report).unwrap(),
        )
        .unwrap();
    }
    harness.start(&json!("ok"));
    for step in [
        json!({"do": "watchdog", "expect": {"unknown_ranks": []}}),
        json!({"do": "report", "rank": 0, "expect": {"status": 200, "last_step": 9, "engine": null, "behind": false}}),
    ] {
        harness.step(&step);
    }
    let served = harness.get(&format!("/v1/runs/{}/ranks/1/report", harness.run)).json();
    assert_eq!(
        (&served["source"], &served["rebuilds"], &served["rank"]),
        (&json!("tensorquill-server"), &json!(1), &json!(1)),
        "{served}"
    );
    harness.stop();
    harness.start(&Value::Null);
    for step in [
        json!({"do": "v1_status", "expect": {"judge_intake": false}}),
        json!({"do": "report", "rank": 0, "expect": {"status": 200, "last_step": 9, "engine": null}}),
        json!({"do": "watchdog", "expect": {"unknown_ranks": [0, 1], "reason_has": NO_JUDGE}}),
    ] {
        harness.step(&step);
    }
    harness.stop();
}
