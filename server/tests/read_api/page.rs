//! The page `--ui` serves (`tensorquill_server::page`): each file at its path with its content type, cache headers,
//! Content-Security-Policy and the frame headers; `304` for a tag the client holds; `404` for a file not listed and
//! for a path that tries to leave the folder; the `Host` and `Origin` checks on the page's files; `GET` and `HEAD`
//! only; every answer as before without `--ui`; the binary's `--ui` flag and its start line; and the rules the
//! page's own source keeps (relative URLs only, no `innerHTML`, `eval` or inline handlers).

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use object_store::local::LocalFileSystem;
use object_store::ObjectStore;
use tensorquill_server::http::{self, Api, HttpConfig};
use tensorquill_server::page::{self, FILES, PAGE_CSP};

struct Answer {
    status: u16,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

impl Answer {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).map(String::as_str)
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).to_string()
    }
}

/// A server of the read API on a free port over an empty store, with the page on or off. The store's folder is
/// leaked with the server, which runs to the test program's end.
fn listen(ui: bool) -> SocketAddr {
    let dir = tempfile::tempdir().unwrap().keep();
    std::fs::write(dir.join("store.json"), br#"{"store_id": "0123"}"#).unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(&dir).unwrap());
    let config = HttpConfig {
        store_id: Some("0123".into()),
        protocol: 7,
        ui,
        ..HttpConfig::default()
    };
    let listener = http::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.local_addr().unwrap();
    std::mem::forget(http::start(listener, Arc::new(Api::new(config, store, "".into()))).unwrap());
    address
}

/// One request, written as given and closed by the server after it; its answer's status, headers (names lowercased;
/// a header given twice keeps its last value) and body.
fn send(address: SocketAddr, request: &str) -> Answer {
    let mut stream = TcpStream::connect(address).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    stream.write_all(request.as_bytes()).unwrap();
    let mut bytes = Vec::new();
    let _ = stream.read_to_end(&mut bytes);
    let split = bytes
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .unwrap_or_else(|| panic!("no head: {}", String::from_utf8_lossy(&bytes)));
    let head = String::from_utf8_lossy(&bytes[..split]).to_string();
    let mut lines = head.split("\r\n");
    let status = lines.next().unwrap().split(' ').nth(1).unwrap().parse().unwrap();
    let headers = lines
        .filter_map(|line| line.split_once(':'))
        .map(|(name, value)| (name.trim().to_ascii_lowercase(), value.trim().to_string()))
        .collect();
    Answer {
        status,
        headers,
        body: bytes[split + 4..].to_vec(),
    }
}

fn get(address: SocketAddr, path: &str) -> Answer {
    send(
        address,
        &format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"),
    )
}

fn path_of(name: &str) -> String {
    if name == "index.html" {
        "/".to_string()
    } else {
        format!("/ui/{name}")
    }
}

/// The headers every answer on the page's paths carries: framing refused twice over, no sniffing, no referrer.
fn assert_guarded(answer: &Answer, what: &str) {
    assert_eq!(answer.header("x-frame-options"), Some("DENY"), "{what}");
    let policy = answer.header("content-security-policy").unwrap_or("");
    assert!(policy.contains("frame-ancestors 'none'"), "{what}: {policy:?}");
    assert_eq!(answer.header("x-content-type-options"), Some("nosniff"), "{what}");
    assert_eq!(answer.header("referrer-policy"), Some("no-referrer"), "{what}");
}

fn code(answer: &Answer) -> String {
    let body: serde_json::Value = serde_json::from_slice(&answer.body).unwrap_or_default();
    body["error"]["code"].as_str().unwrap_or("").to_string()
}

#[tokio::test(flavor = "multi_thread")]
async fn every_file_of_the_page_is_served_at_its_path_with_its_type_and_headers() {
    let address = listen(true);
    assert!(FILES.len() >= 3);
    for file in FILES {
        let answer = get(address, &path_of(file.name));
        assert_eq!(answer.status, 200, "{}", file.name);
        assert_eq!(answer.body, file.bytes, "{}", file.name);
        assert_eq!(answer.header("content-type"), Some(file.content_type), "{}", file.name);
        assert_eq!(
            answer.header("content-length"),
            Some(file.bytes.len().to_string().as_str())
        );
        assert_eq!(answer.header("cache-control"), Some("no-cache"), "{}", file.name);
        assert_eq!(answer.header("etag"), Some(page::etag(file)), "{}", file.name);
        assert_eq!(
            answer.header("content-security-policy"),
            Some(PAGE_CSP),
            "{}",
            file.name
        );
        assert_eq!(answer.header("x-frame-options"), Some("DENY"), "{}", file.name);
        assert_eq!(
            answer.header("x-content-type-options"),
            Some("nosniff"),
            "{}",
            file.name
        );
        assert_eq!(answer.header("referrer-policy"), Some("no-referrer"), "{}", file.name);
        assert!(answer.header("access-control-allow-origin").is_none());
    }
    assert_eq!(
        get(address, "/").header("content-type"),
        Some("text/html; charset=utf-8")
    );
    assert!(PAGE_CSP.contains("frame-ancestors 'none'"));
    for directive in [
        "default-src 'self'",
        "script-src 'self'",
        "style-src 'self'",
        "img-src 'self' data:",
        "font-src 'self'",
        "connect-src 'self'",
        "base-uri 'none'",
        "form-action 'none'",
    ] {
        assert!(PAGE_CSP.contains(directive), "{directive}");
    }
    assert!(!PAGE_CSP.contains("unsafe"), "{PAGE_CSP}");
    // The read API beside the page is as before, framing refused by the bare policy.
    let status = get(address, "/v1/status");
    assert_eq!(status.status, 200);
    assert_eq!(status.header("content-security-policy"), Some("frame-ancestors 'none'"));
    assert_eq!(status.header("x-frame-options"), Some("DENY"));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_tag_the_client_holds_is_304_with_no_body_and_head_sends_the_length_alone() {
    let address = listen(true);
    let index = &FILES[0];
    let tag = page::etag(index);
    let answer = send(
        address,
        &format!("GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nIf-None-Match: {tag}\r\nConnection: close\r\n\r\n"),
    );
    assert_eq!(answer.status, 304);
    assert!(answer.body.is_empty());
    assert_eq!(answer.header("etag"), Some(tag));
    assert_guarded(&answer, "304");
    assert_eq!(answer.header("content-security-policy"), Some(PAGE_CSP));
    assert_eq!(answer.header("cache-control"), Some("no-cache"));
    assert!(answer.header("content-length").is_none(), "{:?}", answer.headers);
    let answer = send(
        address,
        "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nIf-None-Match: \"0000000000000000\"\r\nConnection: close\r\n\r\n",
    );
    assert_eq!((answer.status, answer.body.as_slice()), (200, index.bytes));
    for file in FILES {
        let answer = send(
            address,
            &format!(
                "HEAD {} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
                path_of(file.name)
            ),
        );
        assert_eq!(answer.status, 200, "{}", file.name);
        assert!(answer.body.is_empty(), "{}", file.name);
        assert_eq!(
            answer.header("content-length"),
            Some(file.bytes.len().to_string().as_str())
        );
        assert_eq!(answer.header("content-type"), Some(file.content_type));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_file_not_listed_or_a_path_out_of_the_folder_is_404() {
    let address = listen(true);
    for path in [
        "/ui/nope.js",
        "/ui/",
        "/ui",
        "/index.html",
        "/app.css",
        "/ui/../index.html",
        "/ui/js/../app.css",
        "/ui/%2e%2e/index.html",
        "/ui/..%2findex.html",
        "/ui//app.css",
        "/ui/app.css/",
        "/ui/APP.CSS",
        "/ui/%61pp.css",
        "/ui/../../Cargo.toml",
        "/ui/../src/main.rs",
    ] {
        let answer = get(address, path);
        assert_eq!((answer.status, code(&answer)), (404, "not_found".to_string()), "{path}");
        assert_eq!(answer.header("content-type"), Some("application/json"), "{path}");
        assert_eq!(answer.header("x-frame-options"), Some("DENY"), "{path}");
        assert_eq!(
            answer.header("content-security-policy"),
            Some("frame-ancestors 'none'"),
            "{path}"
        );
        if path.starts_with("/ui/") {
            assert_guarded(&answer, path);
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn the_page_s_files_pass_the_host_and_origin_checks_and_take_get_and_head_only() {
    let address = listen(true);
    for path in ["/", "/ui/app.css", "/ui/js/main.js", "/ui/nope.js"] {
        let answer = send(
            address,
            &format!("GET {path} HTTP/1.1\r\nHost: evil.example\r\nConnection: close\r\n\r\n"),
        );
        assert_eq!(
            (answer.status, code(&answer)),
            (403, "host_not_allowed".to_string()),
            "{path}"
        );
        assert_guarded(&answer, path);
        let answer = send(
            address,
            &format!(
                "GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://evil.example\r\nConnection: close\r\n\r\n"
            ),
        );
        assert_eq!(
            (answer.status, code(&answer)),
            (403, "origin_not_allowed".to_string()),
            "{path}"
        );
        assert_guarded(&answer, path);
        let answer = send(
            address,
            &format!(
                "GET {path} HTTP/1.1\r\nHost: localhost:9\r\nOrigin: http://localhost:9\r\nConnection: close\r\n\r\n"
            ),
        );
        assert_eq!(answer.status, if path == "/ui/nope.js" { 404 } else { 200 }, "{path}");
        for method in ["POST", "PUT", "DELETE", "OPTIONS"] {
            let answer = send(
                address,
                &format!(
                    "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                ),
            );
            assert_eq!(
                (answer.status, code(&answer)),
                (405, "method_not_allowed".to_string()),
                "{method} {path}"
            );
            assert_eq!(answer.header("allow"), Some("GET, HEAD"));
            assert_guarded(&answer, &format!("{method} {path}"));
        }
    }
}

/// Without `--ui` the page's paths are answered as any path the read API does not have, with the same headers, and
/// the paths it has as before: the page adds nothing to a server that was not asked for it.
#[tokio::test(flavor = "multi_thread")]
async fn without_ui_every_answer_is_as_before() {
    let off = listen(false);
    let on = listen(true);
    let unknown = get(off, "/no-such-path");
    let names = |answer: &Answer| answer.headers.keys().cloned().collect::<Vec<_>>();
    assert_eq!(
        names(&unknown),
        [
            "connection",
            "content-length",
            "content-security-policy",
            "content-type",
            "date",
            "x-frame-options"
        ]
    );
    for path in ["/", "/ui/app.css", "/ui/js/main.js", "/ui/nope.js", "/?x=1"] {
        let answer = get(off, path);
        assert_eq!(answer.status, 404, "{path}");
        assert_eq!(answer.text(), unknown.text(), "{path}");
        assert_eq!(names(&answer), names(&unknown), "{path}");
        assert_eq!(answer.header("content-security-policy"), Some("frame-ancestors 'none'"));
        assert_eq!(answer.header("x-frame-options"), Some("DENY"));
        assert!(
            answer.text().contains("the read API has no such path"),
            "{}",
            answer.text()
        );
    }
    let answer = send(off, "HEAD / HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    assert_eq!(answer.status, 404);
    for path in ["/v1/status", "/v1/runs", "/v1/runs/none", "/healthz", "/v1/nothing"] {
        let (before, after) = (get(off, path), get(on, path));
        assert_eq!((before.status, before.text()), (after.status, after.text()), "{path}");
        assert_eq!(names(&before), names(&after), "{path}");
        for name in ["content-type", "content-security-policy", "x-frame-options"] {
            assert_eq!(before.header(name), after.header(name), "{path} {name}");
        }
    }
}

/// The page's folder and `page::FILES` name the same files: one added to the folder and not to the list (or the
/// reverse) is found here, not by a user.
#[test]
fn the_list_of_files_is_the_folder() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("ui");
    let mut on_disk = Vec::new();
    walk(&root, &root, &mut on_disk);
    on_disk.sort();
    let mut listed: Vec<String> = FILES.iter().map(|file| file.name.to_string()).collect();
    listed.sort();
    assert_eq!(on_disk, listed);
}

fn walk(root: &Path, folder: &Path, out: &mut Vec<String>) {
    for entry in std::fs::read_dir(folder).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            walk(root, &path, out);
        } else {
            let name = path.strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/");
            if name != ".DS_Store" && !name.ends_with("/.DS_Store") {
                out.push(name);
            }
        }
    }
}

/// The page's own text files (vendored files exempted by name, below) ask for nothing outside this server and put
/// no run's text into the page as markup: no absolute URL in a string, `url(`, `import`, `src` or `href` (`http:`,
/// `https:`, `//host`, or a path from the root), no `innerHTML`, `outerHTML`, `insertAdjacentHTML`,
/// `document.write`, `eval`, `new Function` or string timers, no inline handler (`onclick=`) or inline
/// `<script>` or `style=` in the HTML.
#[test]
fn the_page_s_source_keeps_to_relative_urls_and_sets_no_markup() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("ui");
    let checked = page_sources(&root);
    assert!(checked.iter().any(|(name, _)| name == "index.html"));
    assert!(checked.iter().any(|(name, _)| name.ends_with(".js")));
    for (name, text) in &checked {
        let problems = source_problems(name, text);
        assert!(problems.is_empty(), "{name}: {problems:?}");
    }
    // The rules find what they are for.
    for (name, bad) in [
        ("a.js", "fetch(\"/v1/runs\")"),
        ("a.js", "fetch('http://example.com/x')"),
        ("a.js", "const u = `https://cdn.example/x.js`;"),
        ("a.js", "import x from \"//cdn.example/x.js\";"),
        ("a.js", "el.innerHTML = text;"),
        ("a.js", "el.insertAdjacentHTML('beforeend', t)"),
        ("a.js", "eval(text)"),
        ("a.js", "new Function('return 1')"),
        ("a.js", "setTimeout(\"go()\", 5)"),
        ("a.css", "@font-face { src: url(/ui/font.woff2); }"),
        ("a.css", "@import url(\"https://fonts.example/x.css\");"),
        ("index.html", "<script src=\"/ui/js/main.js\"></script>"),
        ("index.html", "<a href=\"https://example.com\">x</a>"),
        ("index.html", "<button onclick=\"go()\">x</button>"),
        ("index.html", "<script>go()</script>"),
        ("index.html", "<p style=\"color: red\">x</p>"),
    ] {
        assert!(!source_problems(name, bad).is_empty(), "not found in {name}: {bad}");
    }
    for (name, good) in [
        ("a.js", "fetch(\"./v1/runs\")"),
        ("a.js", "// a comment that names https://example.com is not a request"),
        (
            "a.js",
            "document.createElementNS(\"http://www.w3.org/2000/svg\", \"svg\")",
        ),
        ("a.js", "const half = a / b; const path = \"./ui/x\";"),
        ("a.css", "@font-face { src: url(\"../fonts/x.woff2\"); }"),
        (
            "index.html",
            "<script type=\"module\" src=\"./ui/js/main.js\"></script>",
        ),
    ] {
        assert!(
            source_problems(name, good).is_empty(),
            "{name}: {good}: {:?}",
            source_problems(name, good)
        );
    }
}

/// Vendored files, exempted from the source rules by name: they are third-party code kept as released (uPlot
/// sets its own markup on elements it creates, from no run's text) and licence texts that name their sources.
const VENDORED: [&str; 4] = [
    "vendor/uPlot.iife.min.js",
    "vendor/uPlot.min.css",
    "vendor/LICENSE",
    "fonts/OFL.txt",
];

fn page_sources(root: &Path) -> Vec<(String, String)> {
    let mut names = Vec::new();
    walk(root, root, &mut names);
    names
        .into_iter()
        .filter(|name| !VENDORED.contains(&name.as_str()))
        .filter(|name| {
            [".html", ".css", ".js", ".svg", "README"]
                .iter()
                .any(|end| name.ends_with(end))
        })
        .map(|name| {
            let text = std::fs::read_to_string(root.join(&name)).unwrap();
            (name, text)
        })
        .collect()
}

/// The SVG namespace, a name and never fetched: the one absolute URL a page that draws SVG must write.
const SVG_NAMESPACE: &str = "http://www.w3.org/2000/svg";

fn source_problems(name: &str, text: &str) -> Vec<String> {
    let mut problems = Vec::new();
    let code = without_comments(name, text).replace(SVG_NAMESPACE, "");
    let absolute = |value: &str| {
        let value = value.trim();
        value.starts_with("http:") || value.starts_with("https:") || value.starts_with("//") || value.starts_with('/')
    };
    // Every quoted string and every url(...) is a place a URL can be named.
    for value in quoted(&code).into_iter().chain(css_urls(&code)) {
        if absolute(&value) && !value.trim().is_empty() && value.trim() != "/" {
            problems.push(format!("an absolute URL or a path from the root: {value:?}"));
        }
        if value.contains("http://") || value.contains("https://") {
            problems.push(format!("a URL: {value:?}"));
        }
    }
    for word in [
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        "eval(",
        "new Function",
        "createContextualFragment",
        "srcdoc",
    ] {
        if code.contains(word) {
            problems.push(format!("uses {word}"));
        }
    }
    for timer in ["setTimeout(\"", "setTimeout('", "setInterval(\"", "setInterval('"] {
        if code.contains(timer) {
            problems.push("a timer given a string".to_string());
        }
    }
    if name.ends_with(".html") || name.ends_with(".svg") {
        let lower = code.to_ascii_lowercase();
        let mut at = 0;
        while let Some(found) = lower[at..].find(" on") {
            let start = at + found + 3;
            let rest = &lower[start..];
            let word: String = rest.chars().take_while(|c| c.is_ascii_alphabetic()).collect();
            if !word.is_empty() && rest[word.len()..].trim_start().starts_with('=') {
                problems.push(format!("an inline handler on{word}="));
            }
            at = start;
        }
        if lower.contains("style=") || lower.contains("<style") {
            problems.push("inline style".to_string());
        }
        let mut at = 0;
        while let Some(found) = lower[at..].find("<script") {
            let start = at + found;
            let tag_end = lower[start..].find('>').map_or(lower.len(), |end| start + end);
            let tag = &lower[start..tag_end];
            if !tag.contains("src=") {
                problems.push("an inline script".to_string());
            }
            at = tag_end;
        }
    }
    problems
}

/// The text without comments: `/* ... */` in CSS and JS, `// ...` to the line's end in JS (not inside a string),
/// `<!-- ... -->` in HTML.
fn without_comments(name: &str, text: &str) -> String {
    if name.ends_with(".html") || name.ends_with(".svg") {
        let mut out = String::new();
        let mut rest = text;
        while let Some(start) = rest.find("<!--") {
            out.push_str(&rest[..start]);
            rest = rest[start..].find("-->").map_or("", |end| &rest[start + end + 3..]);
        }
        out.push_str(rest);
        return out;
    }
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::new();
    let mut at = 0;
    let mut quote: Option<char> = None;
    let js = name.ends_with(".js");
    while at < chars.len() {
        let c = chars[at];
        if let Some(open) = quote {
            out.push(c);
            if c == '\\' && at + 1 < chars.len() {
                out.push(chars[at + 1]);
                at += 2;
                continue;
            }
            if c == open {
                quote = None;
            }
            at += 1;
            continue;
        }
        if c == '/' && chars.get(at + 1) == Some(&'*') {
            let mut end = at + 2;
            while end + 1 < chars.len() && !(chars[end] == '*' && chars[end + 1] == '/') {
                end += 1;
            }
            at = end + 2;
            continue;
        }
        if js && c == '/' && chars.get(at + 1) == Some(&'/') {
            while at < chars.len() && chars[at] != '\n' {
                at += 1;
            }
            continue;
        }
        if c == '"' || c == '\'' || c == '`' {
            quote = Some(c);
        }
        out.push(c);
        at += 1;
    }
    out
}

/// The strings quoted in `text` with `"`, `'` or a backtick.
fn quoted(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut at = 0;
    while at < chars.len() {
        let open = chars[at];
        if open == '"' || open == '\'' || open == '`' {
            let mut value = String::new();
            at += 1;
            while at < chars.len() && chars[at] != open {
                if chars[at] == '\\' && at + 1 < chars.len() {
                    value.push(chars[at + 1]);
                    at += 2;
                    continue;
                }
                value.push(chars[at]);
                at += 1;
            }
            out.push(value);
        }
        at += 1;
    }
    out
}

/// What each `url(...)` of a style sheet names, quoted or not.
fn css_urls(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("url(") {
        let after = &rest[start + 4..];
        let end = after.find(')').unwrap_or(after.len());
        out.push(after[..end].trim().trim_matches(|c| c == '"' || c == '\'').to_string());
        rest = &after[end..];
    }
    out
}

/// `--ui` with no address listens on the read API's own port, 127.0.0.1:50052, and says the page's address; with
/// `--http-listen` it serves the page there. The first is read from what the server prints, whether the port was
/// free (it serves) or taken (its one line names the address).
#[test]
fn the_ui_flag_takes_the_default_address_or_the_one_given_and_prints_the_page_s_address() {
    let dir = tempfile::tempdir().unwrap();
    let (mut child, said) = start(
        &dir.path().join("store"),
        &["--ui", "--http-listen", "127.0.0.1:0"],
        dir.path(),
    );
    let address = wait_for(&said, "tensorquill-server http on ");
    let line = wait_for(&said, "tensorquill-server page on ");
    assert_eq!(line, format!("http://{address}/"));
    let address: SocketAddr = address.parse().unwrap();
    let answer = get(address, "/");
    assert_eq!(answer.status, 200);
    assert_eq!(answer.body, FILES[0].bytes);
    let _ = child.kill();
    let _ = child.wait();

    let (mut child, said) = start(&dir.path().join("store"), &["--http-listen", "127.0.0.1:0"], dir.path());
    let address: SocketAddr = wait_for(&said, "tensorquill-server http on ").parse().unwrap();
    assert_eq!(get(address, "/").status, 404);
    std::thread::sleep(Duration::from_millis(200));
    assert!(!said.lock().unwrap().contains("page on"), "{}", said.lock().unwrap());
    let _ = child.kill();
    let _ = child.wait();

    let (mut child, said) = start(&dir.path().join("store"), &["--ui"], dir.path());
    let began = Instant::now();
    loop {
        let text = said.lock().unwrap().clone();
        if text.contains("tensorquill-server http on 127.0.0.1:50052") {
            assert!(
                text.contains("tensorquill-server page on http://127.0.0.1:50052/"),
                "{text}"
            );
            break;
        }
        if text.contains("127.0.0.1:50052") && text.contains("--http-listen 127.0.0.1:0") {
            break;
        }
        assert!(began.elapsed() < Duration::from_secs(30), "{text}");
        std::thread::sleep(Duration::from_millis(50));
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn start(store: &PathBuf, args: &[&str], state: &Path) -> (std::process::Child, Arc<Mutex<String>>) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
        .env("XDG_STATE_HOME", state)
        .env("XDG_CACHE_HOME", state)
        .args(args)
        .arg("--store")
        .arg(store)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let said = Arc::new(Mutex::new(String::new()));
    for output in [
        Box::new(child.stdout.take().unwrap()) as Box<dyn Read + Send>,
        Box::new(child.stderr.take().unwrap()),
    ] {
        let said = Arc::clone(&said);
        std::thread::spawn(move || {
            for line in BufReader::new(output).lines().map_while(Result::ok) {
                said.lock().unwrap().push_str(&(line + "\n"));
            }
        });
    }
    (child, said)
}

fn wait_for(said: &Arc<Mutex<String>>, prefix: &str) -> String {
    let began = Instant::now();
    loop {
        let text = said.lock().unwrap().clone();
        if let Some(rest) = text.lines().find_map(|line| line.strip_prefix(prefix)) {
            return rest.trim().to_string();
        }
        assert!(began.elapsed() < Duration::from_secs(30), "no {prefix:?}: {text}");
        std::thread::sleep(Duration::from_millis(50));
    }
}
