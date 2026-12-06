use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use clap::parser::ValueSource;
use clap::{CommandFactory, FromArgMatches, Parser, Subcommand};
use tensorquill_server::catalog::{self, Catalog, CatalogConfig, CatalogSetting, CatalogStart};
use tensorquill_server::folder::offset::OffsetStore;
use tensorquill_server::folder::store::{
    default_store, make as make_default_store, not_inside_records, records_inside_store, records_real_path,
    store_inside_records, write_source,
};
use tensorquill_server::folder::to_ingest_fr4::Fr4Sink;
use tensorquill_server::folder::{self, FolderConfig, Progress};
use tensorquill_server::http::{self, Api, HttpConfig};
use tensorquill_server::ingest::{Ingest, IngestConfig, DEFAULT_FLUSH_STEPS, DEFAULT_QUOTA_BYTES};
use tensorquill_server::judge::{self, JudgeToken};
use tensorquill_server::read::{CatalogIndex, Index, NoIndex};
use tensorquill_server::say_err;
use tensorquill_server::server::{check_bind, cleartext_token, serve_limited, Keepalive, Limits, ReceiveBudget, Tls};
use tensorquill_server::storage::{remove_staging, Error, Storage, StoreOptions};
use tensorquill_server::store_lock::{self, Chosen, Mode};
use tensorquill_server::watchdog::check_silent_factor;
use tokio::net::TcpListener;

/// The one number the Python SDK checks before it runs this binary (`tensorquill-server protocol`). It goes up
/// by one whenever what the SDK relies on in this binary changes in a way an SDK built for the old number would
/// get wrong. `PROTOCOL` in `sdk/src/tensorquill/judge.py` is the same number, and `python -m tensorquill serve`
/// refuses a binary that prints another.
///
/// 6 (Nov 30, 2026, the one-engine work): the server's own detectors and its `detect` subcommand are gone (the
/// detectors run in Python, in the judge that `serve` starts beside the server, which hands its reports over
/// the judge's intake), and so is `--thresholds`. An SDK built for 5 runs `detect`, which a binary of 6 does
/// not have. The numbers before are kept below as they were written, when they counted what `detect` read,
/// took or printed.
///
/// 7 (Nov 30, 2026): two more incident kinds, `routing_entropy_collapse` (an anomaly, judged from one rank's
/// records) and `replica_activation_mismatch` (an invariant, a comparison across ranks), in the class table
/// (`watchdog::INCIDENT_CLASSES`, 35 kinds). A binary of 6 classes neither, and its run state counts a kind it does
/// not know as an incident.
///
/// 8 since Dec 5, 2026: the upload proof (batch metadata version 3, the record's hash and place, the ledger, seven
/// verdict counts in the acknowledgement). A sender of 8 sends metadata version 3, which a binary of 7 refuses, and
/// reads the seven counts a binary of 7 does not give.
///
/// 3 (Nov 19, 2026, lanes W2 and W3, once for both): attempts are ordered by when each was first
/// seen, not by number (contract 1: `attempts.json`, the report's `attempt_order`, rows grouped in
/// order of first appearance), and a capture that stopped has a watchdog state of its own
/// (contract 3: `capture_stopped`).
///
/// 4 (Nov 21, 2026, wave AF-W): `detect --follow`, the detectors kept between looks for the SDK's
/// `--watch` with the Rust detectors. What `detect` and `detect --samples` print is unchanged; an
/// SDK built for 4 runs a `--watch` through `--follow`, which a binary of 3 does not have.
///
/// 5 (Nov 24, 2026, wave AL, `WAVE_AL_CONTRACT.md`): protocol 5's row layout, which `detect` reads.
/// `layers` and `moe_stats` are typed map columns in the model's order (`layers_json` and
/// `moe_stats_json` are still read where a batch has them), the probe is split into `probe_json`,
/// `probe_maps` and `probe_histograms` (no detector reads the last two), and a row carries
/// row version 2 with the record's own version in `record_version`. An SDK built for 5 sends
/// row version 2, which a binary of 4 refuses.
const PROTOCOL: u32 = 8;

/// Self-hosted TensorQuill ingest: Arrow Flight DoPut in, partitioned Parquet out.
#[derive(Parser)]
#[command(name = "tensorquill-server", version, subcommand_negates_reqs = true)]
struct Args {
    #[command(subcommand)]
    command: Option<Command>,
    /// Address to listen on for senders (Arrow Flight DoPut): the server ingests, and takes the store's ingest lock.
    /// The default is used when neither --listen nor --http-listen is given. Anything but loopback needs
    /// TENSORQUILL_TOKEN or --allow-unauthenticated. Not with --records, which has no Flight listener in this version.
    #[arg(long, default_value = "127.0.0.1:50051")]
    listen: SocketAddr,
    /// A folder of the SDK's rank files (tensorquill-out/<run_id>.rank<N>.jsonl or .jsonl.gz) to read and store, as a
    /// sender would send them; the folder is never written into. Without --store the parts go to a store
    /// in your cache folder, one per records folder, printed at start. No Flight listener: a job that
    /// streams live (endpoint=) and a folder read cannot feed one server in this version.
    #[arg(long, value_name = "DIR")]
    records: Option<PathBuf>,
    /// Serve the read API (HTTP/1.1, JSON, GET only) on this address, beside the Flight listener: the
    /// runs, their reports and status, a bounded series and a paged scan of a rank's stored rows. Off
    /// unless given. Loopback only (127.0.0.0/8 or ::1) until reads have a token; a store on local disk
    /// only. 127.0.0.1:0 takes a free port; the address taken is printed. Without --listen and without --records
    /// the server is a viewer: it binds no Flight port, takes no ingest lock and never writes to the store, and an
    /// ingest server started beside it, before or after, takes the store.
    #[arg(long, value_name = "ADDR")]
    http_listen: Option<SocketAddr>,
    /// Serve the page: a read-only web page of the runs, their incidents and ranks, at the read API's address
    /// (http://<ADDR>/). Turns on --http-listen 127.0.0.1:50052 when no --http-listen is given, and is then that
    /// flag in every other way (without --listen or --records the server is a viewer).
    #[arg(long)]
    ui: bool,
    /// A Host name the read API answers besides localhost, 127.0.0.1 and [::1] (with any port), such
    /// as the name a proxy or a tunnel sends; give it once a name, without a port.
    #[arg(long = "allow-host", value_name = "NAME")]
    allow_host: Vec<String>,
    /// The catalog, a SQLite index of the store on this machine's own disk that the read API answers
    /// from: a file to keep it in, or off. By default it is kept in the state folder
    /// ($XDG_STATE_HOME/tensorquill, or ~/.local/state/tensorquill) when that is on a local disk, else
    /// in a per-user folder under the temporary folder, else off, and said. Never under the store.
    #[arg(long, value_name = "PATH|off")]
    catalog: Option<String>,
    /// Where Parquet parts go: file:///var/lib/tensorquill, s3://bucket/prefix, gs://bucket/prefix, or a directory.
    /// Optional with --records (a store in your cache folder), required without it.
    #[arg(long, required_unless_present = "records")]
    store: Option<String>,
    /// PEM certificate chain; with --tls-key, serve TLS (senders then use grpcs://).
    #[arg(long, requires = "tls_key")]
    tls_cert: Option<PathBuf>,
    /// PEM private key for --tls-cert.
    #[arg(long, requires = "tls_cert")]
    tls_key: Option<PathBuf>,
    /// Listen beyond loopback with no token check.
    #[arg(long)]
    allow_unauthenticated: bool,
    /// Senders must present this as `Authorization: Bearer <token>`.
    #[arg(long, env = "TENSORQUILL_TOKEN", hide_env_values = true)]
    token: Option<String>,
    /// Cap on buffered Arrow bytes across all streams, in MiB.
    #[arg(long, default_value_t = DEFAULT_QUOTA_BYTES / (1024 * 1024))]
    quota_mib: usize,
    /// Write a rank's Parquet part once it holds this many steps.
    #[arg(long, default_value_t = DEFAULT_FLUSH_STEPS)]
    flush_steps: usize,
    /// Write a rank's Parquet part once its oldest step has waited this many seconds.
    #[arg(long, default_value_t = 10.0, value_parser = seconds)]
    flush_seconds: f64,
    /// A rank with no new step for this long (or this many times its own usual time between
    /// batches, if that is longer) is reported silent in runs/<run_id>/watchdog.json. Set it
    /// above your longest evaluation or checkpoint pause; the default is not calibrated.
    #[arg(long, default_value_t = 300.0, value_parser = seconds)]
    silent_seconds: f64,
    /// A rank quiet for longer than this is reported `critical`; between --silent-seconds and this it is a `warning`.
    #[arg(long, default_value_t = 900.0, value_parser = seconds)]
    critical_seconds: f64,
    /// A phase other than training (evaluation, a checkpoint) that shows no sign of work is called a suspected hang after this long.
    #[arg(long, default_value_t = 1800.0, value_parser = seconds)]
    pause_seconds: f64,
    /// A rank that has stored no batch and shown no training step (it is compiling, loading data, in its
    /// first collective, or sends no heartbeat) is `starting` for this long since its last sign of work,
    /// then reported silent, and `critical` --critical-seconds later. Set it above your longest startup;
    /// the default is not calibrated. A rank whose heartbeats show it stepping is not limited by this.
    #[arg(long, default_value_t = 1800.0, value_parser = seconds)]
    start_seconds: f64,
    /// How many times a rank's usual time between batches it may stay quiet before it is silent:
    /// 0 for --silent-seconds alone, or a finite number above 1.
    #[arg(long, default_value_t = 5.0, value_parser = factor)]
    silent_factor: f64,
    /// Look at each run's progress this often and rewrite runs/<run_id>/watchdog.json when its verdict
    /// changed, and every third look while the run is unfinished; 0 turns the file off. Any other value is at
    /// least 0.01 (10 ms).
    #[arg(long, default_value_t = 10.0, value_parser = seconds)]
    watchdog_seconds: f64,
    /// Accepted and changes nothing, so command lines written before keep working: the server has no detectors of
    /// its own since Nov 30, 2026 (a rank's report comes from the judge, through the judge's intake, which
    /// TENSORQUILL_JUDGE_TOKEN turns on).
    #[arg(long)]
    no_detect: bool,
    /// How long a failing request to S3 or GCS is retried before the stream is told the store is unavailable
    /// (the sender keeps its rows and tries again). Also bounds each wait for a failing store at SIGTERM:
    /// a write in progress, then the last parts, then the stopped status.
    #[arg(long, default_value_t = 30.0, value_parser = seconds)]
    store_retry_seconds: f64,
    /// Do not sync what is written to a store on local disk before its rows are acknowledged. By default every part,
    /// scalars object, status and report is synced to the disk with its folder before the write returns, so a row
    /// acknowledged survives a power loss; on an Apple M1 Pro's SSD that cost 2.5 to 6 times the ingest rate
    /// (server/README.md). S3 and GCS are not affected.
    #[arg(long)]
    no_fsync: bool,
    /// Flight connections open at once; one more is closed as soon as it is accepted, and its sender tries again at its
    /// backoff. A rank of the SDK holds two (its stream and its heartbeat). By default, what the process may open (its
    /// soft limit on descriptors, raised to the hard one at start) less 256 kept back for the store, the catalog and
    /// the read API, at least 16 and at most 8,192 (65,536 until Dec 4, 2026); the number is said at start. A
    /// connection of one stream can hold about 0.75 MB the server has not taken yet (server/README.md). A number given
    /// may be above 8,192, and is taken as at most what the process may open less what is kept back.
    #[arg(long)]
    max_connections: Option<usize>,
    /// Streams one Flight connection may have open at once (a sender of the SDK opens one; none was set before, so any
    /// number). A client with more long-lived streams on one connection waits for a place.
    #[arg(long, default_value_t = 100)]
    max_streams_per_connection: u32,
    /// Bytes of Flight messages being received at once, across every stream, in MiB (1 to 4095). A message of 16 KiB
    /// or more is read once its length fits; past this a new message waits until one before it has been taken, and
    /// is refused with RESOURCE_EXHAUSTED (which a sender retries) after waiting 10 s. A message larger than this is
    /// read once all of it is free, and said on standard error once a stream.
    #[arg(long, default_value_t = 128)]
    receive_mib: u32,
    /// A Flight connection that has not started HTTP/2 within this long (or finished its TLS handshake) is closed.
    #[arg(long, default_value_t = 10.0, value_parser = seconds)]
    handshake_seconds: f64,
    /// A sender's connection that has sent nothing for this long is sent an HTTP/2 PING (and TCP keepalive probes
    /// start after it), so that a sender whose host was cut off or lost power, which closes nothing, is found gone:
    /// its stream is then dropped, the rank `reconnecting` and then `lost`. 0 turns both off.
    #[arg(long, default_value_t = 30.0, value_parser = seconds)]
    keepalive_seconds: f64,
    /// A PING not answered within this long closes the sender's connection (and TCP probes take about as long).
    /// A sender stopped whole for longer (SIGSTOP, a debugger that stops every thread) is found gone and sends again
    /// from its offset when it goes on. A timeout longer than --keepalive-seconds is taken as it is: one PING is
    /// outstanding at a time, so a sender gone is found the interval and then the timeout after it last sent.
    #[arg(long, default_value_t = 20.0, value_parser = seconds)]
    keepalive_timeout_seconds: f64,
    /// A run with no stream open, whose ranks have all been disconnected or finished for this many hours,
    /// is given up: its watchdog.json is no longer refreshed and a restarted server does not take it up
    /// again. 0 never gives a run up.
    #[arg(long, default_value_t = 72.0, value_parser = hours)]
    abandon_hours: f64,
    /// Stop as SIGTERM stops the server (its last flush stored, the store left whole and its lock freed) within
    /// about a second of the process that started it ending, seen as this process's parent changing. For a
    /// supervisor that runs the server as its child (python -m tensorquill serve), so that killing the supervisor
    /// never leaves the server running. With =PID, the supervisor's own pid: a server whose parent is not that
    /// process when it starts (the supervisor ended before) stops at once. Unix only.
    #[arg(long, value_name = "PID", num_args = 0..=1, require_equals = true, default_missing_value = "0")]
    exit_with_parent: Option<u32>,
}

#[derive(Subcommand)]
enum Command {
    /// Print the protocol number and exit: one whole number on a line of its own. The Python SDK
    /// runs a binary only when this is the number it was built for.
    Protocol,
}

/// A number of seconds the server can hold as a duration: finite, zero or more, and at most ten
/// years (`MAX_FLAG_SECONDS`). A flag that is not one is refused with its name, where it panicked
/// with exit code 101 (RS15).
fn seconds(text: &str) -> Result<f64, String> {
    let value: f64 = text
        .trim()
        .parse()
        .map_err(|_| format!("`{text}` is not a number of seconds"))?;
    duration(value).map(|_| value)
}

/// A silence factor the watchdog can use (`watchdog::check_silent_factor`), refused at startup with
/// the flag's name otherwise.
fn factor(text: &str) -> Result<f64, String> {
    let value: f64 = text.trim().parse().map_err(|_| format!("`{text}` is not a number"))?;
    check_silent_factor(value)
}

/// A number of hours that is a duration in seconds, as `seconds`.
fn hours(text: &str) -> Result<f64, String> {
    let value: f64 = text
        .trim()
        .parse()
        .map_err(|_| format!("`{text}` is not a number of hours"))?;
    duration(value * 3600.0).map(|_| value)
}

/// The longest duration any flag takes, ten years of 365 days (315,360,000 s; 87,600 for `--abandon-hours`), and so
/// also what is derived from one (three times `--watchdog-seconds`). Longer values passed the checks before Dec 2, 2026
/// and could not be added to the clock: `--keepalive-seconds 1e19` made every connection panic inside hyper, and a
/// window that large read as one that had already passed.
const MAX_FLAG_SECONDS: f64 = 10.0 * 365.0 * 24.0 * 3600.0;

fn duration(seconds: f64) -> Result<Duration, String> {
    if !seconds.is_finite() || seconds < 0.0 {
        return Err(format!(
            "{seconds} is not a duration: give a finite number, zero or more"
        ));
    }
    if seconds > MAX_FLAG_SECONDS {
        return Err(format!(
            "{seconds} seconds is longer than the server takes: at most ten years ({MAX_FLAG_SECONDS} s)"
        ));
    }
    Duration::try_from_secs_f64(seconds).map_err(|_| format!("{seconds} seconds is longer than the server can hold"))
}

/// The shortest look of the watchdog other than none, the timed flush's shortest tick.
const SHORTEST_WATCHDOG: Duration = Duration::from_millis(10);

/// `--watchdog-seconds` as the status writer's interval: zero turns the file off, and a value above zero is at least
/// [`SHORTEST_WATCHDOG`]. A smaller one is refused: below a nanosecond it was held as zero, which turned the file off
/// with nothing said, and just above it the writer looked at every run without a pause.
fn watchdog_interval(seconds: f64) -> Result<Duration, String> {
    let interval = flag("--watchdog-seconds", seconds)?;
    if seconds > 0.0 && interval < SHORTEST_WATCHDOG {
        return Err(format!(
            "--watchdog-seconds: {seconds} is above 0 and shorter than {} s: give 0 to turn watchdog.json off, or {} or more",
            SHORTEST_WATCHDOG.as_secs_f64(),
            SHORTEST_WATCHDOG.as_secs_f64()
        ));
    }
    Ok(interval)
}

/// The keepalive of Flight's connections (`server::Keepalive`): off at an interval of zero; a timeout of zero with
/// an interval is refused, since every connection would then be closed at its first PING.
fn keepalive(interval: f64, timeout: f64) -> Result<Keepalive, String> {
    let interval = flag("--keepalive-seconds", interval)?;
    let timeout = flag("--keepalive-timeout-seconds", timeout)?;
    if interval.is_zero() {
        return Ok(Keepalive {
            interval: None,
            timeout,
        });
    }
    if timeout.is_zero() {
        return Err(
            "--keepalive-timeout-seconds 0 would close every connection at its first ping: give a number \
                    of seconds above 0, or turn keepalive off with --keepalive-seconds 0"
                .into(),
        );
    }
    Ok(Keepalive {
        interval: Some(interval),
        timeout,
    })
}

/// The flags of [`flight_limits`].
struct FlightFlags {
    max_connections: Option<usize>,
    max_streams_per_connection: u32,
    receive_mib: u32,
    handshake_seconds: f64,
}

/// Descriptors kept back for the store, the catalog and the read API when the connection cap is set from the limit.
const DESCRIPTORS_KEPT: u64 = 256;
/// The fewest connections the cap takes, whatever the limit, and the most it takes by default, where the limit is
/// unlimited or large (a Mac's 10,240 included). `--max-connections` may go above the most, up to the limit less what
/// is kept back. The most was 65,536 until Dec 4, 2026, which let a default server on a Linux host whose hard limit is
/// a million take 65,536 connections, each holding what its sender had sent and the server had not read.
const FEWEST_CONNECTIONS: u64 = 16;
const MOST_CONNECTIONS: u64 = 8_192;
/// The cap by default where the descriptor limit cannot be read (not Unix).
const CONNECTIONS_UNREAD: usize = 1024;

/// The cap on Flight connections, from `--max-connections` (`given`) and the descriptor limit this process ends up
/// with (`open`): by default the limit less [`DESCRIPTORS_KEPT`], between [`FEWEST_CONNECTIONS`] and
/// [`MOST_CONNECTIONS`]; a number given is taken down to the limit less what is kept back. With the line the server
/// says at start. Until Dec 2, 2026 (from earlier that day) the default was 1,024 whatever the limit, which closed
/// connections at about 512 ranks of the SDK.
fn connection_cap(given: Option<usize>, open: Option<u64>) -> (usize, String) {
    let room = |open: u64| open.saturating_sub(DESCRIPTORS_KEPT).max(FEWEST_CONNECTIONS.min(open));
    let count = |n: u64| usize::try_from(n).unwrap_or(usize::MAX);
    match (given, open) {
        (Some(given), Some(open)) if given as u64 > room(open) => {
            let cap = room(open);
            (
                count(cap),
                format!(
                    "tensorquill-server: at most {cap} Flight connections: --max-connections {given} is more than this \
                     process may open ({open} descriptors, {} of them kept back for the store, the catalog and the \
                     read API)",
                    open - cap
                ),
            )
        }
        (Some(given), _) => (
            given,
            format!("tensorquill-server: at most {given} Flight connections (--max-connections)"),
        ),
        (None, Some(open)) if room(open) > MOST_CONNECTIONS => (
            count(MOST_CONNECTIONS),
            format!(
                "tensorquill-server: at most {MOST_CONNECTIONS} Flight connections, two a rank of the SDK: the most \
                 taken by default (this process may open {open} descriptors; --max-connections sets another number, \
                 up to {})",
                room(open)
            ),
        ),
        (None, Some(open)) => {
            let cap = room(open);
            (
                count(cap),
                format!(
                    "tensorquill-server: at most {cap} Flight connections, two a rank of the SDK: this process may open \
                     {open} descriptors, {} of them kept back for the store, the catalog and the read API \
                     (--max-connections sets another number)",
                    open.saturating_sub(cap)
                ),
            )
        }
        (None, None) => (
            CONNECTIONS_UNREAD,
            format!(
                "tensorquill-server: at most {CONNECTIONS_UNREAD} Flight connections, two a rank of the SDK: the \
                 descriptor limit cannot be read here (--max-connections sets another number)"
            ),
        ),
    }
}

/// Where the start looks for the staging files a write stopped part-way left (`storage::remove_staging`): the root of
/// a store on local disk, by the ingest server that holds its lock on a filesystem read as local (`watched`). None on
/// an object store (it has no root here, and an unfinished upload there is the service's to expire), and none where
/// the lock is not enforced (a filesystem without locks, or a network one where a server on another machine may be
/// in the middle of a write). A read-only server never comes here: it returns before.
fn staging_swept_at(watched: bool, store_root: Option<&std::path::Path>) -> Option<&std::path::Path> {
    store_root.filter(|_| watched)
}

/// The Flight connections' limits from their flags (`server::Limits`), the cap on connections set by
/// [`connection_cap`] once the soft descriptor limit was raised (`raise_open_files`), and the line saying the cap.
fn flight_limits(args: &FlightFlags) -> Result<(Limits, String), String> {
    if !(1..=4095).contains(&args.receive_mib) {
        return Err(format!("--receive-mib {}: give 1 to 4095", args.receive_mib));
    }
    if args.max_connections == Some(0) || args.max_streams_per_connection == 0 {
        return Err("--max-connections and --max-streams-per-connection take 1 or more".into());
    }
    let handshake = flag("--handshake-seconds", args.handshake_seconds)?;
    if handshake.is_zero() {
        return Err("--handshake-seconds 0 would close every connection: give a number of seconds above 0".into());
    }
    let (connections, said) = connection_cap(args.max_connections, raise_open_files());
    Ok((
        Limits {
            connections,
            streams: args.max_streams_per_connection,
            receive_bytes: args.receive_mib * 1024 * 1024,
            handshake,
            ..Limits::default()
        },
        said,
    ))
}

/// Raises this process's soft limit on open descriptors to its hard limit (on macOS at most `OPEN_MAX`, 10,240,
/// above which the call fails), and returns the soft limit then; none where it cannot be read. A soft limit of 256
/// (macOS's usual) let 400 silent connections take every descriptor before Dec 2, 2026.
fn raise_open_files() -> Option<u64> {
    #[cfg(unix)]
    {
        let mut limit = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: `getrlimit` writes the struct given, which lives for the call.
        if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) } != 0 {
            return None;
        }
        const OPEN_MAX: libc::rlim_t = 10_240; // <sys/syslimits.h>
        let wanted = if cfg!(target_os = "macos") {
            limit.rlim_max.min(OPEN_MAX)
        } else {
            limit.rlim_max
        };
        if wanted > limit.rlim_cur {
            let raised = libc::rlimit {
                rlim_cur: wanted,
                rlim_max: limit.rlim_max,
            };
            // SAFETY: `setrlimit` reads the struct given, which lives for the call.
            if unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &raised) } == 0 {
                limit.rlim_cur = wanted;
            }
        }
        #[allow(clippy::useless_conversion)] // `rlim_t` is u64 where this was built, not on every Unix
        Some(u64::try_from(limit.rlim_cur).unwrap_or(u64::MAX))
    }
    #[cfg(not(unix))]
    {
        None
    }
}

/// A flag's value as a duration, named in the error. The parsers above have checked each flag;
/// this also covers what is derived from one (the refresh time, three intervals).
fn flag(name: &str, seconds: f64) -> Result<Duration, String> {
    duration(seconds).map_err(|error| format!("{name}: {error}"))
}

/// The signals that stop the server, asked for when this is made and kept until the server ends.
///
/// Made before the listening line is printed: a script that reads that line may send SIGTERM at
/// once. Before, the signals were asked for only when the serving `select!` was first polled, after
/// the line and after the status writer had started; a SIGTERM in between met the default action
/// and killed the process with nothing written, or was dropped while the handler was being
/// registered and the server went on running.
///
/// With `--exit-with-parent` the parent this process had when the signals were asked for is noted (or, with
/// `--exit-with-parent=PID`, the parent it is to have), and a change (the parent ended and this process was given to
/// another, init or a subreaper) is a stop as well. The parent is read by `getppid` at once and again every 250 ms;
/// no process is looked for by its number, which another process can be given. Without a PID, a parent that ended
/// before this process asked (a few milliseconds after its start) is not seen; with one, it is.
struct StopSignals {
    #[cfg(unix)]
    terminate: tokio::signal::unix::Signal,
    #[cfg(unix)]
    interrupt: tokio::signal::unix::Signal,
    #[cfg(unix)]
    parent: Option<libc::pid_t>,
}

impl StopSignals {
    fn register(exit_with_parent: Option<u32>) -> std::io::Result<Self> {
        #[cfg(unix)]
        {
            use tokio::signal::unix::{signal, SignalKind};
            Ok(Self {
                terminate: signal(SignalKind::terminate())?,
                interrupt: signal(SignalKind::interrupt())?,
                parent: exit_with_parent.map(|given| match libc::pid_t::try_from(given) {
                    Ok(pid) if pid > 0 => pid,
                    // SAFETY: `getppid` takes no argument, cannot fail and touches no memory of this process.
                    _ => unsafe { libc::getppid() },
                }),
            })
        }
        #[cfg(not(unix))]
        {
            let _ = exit_with_parent;
            Ok(Self {})
        }
    }

    /// Whether a SIGTERM or Ctrl-C has come since `register`, without waiting.
    fn came(&mut self) -> bool {
        use futures::FutureExt;
        self.received().now_or_never().is_some()
    }

    /// Returns at the first SIGTERM or Ctrl-C since `register`.
    async fn received(&mut self) {
        #[cfg(unix)]
        tokio::select! {
            _ = self.terminate.recv() => {}
            _ = self.interrupt.recv() => {}
            _ = parent_gone(self.parent) => {}
        }
        #[cfg(not(unix))]
        let _ = tokio::signal::ctrl_c().await;
    }
}

/// Returns once this process's parent is no longer `parent` (`--exit-with-parent`), looked at at once and then every
/// 250 ms; never with no parent to watch. Says so on standard error the first time.
#[cfg(unix)]
async fn parent_gone(parent: Option<libc::pid_t>) {
    let Some(parent) = parent else {
        return std::future::pending().await;
    };
    loop {
        // SAFETY: `getppid` takes no argument, cannot fail and touches no memory of this process.
        if unsafe { libc::getppid() } != parent {
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, std::sync::atomic::Ordering::SeqCst) {
                say_err!("tensorquill-server: the process that started it has ended (--exit-with-parent): stopping");
            }
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
    }
}

/// The store location without anything a URL can carry besides the place (a password, a query).
fn store_name(store: &str) -> String {
    match url::Url::parse(store) {
        Ok(url) if url.scheme().len() > 1 => {
            format!("{}://{}{}", url.scheme(), url.host_str().unwrap_or(""), url.path())
        }
        _ => store.to_string(),
    }
}

async fn run(mut args: Args, listen_given: bool, ingest_flags: Vec<String>) -> Result<(), Error> {
    // --ui turns on the read API at its own port when no address is given (D16, D17), and is --http-listen from here.
    if args.ui && args.http_listen.is_none() {
        args.http_listen = Some(
            http::DEFAULT_ADDRESS
                .parse()
                .map_err(|_| "the read API's default address")?,
        );
    }
    // The stop signals first of all: a SIGTERM at any moment of the start is then an ordinary stop, never the
    // default action (exit 143 to a supervisor). Every step of the start below that writes is followed by a look
    // at them, and a signal seen there ends the start cleanly, with nothing half-written.
    let stop =
        StopSignals::register(args.exit_with_parent).map_err(|error| format!("cannot listen for SIGTERM: {error}"));
    // Held since the first instruction of main (`hold_stop_signals`): let through now that they are the server's.
    hold_stop_signals(false);
    let mut stop = stop?;
    #[cfg(not(unix))]
    if args.exit_with_parent.is_some() {
        return Err("--exit-with-parent watches the parent process on Unix only".into());
    }
    // --records (folder route section 1.3, Q3 a): no Flight listener, and --listen with it refused in 0.1.0.
    if args.records.is_some() && listen_given {
        return Err(
            "--records and --listen together: with --records there is no Flight listener in this version \
                    (a job streaming live and a folder read cannot feed one store); leave out --listen"
                .into(),
        );
    }
    // One port given to both --listen and --http-listen, at one address or with a wildcard address for either, is
    // refused by the flags' names, before the store is looked at (round 12; until then the start retried against its
    // own socket for the whole wait). At one address the second bind can never succeed. With a wildcard it depends
    // on the system, and the start is refused on every system so that which listener answers never does: macOS binds
    // a specific address beside the wildcard on one port and gives that address's connections to the specific
    // listener (sockets with SO_REUSEADDR, as these are: `[::]` or `0.0.0.0` then `127.0.0.1` or `[::1]`, each
    // bound, each connection to the loopback address taken by the second; macOS 27, Nov 29, 2026), so a sender given
    // the loopback address would reach the other listener; Linux was not run. Two different specific addresses on
    // one port (`127.0.0.1` and `[::1]`) are two sockets and are allowed.
    if let (true, None, Some(http)) = (listen_given, &args.records, args.http_listen) {
        let listen = args.listen;
        if http.port() != 0
            && http.port() == listen.port()
            && (http.ip() == listen.ip() || http.ip().is_unspecified() || listen.ip().is_unspecified())
        {
            return Err(format!(
                "--listen {listen} and --http-listen {http} name one port: give each its own (127.0.0.1:0 takes a free one)"
            )
            .into());
        }
    }
    // A viewer is given no flag only an ingest server uses (the coordinator's decision of round 8): refused at start,
    // before any port is bound or any line written on standard output.
    if args.records.is_none() && !listen_given && args.http_listen.is_some() && !ingest_flags.is_empty() {
        return Err(format!(
            "a viewer (--http-listen without --listen or --records) serves reads only, and {} {} for an ingest \
             server: give --listen to ingest",
            ingest_flags.join(", "),
            if ingest_flags.len() == 1 {
                "is a flag"
            } else {
                "are flags"
            }
        )
        .into());
    }
    // The judge's intake (one-engine contract I1): on only with a token in the environment, and then only on an
    // ingest server with --http-listen; refused at start, naming what is missing, before any port is bound. The token
    // is never printed. Until Nov 30, 2026 it needed --no-detect as well, which now changes nothing.
    let judge_token = JudgeToken::from_env(std::env::var_os(judge::TOKEN_ENV))?;
    if judge_token.is_some() {
        if args.records.is_none() && !listen_given && args.http_listen.is_some() {
            return Err(format!(
                "{} is set for a viewer (--http-listen without --listen or --records), which writes nothing: the judge's \
                 intake is an ingest server's; give --listen or --records",
                judge::TOKEN_ENV
            )
            .into());
        }
        if args.http_listen.is_none() {
            return Err(format!(
                "{} is set: the judge's intake needs --http-listen (it is served on the read API's listener)",
                judge::TOKEN_ENV
            )
            .into());
        }
    }
    // The store: given, or the records folder's default store (section 3).
    let (store, chosen, made, records) = match (&args.records, args.store.clone()) {
        (Some(records), None) => {
            let made = default_store(records)?;
            records_inside_store(&made.records, &made.folder)?;
            let location = made.folder.to_string_lossy().into_owned();
            let real = made.records.clone();
            (location, Chosen::Default, Some(made), Some(real))
        }
        (Some(records), Some(store)) => {
            let real = records_real_path(records)?;
            if let Some(root) = catalog::place::local_store_root(&store) {
                store_inside_records(&root, &real)?;
                records_inside_store(&real, &root)?;
            }
            (store, Chosen::Flag, None, Some(real))
        }
        (None, Some(store)) => (store, Chosen::Flag, None, None),
        (None, None) => return Err("--store is required (or --records)".into()),
    };
    // A store path that names a file is refused, naming it, before anything is bound or printed.
    if let Some(root) = catalog::place::local_store_root(&store) {
        if std::fs::metadata(&root).is_ok_and(|found| !found.is_dir()) {
            return Err(format!("--store {}: a file is there, not a folder", root.display()).into());
        }
    }
    // A records folder that cannot be listed is refused now, naming it, rather than after the start lines.
    if let Some(real) = &records {
        std::fs::read_dir(real).map_err(|error| format!("--records {}: cannot be listed: {error}", real.display()))?;
    }
    // Nothing the server writes may be in the folder of records (section 1.1): the store (above), --catalog PATH, and
    // the catalog's default places.
    if let Some(real) = &records {
        match args.catalog.as_deref().map(CatalogSetting::parse) {
            Some(CatalogSetting::Path(path)) => not_inside_records(&path, real, "--catalog")?,
            Some(CatalogSetting::Off) => {}
            Some(CatalogSetting::Default) | None => {
                let folders = catalog::place::Folders::from_env();
                for folder in [folders.state_folder(), folders.tmp_folder()].into_iter().flatten() {
                    not_inside_records(&folder, real, "the catalog's default place")?;
                }
            }
        }
    }
    let token = args.token.filter(|token| !token.is_empty());
    if records.is_none() {
        check_bind(&args.listen, token.as_deref(), args.allow_unauthenticated)?;
    }
    // The read API's address and names are refused before anything is opened (section 2.1, Q26).
    if let Some(address) = &args.http_listen {
        http::check_loopback(address)?;
    }
    let allow_hosts = args
        .allow_host
        .iter()
        .map(|name| http::allow_host_name(name))
        .collect::<Result<Vec<_>, _>>()?;
    let tls = match (&args.tls_cert, &args.tls_key) {
        (Some(certificate), Some(key)) => {
            let tls = Tls {
                certificate_pem: std::fs::read(certificate)
                    .map_err(|error| format!("--tls-cert {}: {error}", certificate.display()))?,
                key_pem: std::fs::read(key).map_err(|error| format!("--tls-key {}: {error}", key.display()))?,
            };
            check_tls(&tls, certificate, key)?;
            Some(tls)
        }
        _ => None,
    };
    let config = IngestConfig {
        quota_bytes: args.quota_mib.checked_mul(1024 * 1024).ok_or_else(|| {
            format!(
                "--quota-mib: {} MiB is more bytes than the server can count",
                args.quota_mib
            )
        })?,
        flush_steps: args.flush_steps,
        flush_interval: flag("--flush-seconds", args.flush_seconds)?,
        silent_floor: flag("--silent-seconds", args.silent_seconds)?,
        silent_factor: args.silent_factor,
        critical: flag("--critical-seconds", args.critical_seconds)?,
        pause_limit: flag("--pause-seconds", args.pause_seconds)?,
        start_limit: flag("--start-seconds", args.start_seconds)?,
        watchdog_interval: watchdog_interval(args.watchdog_seconds)?,
        status_refresh: flag("--watchdog-seconds (three times it)", args.watchdog_seconds * 3.0)?,
        judge_intake: judge_token.is_some(),
        abandon_after: flag("--abandon-hours", args.abandon_hours * 3600.0)?,
        ..IngestConfig::default()
    };
    let options = StoreOptions {
        retry_timeout: flag("--store-retry-seconds", args.store_retry_seconds)?,
        fsync: !args.no_fsync,
    };
    let keepalive = keepalive(args.keepalive_seconds, args.keepalive_timeout_seconds)?;
    let (limits, cap_line) = flight_limits(&FlightFlags {
        max_connections: args.max_connections,
        max_streams_per_connection: args.max_streams_per_connection,
        receive_mib: args.receive_mib,
        handshake_seconds: args.handshake_seconds,
    })?;
    let catalog_config = CatalogConfig {
        setting: args
            .catalog
            .as_deref()
            .map_or(CatalogSetting::Default, CatalogSetting::parse),
        ..CatalogConfig::default()
    };
    // The store's folder on a local store; none for s3:// and gs://. The read API reads a store on local
    // disk in this version (D15: cloud reads through it are 0.2.0's).
    let store_root = catalog::place::local_store_root(&store);
    if args.http_listen.is_some() && store_root.is_none() {
        return Err("--http-listen: the read API reads a store on local disk in this version; s3:// and gs:// stores are read through it from 0.2.0".into());
    }
    // Every refusal that needs no store read comes before the store is opened (a local store's folder is
    // made at its opening) and before its first put (store.json): --catalog PATH under the store root, on
    // a network filesystem, or naming a folder or another program's file. The catalog's own refusal at its
    // start (Catalog::start) is left only for a path that changed between this look and that one.
    Catalog::check_flag(&catalog_config, store_root.as_deref())?;
    let kind = store_kind();
    // A viewer (the owner's decision of Nov 29): --http-listen without --listen and without --records is asked to
    // serve reads only. It binds no Flight port, takes no ingest lock and writes nothing to the store (not even its
    // folder), so an ingest server started beside it, before or after, takes the store at once. Its port in use is the
    // page's one line (D20), at once.
    // A Flight listener beyond loopback with a token and no TLS: said once, never refused.
    if records.is_none() && (listen_given || args.http_listen.is_none()) {
        if let Some(line) = cleartext_token(&args.listen, token.is_some(), tls.is_some()) {
            say_err!("{line}");
        }
    }
    if records.is_none() && !listen_given {
        if let Some(address) = args.http_listen {
            let http_listener = bind_now(address, "--http-listen")?;
            if stop.came() {
                return Ok(());
            }
            return run_read_only(Some(http_listener), allow_hosts, &store, &options, stop, true, args.ui).await;
        }
    }
    // Every other server is asked to ingest: --listen given, --records given, or neither --listen nor --http-listen
    // (the bare server, on the default address). No port of it is ever bound and left unserved (the decisions of round
    // 8). On a store whose lock is free, or with no lock file at all, its ports are bound first, before the store is
    // made, read or locked, so a port in use stops it at once with the page's one line (D20) and nothing made. On a
    // store whose lock another server holds, or may hold (`store_lock::Probe`: a lock file there that the filesystem
    // cannot say of), the ports are only checked by binding and let go at once; the lock is waited for (up to 10 s)
    // with no listener, so a sender meanwhile is refused its connection; and the ports are bound, tried again while the
    // wait's time remains (the old server is closing them), only once the lock is got, or read-only the read API's
    // alone. Only then is a port in use a refusal, which lets the lock go and removes a lock file this start made.
    let flight = records.is_none();
    let mut bound_now = None;
    if !store_lock::probe(&store).contested() {
        let (listener, http_listener) = bind_ports_now(args.listen, flight, args.http_listen).map_err(Bind::line)?;
        if stop.came() {
            return Ok(());
        }
        if let Some(made) = &made {
            make_default_store(made)?;
        }
        let lock = store_lock::take_with(&store, chosen, kind)?;
        if lock.mode != Mode::ReadOnly {
            refused_by_lock(&lock, &store, http_listener.is_some())?;
            bound_now = Some((lock, listener, http_listener));
        }
        // Taken by another server between the look and the take: as below, the listeners let go first.
    } else {
        match bind_ports_now(args.listen, flight, args.http_listen) {
            Ok(_) | Err(Bind::InUse(_)) => {}
            Err(Bind::Other(line)) => return Err(line.into()),
        }
    }
    let (lock, listener, http_listener) = match bound_now {
        Some(bound) => bound,
        None => {
            let until = tokio::time::Instant::now() + store_lock::WAIT_AT_START;
            let lock = tokio::select! {
                lock = store_lock::take_waiting(&store, chosen, until, kind) => lock?,
                _ = stop.received() => return Ok(()),
            };
            refused_by_lock(&lock, &store, args.http_listen.is_some())?;
            let flight = flight && lock.mode != Mode::ReadOnly;
            let bound = tokio::select! {
                bound = bind_ports(args.listen, flight, args.http_listen, until) => bound.map(Some),
                _ = stop.received() => Ok(None),
            };
            match bound {
                Ok(Some((listener, http_listener))) => (lock, listener, http_listener),
                stopped_or_refused => {
                    lock.release();
                    return stopped_or_refused.map(|_| ()).map_err(Into::into);
                }
            }
        }
    };
    let read_only = lock.mode == Mode::ReadOnly;
    if let Some(line) = &lock.line {
        say_err!("{line}");
    }
    if let Some(real) = &records {
        say_err!(
            "tensorquill-server: records {}, store {}",
            real.display(),
            store_name(&store)
        );
    }
    if let (Some(made), false) = (&made, read_only) {
        write_source(made)?;
    }
    if read_only && judge_token.is_some() {
        return Err(format!(
            "{} is set, and another server holds the store {}: the judge's intake needs the ingest role, so this server \
             does not start as a viewer",
            judge::TOKEN_ENV,
            store_name(&store)
        )
        .into());
    }
    if read_only {
        // A read-only server took no Flight listener (`flight` above).
        drop(listener);
        return run_read_only(http_listener, allow_hosts, &store, &options, stop, false, args.ui).await;
    }
    // The lock is held for the server's life wherever it was taken (dropped when `run` returns); it is watched only
    // where it is enforced, on a filesystem read as local.
    let watched = lock.watched;
    // Staging files a write stopped part-way left in the store (a server killed while it wrote): removed by this
    // server, which holds the store's lock on a filesystem read as local, before its first write, and said in one
    // line (from Dec 4, 2026; until then they stayed, unlisted and unread, for good).
    if let Some(root) = staging_swept_at(watched, store_root.as_deref()) {
        let root = root.to_path_buf();
        let swept = tokio::task::spawn_blocking(move || remove_staging(&root))
            .await
            .map_err(|error| format!("the look for staging files failed: {error}"))?;
        if let Some(line) = swept.line() {
            say_err!("{line}");
        }
    }
    // On a filesystem without locks, the lock file is removed when `run` returns (a clean stop or SIGTERM): this server
    // took the ingest role.
    let mut _unlocked_file = lock.unlocked_file;
    if let Some(file) = _unlocked_file.as_mut() {
        file.arm();
    }
    let held_lock = lock.lock.map(Arc::new);
    // The catalog's channel, before the first put: every put of the store offers its event on it
    // (section 1.4).
    let (events, inbox) = catalog::channel(catalog_config.queue);
    let storage = Storage::open(&store, std::env::vars(), &options)?;
    let ingest = Ingest::new(storage.clone().with_events(events), config);
    // Take up the runs the last server left unfinished before any stream is served: a rank
    // that connects first would otherwise be watched from nothing. This is also the first
    // read of the store, so a wrong bucket or bad credentials stop the server here, with the
    // store's own message (which does not hold the credentials), not at the first batch.
    let resumed = ingest
        .restore_watchdog()
        .await
        .map_err(|error| format!("cannot read the store {}: {error}", store_name(&store)))?;
    if resumed > 0 {
        say_err!("tensorquill-server: watching {resumed} unfinished runs from the last server's status");
    }
    // Before the first write: every part, scalars object and ledger entry is created only, so a store that cannot
    // refuse a second create of one name (S3 with conditional puts off, a service that ignores the precondition, a
    // filesystem without hard links) is refused here, with the probe's one sentence and its way out, and not at the
    // first batch of a training job.
    storage
        .probe_create_only()
        .await
        .map_err(|error| format!("the store {} cannot be used: {error}", store_name(&store)))?;
    // The store's ID (L3), read from store.json at the store root or written there now, before any
    // batch: every acknowledgement carries it.
    let store_id = ingest
        .store_id()
        .await
        .map_err(|error| format!("cannot read or write the store ID of {}: {error}", store_name(&store)))?;
    say_err!("tensorquill-server: store ID {store_id}");
    if stop.came() {
        return Ok(());
    }
    // The catalog, named by the store's ID (section 1.2): on, off and said, or --catalog PATH refused,
    // which stops the server.
    let catalog = match Catalog::start(
        &catalog_config,
        inbox,
        storage.clone(),
        &store_id,
        store_root.as_deref(),
    )
    .await?
    {
        CatalogStart::Off { line, .. } => {
            say_err!("{line}");
            None
        }
        CatalogStart::On(catalog) => {
            say_err!("{}", catalog.start_line());
            Some(catalog)
        }
    };
    if stop.came() {
        if let Some(catalog) = catalog {
            catalog.stop().await;
        }
        return Ok(());
    }
    // The folder reader's progress, kept here for the read API to show (`/v1/status`'s `records`, D9).
    let folder_progress = records.as_ref().map(|_| Progress::default());
    // The read API's start lines, after Flight's (section 2.1): its bound address for scripts that ask
    // for port 0, its URL, and the SSH tunnel hint when started over SSH.
    let http_server = match http_listener {
        Some(http_listener) => {
            let bound = http_listener.local_addr()?;
            let config = HttpConfig {
                listen: bound,
                allow_hosts,
                store_retry: options.retry_timeout,
                store_id: Some(store_id.clone()),
                protocol: PROTOCOL,
                ui: args.ui,
                ..HttpConfig::default()
            };
            let index: Arc<dyn Index> = match &catalog {
                Some(catalog) => Arc::new(CatalogIndex::new(catalog.reader())),
                None => Arc::new(NoIndex),
            };
            let (read_store, root) = storage.object_store();
            // The rows each rank's stream holds and has not stored (section 4), from the ingest's counters.
            let held: Arc<dyn tensorquill_server::read::HeldRows> = ingest.clone();
            let mut api = Api::new(config, read_store, root).with_index(index).with_held(held);
            if let Some(progress) = &folder_progress {
                api = api.with_records(progress.clone());
            }
            if let Some(token) = &judge_token {
                api = api.with_judge(ingest.clone(), token.clone());
                say_err!(
                    "tensorquill-server: the judge's intake is on (PUT /v1/judge/...; {} given)",
                    judge::TOKEN_ENV
                );
            }
            let api = Arc::new(api);
            let started = http::start(http_listener, api)?;
            // The start lines once the read API serves, so none is printed by a server that then fails to start:
            // Flight's first (scripts and tests that ask for port 0 read the real address from it), then the read
            // API's (section 2.1).
            if let Some(listener) = &listener {
                say_out(&format!("tensorquill-server listening on {}", listener.local_addr()?));
            }
            for line in http::start_lines(bound, |key| std::env::var(key).ok()) {
                say_out(&line);
            }
            if args.ui {
                say_out(&http::page_line(bound));
            }
            Some(started)
        }
        None => {
            if let Some(listener) = &listener {
                say_out(&format!("tensorquill-server listening on {}", listener.local_addr()?));
            }
            None
        }
    };
    let flusher = ingest.spawn_flusher();
    let watchdog = ingest.spawn_watchdog();
    // The folder reader (folder route sections 1 to 8), through FR-4's entries, its offsets beside the store's
    // parts: folder/<records file name>.json.
    let (folder_stop, mut folder_task) = match &records {
        Some(real) => {
            let (read_store, root) = storage.object_store();
            let (stop_folder, folder_stopped) = tokio::sync::oneshot::channel::<()>();
            let task = tokio::spawn(folder::run(
                FolderConfig::new(real),
                Arc::new(Fr4Sink::new(ingest.clone())),
                Arc::new(OffsetStore::new(read_store, root)),
                folder_progress.clone().unwrap_or_default(),
                async {
                    let _ = folder_stopped.await;
                },
            ));
            (Some(stop_folder), Some(task))
        }
        None => (None, None),
    };
    // Open streams never end on their own, so do not wait for them: on a signal, stop
    // taking batches, let a flush in progress finish, write and judge what is buffered, then
    // write each status to say the server stopped (not a stale verdict), and exit.
    let mut failure: Option<String> = None;
    {
        let serving = async {
            match listener {
                Some(listener) => {
                    say_err!("{cap_line}");
                    let budget = ReceiveBudget::new(&limits);
                    serve_limited(
                        listener,
                        ingest.clone(),
                        token,
                        tls,
                        keepalive,
                        limits,
                        budget,
                        std::future::pending(),
                    )
                    .await
                }
                None => std::future::pending().await,
            }
        };
        let lock_lost = async {
            match &held_lock {
                Some(held) if watched => store_lock::watch(held.clone(), store_lock::WATCH_EVERY).await,
                _ => std::future::pending().await,
            }
        };
        let folder_ended = async {
            match folder_task.as_mut() {
                Some(task) => match task.await {
                    Ok(Ok(_)) => "the folder reader ended".to_string(),
                    Ok(Err(error)) => error,
                    Err(error) => format!("the folder reader failed: {error}"),
                },
                None => std::future::pending().await,
            }
        };
        tokio::select! {
            result = serving => result?,
            _ = stop.received() => {}
            line = lock_lost => {
                // Another server may hold the store now: nothing more is written to it, not even the last parts
                // and statuses. The rows not stored are not acknowledged, so their senders send them again, and a
                // records folder's lines stay in its files for the server that holds the store.
                say_err!("{line}");
                say_err!("tensorquill-server: stopped without a last flush: the rows not stored stay with their senders and in the records' files");
                std::process::exit(1);
            }
            error = folder_ended => {
                failure = Some(error);
                folder_task = None;
            }
        }
    }
    // The read API stops taking connections at once; the reads in progress have their grace beside the
    // ingest's stop, not before it, so the last flush is not delayed by a slow reader (a read writes
    // nothing, so dropping one at its grace loses nothing). Then the folder reader, which returns within
    // its bound whatever is hung, so no batch of it comes after ingest's stop; then ingest with its last
    // flush; then the catalog, after the last put, so its clean stop is not ahead of the store.
    let reads_stopped = http_server.map(|http_server| tokio::spawn(http_server.stop()));
    let mut folder_rows = None;
    if let (Some(stop_folder), Some(task)) = (folder_stop, folder_task) {
        let _ = stop_folder.send(());
        match tokio::time::timeout(Duration::from_secs(10), task).await {
            Ok(Ok(Ok(stopped))) => folder_rows = Some(stopped),
            Ok(Ok(Err(error))) => say_err!("tensorquill-server: --records: {error}"),
            Ok(Err(error)) => say_err!("tensorquill-server: --records: the folder reader failed: {error}"),
            Err(_) => say_err!("tensorquill-server: --records: the folder reader did not stop within 10 s"),
        }
    }
    let stopped = ingest.stop([flusher, watchdog]).await;
    drop(folder_rows);
    if let Some(reads_stopped) = reads_stopped {
        if !reads_stopped.await.unwrap_or(false) {
            say_err!("tensorquill-server: the read API's last reads were dropped at its grace");
        }
    }
    stopped?;
    if let Some(catalog) = catalog {
        catalog.stop().await;
    }
    match failure {
        Some(failure) => Err(failure.into()),
        None => Ok(()),
    }
}

/// A server that found the store's lock held by another (section 4): it serves the read API, when asked for,
/// and takes no stream, no heartbeat and no folder, and writes nothing to the store (not even its store.json);
/// its catalog is off, and reads are answered from the store.
async fn run_read_only(
    http_listener: Option<std::net::TcpListener>,
    allow_hosts: Vec<String>,
    store: &str,
    options: &StoreOptions,
    mut stop: StopSignals,
    viewer: bool,
    ui: bool,
) -> Result<(), Error> {
    let http_server = match http_listener {
        Some(http_listener) => {
            let bound = http_listener.local_addr()?;
            let config = HttpConfig {
                listen: bound,
                allow_hosts,
                store_retry: options.retry_timeout,
                store_id: None,
                protocol: PROTOCOL,
                ui,
                ..HttpConfig::default()
            };
            // A local store folder not made yet is read where it will be, and never made here: a read-only server
            // writes nothing, not even the folder. Until an ingest server makes it, the read API answers its runs as
            // none and /healthz 503 (store_unavailable, "the store's root holds no store.json: it was moved, deleted
            // or wiped"), and says a line on standard error for such a request (the read API's own rule).
            let (read_store, root) = match catalog::place::local_store_root(store) {
                Some(folder) if !folder.exists() => {
                    let absolute = std::path::absolute(&folder)?;
                    let root = object_store::path::Path::from_absolute_path(&absolute)
                        .map_err(|error| format!("bad store path {store}: {error}"))?;
                    let local: Arc<dyn object_store::ObjectStore> =
                        Arc::new(object_store::local::LocalFileSystem::new());
                    (local, root)
                }
                _ => Storage::open(store, std::env::vars(), options)
                    .map_err(|error| format!("cannot open the store {}: {error}", store_name(store)))?
                    .object_store(),
            };
            let api = Arc::new(Api::new(config, read_store, root).with_index(Arc::new(NoIndex)));
            let started = http::start(http_listener, api)?;
            // The start lines once the read API serves, so none is printed by a server that then fails to start.
            for line in http::start_lines(bound, |key| std::env::var(key).ok()) {
                say_out(&line);
            }
            if ui {
                say_out(&http::page_line(bound));
            }
            if viewer {
                say_err!(
                    "tensorquill-server: a viewer of the store {}: --http-listen without --listen or --records serves \
                     reads and takes no ingest role; its catalog is off, reads are answered from the store (give \
                     --listen to ingest)",
                    store_name(store)
                );
            } else {
                say_err!(
                    "tensorquill-server: the catalog is off: this server is read-only; reads are answered from the store"
                );
            }
            Some(started)
        }
        None => None,
    };
    stop.received().await;
    if let Some(http_server) = http_server {
        http_server.stop().await;
    }
    Ok(())
}

/// One line on standard output: an error to the caller (a closed pipe among them), never a panic. `protocol` takes
/// a closed pipe as a quiet exit 0.
fn write_out(line: &str) -> std::io::Result<()> {
    use std::io::Write;
    let mut out = std::io::stdout().lock();
    writeln!(out, "{line}")?;
    out.flush()
}

/// A line of the server's on standard output, where scripts and tests read its addresses (the owner's decision of
/// Nov 29): one that cannot be written there (a closed pipe, `... | head -1`, or any other error of the write) is
/// dropped and the server goes on serving. Said once on standard error, the first time, since the lines after it
/// (the read API's address among them) are then missing from standard output; SIGPIPE stays ignored, as Rust starts a
/// program, so a write into a closed pipe is the error `EPIPE`, never a signal.
fn say_out(line: &str) {
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if let Err(error) = write_out(line) {
        if !SAID.swap(true, std::sync::atomic::Ordering::SeqCst) {
            say_err!(
                "tensorquill-server: standard output cannot be written ({error}); its lines are dropped and the server \
                 goes on"
            );
        }
    }
}

/// The kind of the store's filesystem as the platform reports it; in a debug build, `TENSORQUILL_TEST_STORE_FS_KIND`
/// (`network` or `unknown`) forces it, for the tests of a lock on such a filesystem. A release build reads no
/// variable.
fn store_kind() -> store_lock::KindFn {
    #[cfg(debug_assertions)]
    match std::env::var("TENSORQUILL_TEST_STORE_FS_KIND").as_deref() {
        Ok("network") => return |_| catalog::place::FsKind::Network,
        Ok("unknown") => return |_| catalog::place::FsKind::Unknown,
        _ => {}
    }
    store_lock::platform_kind
}

/// The start stops on what taking the lock gave: no locks where the default store is, or read-only with no read API
/// to serve.
fn refused_by_lock(lock: &store_lock::Start, store: &str, serves_reads: bool) -> Result<(), String> {
    match lock.mode {
        Mode::Stopped => Err(lock.line.clone().unwrap_or_default()),
        Mode::ReadOnly if !serves_reads => Err(store_lock::nothing_to_serve(store)),
        _ => Ok(()),
    }
}

/// The TLS files parsed as Flight's server will take them (`server::serve`'s `tls_config`), before any port is bound,
/// any line written on standard output or anything of the store made: what is wrong names both flags and paths.
fn check_tls(tls: &Tls, certificate: &std::path::Path, key: &std::path::Path) -> Result<(), String> {
    let identity = tonic::transport::Identity::from_pem(&tls.certificate_pem, &tls.key_pem);
    tonic::transport::Server::builder()
        .tls_config(tonic::transport::ServerTlsConfig::new().identity(identity))
        .map(|_| ())
        .map_err(|error| {
            let mut why = error.to_string();
            let mut source = std::error::Error::source(&error);
            while let Some(cause) = source {
                why = format!("{why}: {cause}");
                source = cause.source();
            }
            format!(
                "--tls-cert {} and --tls-key {} are not a PEM certificate chain and its private key that Flight can \
                 serve ({why})",
                certificate.display(),
                key.display()
            )
        })
}

/// The backlog of a listener the server makes itself: the standard library's (`TcpListener::bind` listens with
/// 128), so a listener bound in two steps queues what one bound in one step does.
const BACKLOG: u32 = 128;

/// A port bound and not listening yet (tokio's `TcpSocket`): it holds the port and takes no connection; a port in use
/// is its error, at the bind. SO_REUSEADDR is set where the standard library's bind sets it (not on Windows, where it
/// means another thing), so a port a stopped server's connections still hold in TIME_WAIT is bound as before.
fn bind_quiet(address: SocketAddr, flag: &str) -> Result<tokio::net::TcpSocket, Bind> {
    let failed = |error: std::io::Error| {
        if error.kind() == std::io::ErrorKind::AddrInUse {
            Bind::InUse(format!(
                "{address} is in use; to take a free port, give {flag} 127.0.0.1:0"
            ))
        } else if flag == "--listen" {
            Bind::Other(format!("cannot listen on {address} (--listen): {error}"))
        } else {
            Bind::Other(format!("cannot listen on {address} for the read API: {error}"))
        }
    };
    let socket = if address.is_ipv4() {
        tokio::net::TcpSocket::new_v4()
    } else {
        tokio::net::TcpSocket::new_v6()
    }
    .map_err(failed)?;
    #[cfg(not(windows))]
    socket.set_reuseaddr(true).map_err(failed)?;
    socket.bind(address).map_err(failed)?;
    Ok(socket)
}

/// Why a port could not be bound at once: in use (the page's line, D20), or another error (its own line).
enum Bind {
    InUse(String),
    Other(String),
}

/// A port bound at once, or the line to stop with (D20's for a port in use, with the flag that takes a free port).
fn bind_once(address: SocketAddr, flag: &str) -> Result<std::net::TcpListener, Bind> {
    std::net::TcpListener::bind(address).map_err(|error| {
        if error.kind() == std::io::ErrorKind::AddrInUse {
            Bind::InUse(format!(
                "{address} is in use; to take a free port, give {flag} 127.0.0.1:0"
            ))
        } else if flag == "--listen" {
            Bind::Other(format!("cannot listen on {address} (--listen): {error}"))
        } else {
            Bind::Other(format!("cannot listen on {address} for the read API: {error}"))
        }
    })
}

fn bind_now(address: SocketAddr, flag: &str) -> Result<std::net::TcpListener, String> {
    bind_once(address, flag).map_err(Bind::line)
}

impl Bind {
    fn line(self) -> String {
        match self {
            Bind::InUse(line) | Bind::Other(line) => line,
        }
    }
}

/// Flight's listener when `flight` and the read API's when asked for, bound at once (see `run`).
fn bind_ports_now(
    listen: SocketAddr,
    flight: bool,
    http_listen: Option<SocketAddr>,
) -> Result<(Option<TcpListener>, Option<std::net::TcpListener>), Bind> {
    let listener = if flight {
        let bound = bind_once(listen, "--listen")?;
        let listener = bound
            .set_nonblocking(true)
            .and_then(|()| TcpListener::from_std(bound))
            .map_err(|error| Bind::Other(format!("cannot listen on {listen} (--listen): {error}")))?;
        Some(listener)
    } else {
        None
    };
    let http_listener = match http_listen {
        Some(address) => Some(bind_once(address, "--http-listen")?),
        None => None,
    };
    Ok((listener, http_listener))
}

/// Flight's listener when `flight`, and the read API's when asked for, tried again together while either is in use
/// until `until` (the restart beside the server that is stopping, see `run`): a try binds both or neither, so while
/// either port is still tried again the server holds none (round 10: Flight was accepting senders it would not serve).
/// Then a port in use is the page's line (D20), said after one line that says the ports were tried again.
async fn bind_ports(
    listen: SocketAddr,
    flight: bool,
    http_listen: Option<SocketAddr>,
    until: tokio::time::Instant,
) -> Result<(Option<TcpListener>, Option<std::net::TcpListener>), String> {
    let mut said = false;
    loop {
        // Each port bound without listening first, then both made to listen: no connection is taken on one while the
        // other is in use (a bound socket that does not listen refuses a connection). bind_ports runs in run(), on the
        // runtime that TcpSocket::listen needs.
        let tried = (|| {
            let listener = if flight {
                Some(bind_quiet(listen, "--listen")?)
            } else {
                None
            };
            let http_listener = match http_listen {
                Some(address) => Some(bind_quiet(address, "--http-listen")?),
                None => None,
            };
            let listen_now = |socket: tokio::net::TcpSocket, address: SocketAddr, flag: &str| {
                socket
                    .listen(BACKLOG)
                    .map_err(|error| Bind::Other(format!("cannot listen on {address} ({flag}): {error}")))
            };
            let listener = listener
                .map(|socket| listen_now(socket, listen, "--listen"))
                .transpose()?;
            let http_listener = match (http_listener, http_listen) {
                (Some(socket), Some(address)) => Some(
                    listen_now(socket, address, "--http-listen")?
                        .into_std()
                        .map_err(|error| {
                            Bind::Other(format!("cannot listen on {address} for the read API: {error}"))
                        })?,
                ),
                _ => None,
            };
            Ok::<_, Bind>((listener, http_listener))
        })();
        let busy = match tried {
            Ok(bound) => return Ok(bound),
            Err(Bind::Other(line)) => return Err(line),
            Err(Bind::InUse(line)) => line,
        };
        let now = tokio::time::Instant::now();
        if now >= until {
            return Err(busy);
        }
        if !std::mem::replace(&mut said, true) {
            say_err!(
                "tensorquill-server: {}; tried again until the start's {} s wait is over, {} s more, with no port held \
                 meanwhile (a server that is stopping may still hold it)",
                busy.split(';').next().unwrap_or_default(),
                store_lock::WAIT_AT_START.as_secs(),
                until.duration_since(now).as_secs_f64().ceil() as u64
            );
        }
        tokio::time::sleep(store_lock::WAIT_EVERY).await;
    }
}

/// SIGTERM and SIGINT blocked from the first instruction of `main` until the server's own handlers are registered
/// (`run`), so a signal that comes during the start is held, not taken by the default action, and is then an
/// ordinary stop; every thread the runtime starts has them blocked too, and the main thread takes them once they
/// are let through. A signal that comes before `main` runs at all (the first milliseconds after the process is
/// made) still meets the default action: nothing in the program can be earlier.
#[cfg(unix)]
fn hold_stop_signals(hold: bool) {
    // SAFETY: a signal set made empty and given two signals, then passed to pthread_sigmask for this thread; all
    // values are plain integers and the pointers outlive the calls.
    unsafe {
        let mut set: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut set);
        libc::sigaddset(&mut set, libc::SIGTERM);
        libc::sigaddset(&mut set, libc::SIGINT);
        let how = if hold { libc::SIG_BLOCK } else { libc::SIG_UNBLOCK };
        libc::pthread_sigmask(how, &set, std::ptr::null_mut());
    }
}

#[cfg(not(unix))]
fn hold_stop_signals(_hold: bool) {}

fn main() -> ExitCode {
    hold_stop_signals(true);
    let runtime = match tokio::runtime::Builder::new_multi_thread().enable_all().build() {
        Ok(runtime) => runtime,
        Err(error) => {
            say_err!("tensorquill-server: cannot start the runtime: {error}");
            return ExitCode::FAILURE;
        }
    };
    runtime.block_on(start_main())
}

/// The flags an ingest server reads and a viewer never does (its own are --store, --http-listen, --ui, --allow-host,
/// --store-retry-seconds and --catalog off): Flight's (--tls-cert, --tls-key, --allow-unauthenticated, --token,
/// --keepalive-seconds, --keepalive-timeout-seconds, --max-connections, --max-streams-per-connection, --receive-mib,
/// --handshake-seconds), the
/// ingest's (--quota-mib, --flush-steps, --flush-seconds, --abandon-hours), the watchdog's (--silent-seconds,
/// --silent-factor, --critical-seconds, --pause-seconds, --start-seconds, --watchdog-seconds), --no-fsync (a viewer
/// writes nothing) and --no-detect, which changes nothing since Nov 30, 2026 and is still an ingest server's flag.
/// --listen and --records make a server no viewer at all.
const INGEST_ONLY: [&str; 22] = [
    "tls_cert",
    "tls_key",
    "allow_unauthenticated",
    "token",
    "quota_mib",
    "flush_steps",
    "flush_seconds",
    "abandon_hours",
    "silent_seconds",
    "silent_factor",
    "critical_seconds",
    "pause_seconds",
    "start_seconds",
    "watchdog_seconds",
    "keepalive_seconds",
    "keepalive_timeout_seconds",
    "max_connections",
    "max_streams_per_connection",
    "receive_mib",
    "handshake_seconds",
    "no_fsync",
    "no_detect",
];

async fn start_main() -> ExitCode {
    // --help and --version print here and exit 0, quietly into a closed standard output; any other error of the
    // command line is clap's (exit 2).
    let matches = match Args::command().try_get_matches() {
        Ok(matches) => matches,
        Err(error) => {
            use clap::error::ErrorKind;
            if matches!(error.kind(), ErrorKind::DisplayHelp | ErrorKind::DisplayVersion) {
                let _ = error.print();
                return ExitCode::SUCCESS;
            }
            error.exit()
        }
    };
    let listen_given = matches.value_source("listen") == Some(ValueSource::CommandLine);
    // The flags only an ingest server uses, given on the command line (a viewer refuses them; an environment variable
    // such as TENSORQUILL_TOKEN is not counted).
    let mut ingest_flags: Vec<String> = INGEST_ONLY
        .iter()
        .filter(|id| matches.value_source(id) == Some(ValueSource::CommandLine))
        .map(|id| format!("--{}", id.replace('_', "-")))
        .collect();
    if matches.value_source("catalog") == Some(ValueSource::CommandLine)
        && matches.get_one::<String>("catalog").is_some_and(|value| value != "off")
    {
        ingest_flags.push("--catalog PATH".to_string());
    }
    let mut args = match Args::from_arg_matches(&matches) {
        Ok(args) => args,
        Err(error) => error.exit(),
    };
    if args.command.is_some() {
        hold_stop_signals(false);
    }
    let outcome = match args.command.take() {
        // A closed standard output (`protocol | true`) is a quiet exit 0.
        Some(Command::Protocol) => match write_out(&PROTOCOL.to_string()) {
            Err(error) if error.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
            written => written.map_err(|error| format!("cannot write to standard output: {error}").into()),
        },
        None => run(args, listen_given, ingest_flags).await,
    };
    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            say_err!("tensorquill-server: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_duration_flag_takes_zero_and_refuses_what_is_not_a_duration() {
        assert_eq!(seconds("0"), Ok(0.0));
        assert_eq!(seconds("2.5"), Ok(2.5));
        assert_eq!(hours("0"), Ok(0.0));
        assert_eq!(hours("72"), Ok(72.0));
        for bad in ["NaN", "nan", "inf", "-inf", "-1", "-0.5", "1e20", "ten", ""] {
            assert!(seconds(bad).is_err(), "{bad}");
        }
        for bad in ["NaN", "-1", "1e300", "1e16"] {
            assert!(hours(bad).is_err(), "{bad}");
        }
        // Ten years and no more, for every flag: a longer duration cannot always be added to the clock.
        assert_eq!(seconds("315360000"), Ok(315_360_000.0));
        assert_eq!(hours("87600"), Ok(87_600.0));
        for bad in ["315360000.5", "1e12", "1e19"] {
            assert!(seconds(bad).unwrap_err().contains("at most ten years"), "{bad}");
        }
        assert!(hours("87600.1").is_err());
        // Valid alone, too long once three times it is taken (the status refresh).
        assert_eq!(seconds("2e8"), Ok(2e8));
        assert!(flag("--watchdog-seconds", 2e8 * 3.0)
            .unwrap_err()
            .starts_with("--watchdog-seconds"));
        // Each made every Flight connection panic in hyper (its PING deadline overflowed the clock).
        assert!(keepalive(1e19, 20.0).unwrap_err().starts_with("--keepalive-seconds"));
        assert!(keepalive(30.0, 1e19)
            .unwrap_err()
            .starts_with("--keepalive-timeout-seconds"));
    }

    /// The cap on connections follows the descriptor limit by default (Dec 2, 2026; a fixed 1,024 before, about 512
    /// ranks of the SDK): the limit less 256 kept back, at least 16, at most 8,192 (65,536 until Dec 4, 2026); a
    /// number given, above 8,192 too, is taken down to the limit less what is kept back only. The line says what is
    /// true of each.
    #[test]
    fn the_connection_cap_follows_the_descriptor_limit() {
        let cap = |given, open| connection_cap(given, open).0;
        assert_eq!(cap(None, Some(10_240)), 8_192); // macOS, raised to OPEN_MAX: 9,984 of room, the most by default
        assert_eq!(cap(None, Some(8_448)), 8_192); // the most exactly
        assert_eq!(cap(None, Some(8_447)), 8_191);
        assert_eq!(cap(None, Some(1_048_576)), 8_192); // Linux, raised to a hard limit of 1,048,576
        assert_eq!(cap(None, Some(524_288)), 8_192);
        assert_eq!(cap(None, Some(4_096)), 3_840);
        assert_eq!(cap(None, Some(256)), 16);
        assert_eq!(cap(None, Some(8)), 8);
        assert_eq!(cap(None, None), 1_024);
        assert_eq!(cap(Some(100), Some(4_096)), 100);
        assert_eq!(cap(Some(5_000), Some(4_096)), 3_840);
        assert_eq!(cap(Some(5_000), None), 5_000);
        // A number given above the most by default is taken, up to the limit less what is kept back.
        assert_eq!(cap(Some(9_000), Some(10_240)), 9_000);
        assert_eq!(cap(Some(20_000), Some(10_240)), 9_984);
        assert_eq!(cap(Some(65_536), Some(1_048_576)), 65_536);
        assert_eq!(cap(Some(100_000), None), 100_000);
        let (_, said) = connection_cap(None, Some(256));
        assert!(
            said.contains("at most 16 Flight connections") && said.contains("256 descriptors, 240 of them kept back"),
            "{said}"
        );
        let (_, said) = connection_cap(None, Some(1_048_576));
        assert!(
            said.contains("at most 8192 Flight connections")
                && said.contains("may open 1048576 descriptors")
                && said.contains("up to 1048320")
                && !said.contains("kept back"),
            "{said}"
        );
        let (_, said) = connection_cap(None, Some(10_240));
        assert!(
            said.contains("at most 8192 Flight connections") && said.contains("up to 9984"),
            "{said}"
        );
    }

    /// Staging files are looked for only on a store on local disk whose lock this server holds on a filesystem read as
    /// local: never on an object store (no root), nor where the lock is not watched (no locks, a network filesystem).
    #[test]
    fn staging_files_are_swept_only_under_a_lock_watched_on_local_disk() {
        let root = std::path::Path::new("/store");
        assert_eq!(staging_swept_at(true, Some(root)), Some(root));
        assert_eq!(staging_swept_at(false, Some(root)), None);
        assert_eq!(staging_swept_at(true, None), None);
        assert_eq!(staging_swept_at(false, None), None);
    }

    /// `--watchdog-seconds` is 0 (the file off) or at least 10 ms: a smaller positive value is refused with the flag's
    /// name. Until Dec 3, 2026, 1e-10 was taken as zero and turned the file off with nothing said.
    #[test]
    fn the_watchdog_interval_is_zero_or_at_least_ten_milliseconds() {
        assert_eq!(watchdog_interval(0.0), Ok(Duration::ZERO));
        assert_eq!(watchdog_interval(0.01), Ok(Duration::from_millis(10)));
        assert_eq!(watchdog_interval(0.05), Ok(Duration::from_millis(50)));
        assert_eq!(watchdog_interval(10.0), Ok(Duration::from_secs(10)));
        for tiny in [1e-10, 1e-9, 1e-6, 0.009] {
            let refused = watchdog_interval(tiny).unwrap_err();
            assert!(
                refused.starts_with("--watchdog-seconds: ") && refused.contains("give 0"),
                "{tiny}: {refused}"
            );
            assert!(!refused.contains('\n'), "one line: {refused}");
        }
        assert!(watchdog_interval(-1.0).unwrap_err().starts_with("--watchdog-seconds"));
    }

    #[test]
    fn keepalive_is_off_at_zero_and_needs_a_timeout_otherwise() {
        assert_eq!(keepalive(30.0, 20.0), Ok(Keepalive::default()));
        assert_eq!(keepalive(0.0, 20.0).map(|k| k.interval), Ok(None));
        assert_eq!(keepalive(0.0, 0.0).map(|k| k.interval), Ok(None));
        assert!(keepalive(1.0, 0.0)
            .unwrap_err()
            .starts_with("--keepalive-timeout-seconds 0"));
        assert_eq!(
            keepalive(0.5, 1.5),
            Ok(Keepalive {
                interval: Some(Duration::from_millis(500)),
                timeout: Duration::from_millis(1500)
            })
        );
    }

    #[test]
    fn a_silent_factor_is_zero_or_a_finite_number_above_one() {
        for good in ["0", "-0", "1.0001", "5", "1e300"] {
            assert!(factor(good).is_ok(), "{good}");
        }
        for bad in ["NaN", "inf", "-inf", "1e400", "-1", "-0.5", "0.5", "1", "five", ""] {
            assert!(factor(bad).is_err(), "{bad}");
        }
    }
}
