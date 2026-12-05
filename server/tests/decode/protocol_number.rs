//! `tensorquill-server protocol`: the one number the Python SDK checks before it runs the binary.

use std::process::Command;

#[test]
fn protocol_prints_one_whole_number_and_needs_no_store() {
    let output = Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
        .arg("protocol")
        .output()
        .expect("the binary runs");
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    assert!(output.stderr.is_empty(), "{}", String::from_utf8_lossy(&output.stderr));
    let printed = String::from_utf8(output.stdout).expect("text");
    // One line, digits only: the SDK reads it with `int()` and refuses anything else.
    assert!(
        printed.ends_with('\n') && printed.trim_end().chars().all(|c| c.is_ascii_digit()),
        "{printed:?}"
    );
    assert!(printed.trim_end().parse::<u32>().expect("a whole number") >= 1);
}

/// Since protocol 6 (Nov 30, 2026) the binary has no detectors, so `detect` is not a subcommand and `--thresholds` not
/// a flag; it printed 7 from when the class table grew to 35 kinds the same day, and prints 8 since the upload
/// proof (Dec 5, 2026). Both are clap's usage error (exit 2, naming what it does not know) before anything is started; an SDK built
/// for protocol 5 checks the number first (`protocol`, above) and so never gets this far.
#[test]
fn since_protocol_6_there_is_no_detect_subcommand_and_no_thresholds_flag() {
    let output = Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
        .arg("protocol")
        .output()
        .expect("the binary runs");
    assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "8");
    for (args, named) in [
        (vec!["detect"], "'detect'"),
        (vec!["detect", "--run"], "'detect'"),
        (vec!["--store", "unused", "--thresholds", "{}"], "'--thresholds'"),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
            .args(&args)
            .output()
            .expect("the binary runs");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(2), "{args:?}: {stderr}");
        assert!(stderr.contains(named), "{args:?}: {stderr}");
        assert!(output.stdout.is_empty(), "{args:?}");
    }
}
