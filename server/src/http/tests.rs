use super::*;

#[test]
fn what_a_series_holds_to_sort_is_in_the_overdraft_lane_while_held_and_given_back_once() {
    let budget = Arc::new(Budget::new(100));
    let charge = SortCharge::new(&budget);
    let hold = charge.hold(100);
    (hold.charge)(30);
    assert_eq!(budget.lock().over, 30);
    (hold.charge)(10);
    assert_eq!(budget.lock().over, 30, "a smaller most charges nothing more");
    (hold.charge)(60);
    assert_eq!(budget.lock().over, 60);
    drop(charge);
    assert_eq!(budget.lock().over, 0);
    (hold.charge)(80);
    assert_eq!(
        budget.lock().over,
        0,
        "a charge after the request is dropped is not taken"
    );
}

/// The address `--http-listen` binds is a host the read API answers: 127.0.0.2 is taken by `check_loopback`, and
/// until Dec 6, 2026 every request to the URL printed for it but `/healthz` was `403 host_not_allowed` (AUDIT.md
/// B-5).
#[test]
fn the_address_listened_on_is_an_allowed_host() {
    for (listen, host) in [("127.0.0.2:50052", "127.0.0.2:50052"), ("127.0.0.9:1", "127.0.0.9")] {
        let config = HttpConfig {
            listen: listen.parse().unwrap(),
            ..HttpConfig::default()
        };
        let api = Api::new(config, Arc::new(object_store::memory::InMemory::new()), Path::from(""));
        let (parts, ()) = axum::http::Request::builder()
            .uri("/v1/runs")
            .header("host", host)
            .body(())
            .unwrap()
            .into_parts();
        assert!(check_host(&parts, &api.names).is_ok(), "{listen}");
        let (other, ()) = axum::http::Request::builder()
            .uri("/v1/runs")
            .header("host", "127.0.0.3")
            .body(())
            .unwrap()
            .into_parts();
        assert!(check_host(&other, &api.names).is_err(), "{listen}");
    }
}

#[test]
fn only_a_loopback_address_is_taken() {
    for good in ["127.0.0.1:0", "127.0.0.2:50052", "[::1]:50052"] {
        assert!(check_loopback(&good.parse().unwrap()).is_ok(), "{good}");
    }
    for bad in [
        "0.0.0.0:50052",
        "192.168.1.5:50052",
        "[::]:50052",
        "[::ffff:127.0.0.1]:50052",
    ] {
        let refused = check_loopback(&bad.parse().unwrap()).unwrap_err();
        assert!(refused.contains("loopback") && refused.contains(bad), "{refused}");
    }
}

#[test]
fn the_start_lines_name_the_address_the_url_and_under_ssh_the_tunnel() {
    let none = |_: &str| None;
    assert_eq!(
        start_lines("127.0.0.1:50052".parse().unwrap(), none),
        ["tensorquill-server http on 127.0.0.1:50052", "http://127.0.0.1:50052"]
    );
    let tty = |key: &str| (key == "SSH_TTY").then(|| "/dev/pts/3".to_string());
    assert_eq!(
        start_lines("[::1]:50052".parse().unwrap(), tty)[2],
        "on your own machine: ssh -N -L 50052:[::1]:50052 <user>@<server>"
    );
    let empty = |key: &str| (key == "SSH_CONNECTION").then(String::new);
    assert_eq!(start_lines("127.0.0.1:1".parse().unwrap(), empty).len(), 2);
}

#[test]
fn a_host_parses_with_a_numeric_port_or_none() {
    assert_eq!(host_name("LocalHost:8080").as_deref(), Some("localhost"));
    assert_eq!(host_name("[::1]:50052").as_deref(), Some("[::1]"));
    assert_eq!(host_name("localhost.:1").as_deref(), Some("localhost."));
    for bad in [
        "localhost:http",
        "localhost:",
        "",
        ":80",
        "[::1",
        "a:b:c",
        "user@localhost",
    ] {
        assert_eq!(host_name(bad), None, "{bad}");
    }
    assert_eq!(allow_host_name("Box.Lan").as_deref(), Ok("box.lan"));
    assert!(allow_host_name("box.lan:8080").is_err());
    assert!(allow_host_name("").is_err());
}

#[test]
fn an_origin_is_judged_by_the_host_rule_with_no_normal_form() {
    assert_eq!(origin_name("http://localhost:3000").as_deref(), Some("localhost"));
    assert_eq!(origin_name("HTTP://LOCALHOST").as_deref(), Some("localhost"));
    assert_eq!(origin_name("http://[::1]:50052").as_deref(), Some("[::1]"));
    assert_eq!(origin_name("https://box.lan").as_deref(), Some("box.lan"));
    assert_eq!(origin_name("http://127.1").as_deref(), Some("127.1"));
    for bad in [
        "null",
        "file://",
        "ws://localhost",
        "not a url",
        "http://localhost/x",
        "http://",
        "http://localhost:x",
    ] {
        assert_eq!(origin_name(bad), None, "{bad}");
    }
}

#[test]
fn a_segment_is_percent_decoded() {
    assert_eq!(decode_segment("a%20b").as_deref(), Some("a b"));
    assert_eq!(decode_segment("100%").as_deref(), Some("100%"));
    assert_eq!(decode_segment("%zz").as_deref(), Some("%zz"));
    assert_eq!(decode_segment("%ff"), None);
    // A sign is not a hex digit: "%+f" is three characters, not the byte 0x0F (u8::from_str_radix took the sign).
    assert_eq!(decode_segment("%+f").as_deref(), Some("%+f"));
    assert_eq!(decode_segment("%-0").as_deref(), Some("%-0"));
}
