//! The catalog's filesystem type list against the shared case `catalog_type_list`
//! (`sdk/tests/fixtures/wave_an/cases.json`, the read API contract's section 1.2): every Linux type
//! number and macOS type name on the list is a network type, one local type a platform is local, and
//! a type that cannot be read is unknown. The case also holds every entry of the lists in
//! `catalog::place`, so a type added to one side and not the other fails here.

use std::path::Path;

use serde_json::Value;
use tensorquill_server::catalog::place::{classify, FsType, NETWORK_MAGICS, NETWORK_NAMES, NETWORK_NAME_PREFIXES};

fn case() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../sdk/tests/fixtures/wave_an/cases.json");
    let document: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    document["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "catalog_type_list")
        .expect("the case catalog_type_list")
        .clone()
}

fn magic(row: &Value) -> Option<u32> {
    let text = row["linux_magic"].as_str()?;
    Some(u32::from_str_radix(text.trim_start_matches("0x"), 16).unwrap())
}

#[test]
fn every_type_of_the_case_is_classified_as_it_expects() {
    let case = case();
    let rows = case["input"].as_array().unwrap();
    let expect = case["expect"].as_array().unwrap();
    assert_eq!(rows.len(), expect.len());
    for (row, expect) in rows.iter().zip(expect) {
        let found = if let Some(number) = magic(row) {
            FsType::Magic(number)
        } else if let Some(name) = row["macos_name"].as_str() {
            FsType::Name(name.to_string())
        } else {
            FsType::Unreadable(row["unreadable"].as_str().unwrap().to_string())
        };
        assert_eq!(classify(&found).as_str(), expect.as_str().unwrap(), "{row}");
    }
}

#[test]
fn the_case_holds_every_type_on_the_lists() {
    let case = case();
    let rows = case["input"].as_array().unwrap();
    let numbers: Vec<u32> = rows.iter().filter_map(magic).collect();
    for (number, name) in NETWORK_MAGICS {
        assert!(numbers.contains(&number), "{name} (0x{number:X}) is not in the case");
    }
    let names: Vec<&str> = rows.iter().filter_map(|row| row["macos_name"].as_str()).collect();
    for name in NETWORK_NAMES.iter().chain(NETWORK_NAME_PREFIXES.iter()) {
        assert!(names.contains(name), "{name} is not in the case");
    }
    let network = case["expect"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|kind| *kind == "network")
        .count();
    // No type is in the case as a network type that the lists do not hold (macfuse_ntfs stands for the prefixes).
    assert_eq!(
        network,
        NETWORK_MAGICS.len() + NETWORK_NAMES.len() + NETWORK_NAME_PREFIXES.len() + 1
    );
}
