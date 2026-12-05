//! The start-up probe of a store's create-only writes (lane S1, Dec 4, 2026): one probe object created twice under
//! one fresh name at the store's root, which passes only if the second create is refused. A store that cannot
//! create conditionally, one whose second create succeeds, and a local filesystem where the hard link fails are each
//! refused with one sentence that says why and the way out. exFAT cannot be tried here: its failure is played by a
//! double that fails as `LocalFileSystem` failed on an exFAT volume on Dec 4, 2026.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use object_store::local::LocalFileSystem;
use object_store::ObjectStore;

use crate::support::{names_under, storage, Double};

fn one_sentence(said: &str) {
    assert!(!said.contains('\n'), "{said}");
    assert!(
        !said.trim_end_matches('.').contains(". "),
        "more than one sentence: {said}"
    );
}

#[tokio::test]
async fn a_store_in_memory_passes_and_keeps_no_probe() {
    let double = Double::memory();
    storage(double.clone()).probe_create_only().await.unwrap();
    assert!(names_under(double.inner.as_ref(), "").await.is_empty());
    assert_eq!(double.knobs.puts.load(Ordering::SeqCst), 2, "one probe, created twice");
}

#[tokio::test]
async fn a_local_folder_passes_and_keeps_no_probe_or_staging_file() {
    let folder = tempfile::tempdir().unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(folder.path()).unwrap());
    storage(store).probe_create_only().await.unwrap();
    let mut left: Vec<_> = walk(folder.path());
    left.retain(|path| path.is_file());
    assert!(left.is_empty(), "{left:?}");
}

fn walk(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let path = entry.path();
        if path.is_dir() {
            found.extend(walk(&path));
        }
        found.push(path);
    }
    found
}

#[tokio::test]
async fn a_store_without_a_conditional_create_is_refused_with_the_way_out() {
    let double = Double::memory();
    double.knobs.no_create.store(true, Ordering::SeqCst);
    let said = storage(double.clone())
        .probe_create_only()
        .await
        .unwrap_err()
        .to_string();
    one_sentence(&said);
    for needed in ["conditional create", "AWS_CONDITIONAL_PUT=etag", "hard links"] {
        assert!(said.contains(needed), "{needed:?} not in {said}");
    }
    assert!(names_under(double.inner.as_ref(), "").await.is_empty());
}

#[tokio::test]
async fn a_store_whose_second_create_succeeds_is_refused_with_the_way_out() {
    let double = Double::memory();
    double.knobs.create_overwrites.store(true, Ordering::SeqCst);
    let said = storage(double.clone())
        .probe_create_only()
        .await
        .unwrap_err()
        .to_string();
    one_sentence(&said);
    for needed in ["second create", "AWS_CONDITIONAL_PUT=etag", "hard links"] {
        assert!(said.contains(needed), "{needed:?} not in {said}");
    }
    assert!(
        names_under(double.inner.as_ref(), "").await.is_empty(),
        "the probe is removed"
    );
}

#[tokio::test]
async fn a_local_filesystem_without_hard_links_is_refused_with_the_way_out() {
    let double = Double::memory();
    double.knobs.link_fails.store(true, Ordering::SeqCst);
    let said = storage(double.clone())
        .probe_create_only()
        .await
        .unwrap_err()
        .to_string();
    one_sentence(&said);
    for needed in ["hard link", "Unable to rename file: Operation not supported", "exFAT"] {
        assert!(said.contains(needed), "{needed:?} not in {said}");
    }
    assert!(!said.contains("AWS_CONDITIONAL_PUT"), "a local disk is not S3: {said}");
}
