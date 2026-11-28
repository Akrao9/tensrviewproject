//! Where the catalog's file goes, by the filesystem's type (`WAVE_AN_CONTRACT.md` section 1.2, Q2's
//! answer, D24, Q27's answer, and the owner's additions of Nov 27 to the type list).
//!
//! The rule, in order: `--catalog off` turns it off; `--catalog PATH` names the file, refused under
//! the store root and refused on a network filesystem or one whose type cannot be read; with no flag,
//! the state folder when it is on a local disk, else a per-user folder under the temporary directory
//! when that is on a local disk and can be used, else off, and said. A type that cannot be read counts
//! as a network filesystem (Q27's answer): a SQLite file in WAL mode needs shared memory between its
//! connections, which a network filesystem does not give.
//!
//! The decision itself is [`decide`], a pure function of the folders, the store root and a reading of
//! each folder's type, so the shared case `catalog_place` holds it without a filesystem. The reading
//! is [`filesystem_type`]: `statfs` on the folder or its nearest existing parent, a type number on
//! Linux and a type name on macOS, read through `libc`. Only the macOS arm was compiled and run when
//! this was written (Nov 28, 2026, on an arm64 Mac); the Linux arm was checked against the `libc` 0.2.191
//! source in cargo's registry (`f_type` is `__fsword_t`, an `i64` on x86_64 and aarch64 glibc) and was
//! not compiled. Any other platform reads the type as unknown, which the rule takes as network.

use std::fmt;
use std::path::{Component, Path, PathBuf};

/// What a filesystem's type says about putting a SQLite file on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FsKind {
    /// Not on the list of network and cluster types.
    Local,
    /// On the list ([`NETWORK_MAGICS`], [`NETWORK_NAMES`], [`NETWORK_NAME_PREFIXES`]).
    Network,
    /// The type could not be read. The catalog takes it as [`FsKind::Network`] (Q27's answer).
    Unknown,
}

impl FsKind {
    pub fn as_str(self) -> &'static str {
        match self {
            FsKind::Local => "local",
            FsKind::Network => "network",
            FsKind::Unknown => "unknown",
        }
    }

    /// Whether a SQLite file may go there: only on a type read as local.
    pub fn is_local(self) -> bool {
        self == FsKind::Local
    }
}

/// A filesystem's type as the platform reports it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FsType {
    /// Linux: `statfs`'s `f_type`, the filesystem's magic number (its low 32 bits).
    Magic(u32),
    /// macOS: `statfs`'s `f_fstypename`.
    Name(String),
    /// Not read: the call failed, or the platform has no reading here. Says why.
    Unreadable(String),
}

impl fmt::Display for FsType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FsType::Magic(magic) => match NETWORK_MAGICS.iter().find(|(number, _)| number == magic) {
                Some((_, name)) => write!(f, "{name} (0x{magic:X})"),
                None => write!(f, "0x{magic:X}"),
            },
            FsType::Name(name) => write!(f, "{name}"),
            FsType::Unreadable(why) => write!(f, "unknown ({why})"),
        }
    }
}

/// The Linux network and cluster filesystems, by `f_type`, with the name each is known by: the contract
/// page's eleven and the six the owner added on Nov 27, 2026. Each number was checked on Nov 28, 2026
/// against at least one of three sources. The `libc` crate 0.2.191's constants (cargo's registry copy)
/// hold NFS, SMB, FUSE, AFS, OCFS2, Coda and NCP. The kernel's `include/uapi/linux/magic.h` (master
/// branch) holds those seven and CIFS, SMB2, Ceph, the kernel AFS client's `AFS_FS_MAGIC` and 9P's
/// `V9FS_MAGIC`. GNU coreutils' `src/stat.c` (master branch) holds every number but FUSE's
/// (`0x65735546`, which was not found in what was read there), each marked remote but 9P; Lustre, GPFS,
/// BeeGFS (`fhgfs` there), GFS2 (`gfs/gfs2`) and PanFS are in no kernel header and were read there only.
/// The two web pages were read through a fetch that quoted the lines, not as raw files. 9P stays a
/// network type on purpose (the owner's decision of Nov 27): it is how a container or a virtual machine
/// sees its host's folder, where locks and SQLite's journal are no safer than on NFS. FUSE's one number
/// also covers `sshfs` and bucket mounts.
pub const NETWORK_MAGICS: [(u32, &str); 17] = [
    (0x6969, "nfs"),
    (0x517B, "smb"),
    (0xFF53_4D42, "cifs"),
    (0xFE53_4D42, "smb2"),
    (0x6573_5546, "fuse"),
    (0x0BD0_0BD0, "lustre"),
    (0x4750_4653, "gpfs"),
    (0x1983_0326, "beegfs"),
    (0x00C3_6400, "ceph"),
    (0x5346_414F, "afs"),
    (0x6B41_4653, "kafs"),
    (0x0102_1997, "9p"),
    (0x7461_636F, "ocfs2"),
    (0x7375_7245, "coda"),
    (0x564C, "ncp"),
    (0x0116_1970, "gfs2"),
    (0xAAD7_AAEA, "panfs"),
];

/// The macOS network filesystems, by `f_fstypename`. These names are in no header that was read: `nfs`
/// is among the types `lsvfs` lists on the Mac this was written on, and the others were not mounted
/// there (the contract page, section 1.2).
pub const NETWORK_NAMES: [&str; 4] = ["nfs", "smbfs", "afpfs", "webdav"];

/// The macOS FUSE filesystems, whose type names begin with one of these.
pub const NETWORK_NAME_PREFIXES: [&str; 2] = ["macfuse", "osxfuse"];

/// Local, network or unknown, by the lists above. Any type number or name not on them is local.
pub fn classify(found: &FsType) -> FsKind {
    match found {
        FsType::Magic(magic) if NETWORK_MAGICS.iter().any(|(number, _)| number == magic) => FsKind::Network,
        FsType::Magic(_) => FsKind::Local,
        FsType::Name(name)
            if NETWORK_NAMES.contains(&name.as_str())
                || NETWORK_NAME_PREFIXES.iter().any(|prefix| name.starts_with(prefix)) =>
        {
            FsKind::Network
        }
        FsType::Name(_) => FsKind::Local,
        FsType::Unreadable(_) => FsKind::Unknown,
    }
}

/// The type of the filesystem that holds `path`, read on `path` itself or, before it is made, on its
/// nearest existing parent.
pub fn filesystem_type(path: &Path) -> FsType {
    let mut at = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    loop {
        if at.exists() {
            return statfs_type(&at);
        }
        if !at.pop() {
            return FsType::Unreadable(format!("no part of {} exists", path.display()));
        }
    }
}

/// [`filesystem_type`] with its [`classify`]ing.
pub fn filesystem_kind(path: &Path) -> (FsKind, FsType) {
    let found = filesystem_type(path);
    (classify(&found), found)
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn statfs_type(path: &Path) -> FsType {
    use std::os::unix::ffi::OsStrExt;
    let Ok(name) = std::ffi::CString::new(path.as_os_str().as_bytes()) else {
        return FsType::Unreadable("the path holds a NUL byte".to_string());
    };
    // SAFETY: `statfs` is a plain C struct of integers and byte arrays, for which all zeros is a
    // valid value, and the call writes into it only.
    let mut found: libc::statfs = unsafe { std::mem::zeroed() };
    // SAFETY: `name` is a NUL-terminated string that outlives the call, and `found` is a valid,
    // writable `statfs`.
    if unsafe { libc::statfs(name.as_ptr(), &mut found) } != 0 {
        return FsType::Unreadable(format!("statfs failed: {}", std::io::Error::last_os_error()));
    }
    read_statfs(&found)
}

/// Linux: the magic number. `f_type` is `__fsword_t` (an `i64` on x86_64 and aarch64 glibc, by
/// `libc` 0.2.191); every number on the list fits in 32 bits, and the kernel reports them unsigned, so
/// the low 32 bits are compared.
#[cfg(target_os = "linux")]
fn read_statfs(found: &libc::statfs) -> FsType {
    FsType::Magic(found.f_type as u32)
}

/// macOS: the type name, a NUL-terminated array of 16 `c_char` (`MFSTYPENAMELEN`).
#[cfg(target_os = "macos")]
fn read_statfs(found: &libc::statfs) -> FsType {
    let bytes: Vec<u8> = found
        .f_fstypename
        .iter()
        .take_while(|byte| **byte != 0)
        .map(|byte| *byte as u8)
        .collect();
    FsType::Name(String::from_utf8_lossy(&bytes).into_owned())
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn statfs_type(_path: &Path) -> FsType {
    FsType::Unreadable("this platform's filesystem type is not read".to_string())
}

/// What `--catalog` says.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum CatalogSetting {
    /// No flag: the file goes where [`decide`] puts it.
    #[default]
    Default,
    /// `--catalog off`.
    Off,
    /// `--catalog PATH`.
    Path(PathBuf),
}

impl CatalogSetting {
    /// `--catalog`'s value: `off`, or a path.
    pub fn parse(value: &str) -> Self {
        if value == "off" {
            CatalogSetting::Off
        } else {
            CatalogSetting::Path(PathBuf::from(value))
        }
    }
}

/// The folders the default place is chosen from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Folders {
    /// `$XDG_STATE_HOME`, or `~/.local/state` without it; none when neither can be named (no `HOME`).
    pub state: Option<PathBuf>,
    /// `$TMPDIR`, or `/tmp` without it.
    pub tmp: PathBuf,
    /// The user's number, for the per-user temporary folder; none on a platform without one.
    pub uid: Option<u32>,
}

impl Folders {
    /// The folders as this process's environment names them. A relative `XDG_STATE_HOME` is ignored,
    /// as the XDG base directory specification has it.
    pub fn from_env() -> Self {
        let absolute = |name: &str| {
            std::env::var_os(name)
                .map(PathBuf::from)
                .filter(|path| path.is_absolute())
        };
        let state =
            absolute("XDG_STATE_HOME").or_else(|| absolute("HOME").map(|home| home.join(".local").join("state")));
        let tmp = absolute("TMPDIR").unwrap_or_else(|| PathBuf::from("/tmp"));
        Self {
            state,
            tmp,
            uid: current_uid(),
        }
    }

    /// `<state>/tensorquill`.
    pub fn state_folder(&self) -> Option<PathBuf> {
        self.state.as_ref().map(|state| state.join("tensorquill"))
    }

    /// `<tmp>/tensorquill-<uid>`.
    pub fn tmp_folder(&self) -> Option<PathBuf> {
        self.uid.map(|uid| self.tmp.join(format!("tensorquill-{uid}")))
    }
}

#[cfg(unix)]
fn current_uid() -> Option<u32> {
    // SAFETY: `getuid` takes nothing, cannot fail and touches no memory of ours.
    Some(unsafe { libc::getuid() })
}

#[cfg(not(unix))]
fn current_uid() -> Option<u32> {
    None
}

/// `catalog-<store_id>-v<schema>.sqlite3`: the store's ID and the schema number are in the name, so a
/// server pointed at two stores keeps two files, a store made again gets a new one, and two binaries
/// of different schemas never rebuild each other's file.
pub fn file_name(store_id: &str, schema: u32) -> String {
    format!("catalog-{store_id}-v{schema}.sqlite3")
}

/// Where the default file came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaceFrom {
    /// `--catalog PATH`.
    Flag,
    /// The state folder.
    State,
    /// The per-user temporary folder.
    Temporary,
}

/// Why the catalog is off. Each is said in one line at start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OffReason {
    /// `--catalog off`.
    FlagOff,
    /// Neither the state folder nor the temporary folder is on a local disk and usable.
    NoLocalFolder,
    /// Another server holds the lock beside the file (section 1.7, Q29's answer).
    Locked,
    /// The file could not be opened, made or set up this time (the line says why); it is left as it is.
    Unusable,
    /// The default place holds something that is not a catalog of ours; it is left as it is.
    NotOurs,
}

impl OffReason {
    pub fn as_str(self) -> &'static str {
        match self {
            OffReason::FlagOff => "flag_off",
            OffReason::NoLocalFolder => "no_local_folder",
            OffReason::Locked => "locked",
            OffReason::Unusable => "unusable",
            OffReason::NotOurs => "not_ours",
        }
    }
}

/// Why `--catalog PATH` is refused at start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    UnderStoreRoot,
    NetworkFilesystem,
}

impl Refusal {
    pub fn as_str(self) -> &'static str {
        match self {
            Refusal::UnderStoreRoot => "under_store_root",
            Refusal::NetworkFilesystem => "network_filesystem",
        }
    }
}

/// What [`decide`] gives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Place {
    /// The catalog's file.
    File { path: PathBuf, from: PlaceFrom },
    /// No catalog; `line` is what the server says at start.
    Off { reason: OffReason, line: String },
    /// `--catalog PATH` refused; `line` names the path and why, and the server does not start.
    Refused { why: Refusal, line: String },
}

/// Section 1.2's rule. `kind_of` reads a folder's (or a file's folder's) type; `tmp_usable` says
/// whether the per-user temporary folder can be used (made with mode 0700 if missing, a folder and not
/// a link, owned by the user, no access for others), giving why not. `store_root` is the store's own
/// folder on a local store, none for a cloud store. Paths are compared by their components, as given:
/// the caller resolves links first ([`real_path`]).
///
/// A default place under the store root is passed over as unusable, as the flag's is refused (D24:
/// never in the store); the page states the refusal for the flag only.
pub fn decide(
    setting: &CatalogSetting,
    store_id: &str,
    schema: u32,
    folders: &Folders,
    store_root: Option<&Path>,
    kind_of: &mut dyn FnMut(&Path) -> (FsKind, String),
    tmp_usable: &mut dyn FnMut(&Path) -> Result<(), String>,
) -> Place {
    let under_root = |path: &Path| store_root.is_some_and(|root| path.starts_with(root));
    match setting {
        CatalogSetting::Off => {
            return Place::Off {
                reason: OffReason::FlagOff,
                line: "tensorquill-server: the catalog is off (--catalog off); reads are answered from the store"
                    .to_string(),
            }
        }
        CatalogSetting::Path(path) => {
            if under_root(path) {
                return Place::Refused {
                    why: Refusal::UnderStoreRoot,
                    line: format!(
                        "--catalog {}: the file is under the store root {}, and the catalog is never kept in the store; name a file on this machine's own disk, or --catalog off",
                        path.display(),
                        store_root.map(Path::display).expect("under a root")
                    ),
                };
            }
            let folder = path.parent().unwrap_or(Path::new("/"));
            let (kind, found) = kind_of(folder);
            if !kind.is_local() {
                return Place::Refused {
                    why: Refusal::NetworkFilesystem,
                    line: format!(
                        "--catalog {}: its folder is on a filesystem of type {found} ({}), and the catalog's SQLite file needs a local disk; name a file on this machine's own disk, or --catalog off",
                        path.display(),
                        if kind == FsKind::Unknown { "its type cannot be read, which counts as a network filesystem" } else { "a network filesystem" }
                    ),
                };
            }
            return Place::File {
                path: path.clone(),
                from: PlaceFrom::Flag,
            };
        }
        CatalogSetting::Default => {}
    }
    let name = file_name(store_id, schema);
    let state_said = match folders.state_folder() {
        Some(folder) if under_root(&folder) => format!("the state folder {} is under the store root", folder.display()),
        Some(folder) => {
            let (kind, found) = kind_of(&folder);
            if kind.is_local() {
                return Place::File {
                    path: folder.join(&name),
                    from: PlaceFrom::State,
                };
            }
            format!(
                "the state folder {} is on a filesystem of type {found} ({})",
                folder.display(),
                kind.as_str()
            )
        }
        None => "no state folder can be named (neither XDG_STATE_HOME nor HOME is set)".to_string(),
    };
    let tmp_said = match folders.tmp_folder() {
        Some(folder) if under_root(&folder) => {
            format!("the temporary folder {} is under the store root", folder.display())
        }
        Some(folder) => {
            let (kind, found) = kind_of(&folder);
            if !kind.is_local() {
                format!(
                    "the temporary folder {} is on a filesystem of type {found} ({})",
                    folder.display(),
                    kind.as_str()
                )
            } else {
                match tmp_usable(&folder) {
                    Ok(()) => {
                        return Place::File {
                            path: folder.join(&name),
                            from: PlaceFrom::Temporary,
                        }
                    }
                    Err(why) => format!("the temporary folder {} cannot be used: {why}", folder.display()),
                }
            }
        }
        None => "this platform has no per-user temporary folder".to_string(),
    };
    Place::Off {
        reason: OffReason::NoLocalFolder,
        line: format!(
            "tensorquill-server: the catalog is off: {state_said}, and {tmp_said}; reads are answered from the store (--catalog PATH names a file on a local disk)"
        ),
    }
}

/// `path` with every link in its existing part resolved, and the rest kept as written, so that a store
/// root and a catalog path are compared as the filesystem sees them. `.` and `..` are taken out by their
/// text first, as a shell does (a `..` after a link goes back over the link's name, not its target's).
pub fn real_path(path: &Path) -> PathBuf {
    let absolute = lexical(&std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf()));
    let mut existing = absolute.clone();
    let mut rest: Vec<std::ffi::OsString> = Vec::new();
    loop {
        if let Ok(real) = existing.canonicalize() {
            let mut out = real;
            for part in rest.iter().rev() {
                out.push(part);
            }
            return out;
        }
        match existing.file_name() {
            Some(name) => rest.push(name.to_os_string()),
            None => return lexical(&absolute),
        }
        if !existing.pop() {
            return lexical(&absolute);
        }
    }
}

/// `.` and `..` taken out by their text.
fn lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// The per-user temporary folder made if it is missing (mode 0700), and checked: a folder and not a
/// link, owned by the user, with no access for the group or others. Says why not when it cannot be used.
#[cfg(unix)]
pub fn prepare_tmp_folder(folder: &Path, uid: u32) -> Result<(), String> {
    use std::os::unix::fs::{DirBuilderExt, MetadataExt};
    match std::fs::DirBuilder::new().mode(0o700).create(folder) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(error) => return Err(format!("cannot make it: {error}")),
    }
    let meta = std::fs::symlink_metadata(folder).map_err(|error| format!("cannot read it: {error}"))?;
    if meta.file_type().is_symlink() {
        return Err("it is a link".to_string());
    }
    if !meta.is_dir() {
        return Err("it is not a folder".to_string());
    }
    if meta.uid() != uid {
        return Err(format!("it is owned by user {}, not {uid}", meta.uid()));
    }
    if meta.mode() & 0o077 != 0 {
        return Err(format!("others have access to it (mode {:o})", meta.mode() & 0o777));
    }
    Ok(())
}

#[cfg(not(unix))]
pub fn prepare_tmp_folder(_folder: &Path, _uid: u32) -> Result<(), String> {
    Err("this platform has no per-user temporary folder".to_string())
}

/// The local folder a `--store` value names, as `Storage::open` reads it (a path, or a `file://` URL);
/// none for a cloud store. For the check that the catalog is never under the store root.
pub fn local_store_root(location: &str) -> Option<PathBuf> {
    match url::Url::parse(location) {
        Ok(url) if url.scheme() == "file" => url.to_file_path().ok().map(|path| real_path(&path)),
        Ok(url) if url.scheme().len() > 1 => None,
        _ => Some(real_path(Path::new(location))),
    }
}

/// The place as this process finds it: [`resolve_with`] over [`Folders::from_env`].
pub fn resolve(setting: &CatalogSetting, store_id: &str, schema: u32, store_root: Option<&Path>) -> Place {
    resolve_with(setting, store_id, schema, Folders::from_env(), store_root)
}

/// [`decide`] over `folders`, [`filesystem_kind`] and [`prepare_tmp_folder`], with every path compared
/// resolved ([`real_path`]): the flag's path, the state and temporary folders, and the store root, so
/// that on macOS `/tmp/tensorquill-<uid>` is seen under a store at `/tmp`, which resolves to
/// `/private/tmp`.
pub fn resolve_with(
    setting: &CatalogSetting,
    store_id: &str,
    schema: u32,
    folders: Folders,
    store_root: Option<&Path>,
) -> Place {
    let folders = Folders {
        state: folders.state.as_deref().map(real_path),
        tmp: real_path(&folders.tmp),
        uid: folders.uid,
    };
    let setting = match setting {
        CatalogSetting::Path(path) => CatalogSetting::Path(real_path(path)),
        other => other.clone(),
    };
    let root = store_root.map(real_path);
    let uid = folders.uid;
    decide(
        &setting,
        store_id,
        schema,
        &folders,
        root.as_deref(),
        &mut |path| {
            let (kind, found) = filesystem_kind(path);
            (kind, found.to_string())
        },
        &mut |folder| match uid {
            Some(uid) => prepare_tmp_folder(folder, uid),
            None => Err("this platform has no per-user temporary folder".to_string()),
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every entry of the type list, held by number and name, and a few local types beside them.
    #[test]
    fn every_type_on_the_list_is_network_and_others_are_local() {
        let linux = [
            (0x6969, "nfs"),
            (0x517B, "smb"),
            (0xFF53_4D42, "cifs"),
            (0xFE53_4D42, "smb2"),
            (0x6573_5546, "fuse"),
            (0x0BD0_0BD0, "lustre"),
            (0x4750_4653, "gpfs"),
            (0x1983_0326, "beegfs"),
            (0x00C3_6400, "ceph"),
            (0x5346_414F, "afs"),
            (0x6B41_4653, "kafs"),
            (0x0102_1997, "9p"),
            (0x7461_636F, "ocfs2"),
            (0x7375_7245, "coda"),
            (0x564C, "ncp"),
            (0x0116_1970, "gfs2"),
            (0xAAD7_AAEA, "panfs"),
        ];
        assert_eq!(
            NETWORK_MAGICS, linux,
            "the list is the page's 11 and the owner's 6 of Nov 27, in that order"
        );
        for (magic, _) in linux {
            assert_eq!(classify(&FsType::Magic(magic)), FsKind::Network, "0x{magic:X}");
        }
        // ext4, xfs, btrfs, tmpfs, overlayfs, zfs: local.
        for magic in [0xEF53, 0x5846_5342, 0x9123_683E, 0x0102_1994, 0x794C_7630, 0x2FC1_2FC1] {
            assert_eq!(classify(&FsType::Magic(magic)), FsKind::Local, "0x{magic:X}");
        }
        for name in [
            "nfs",
            "smbfs",
            "afpfs",
            "webdav",
            "macfuse",
            "macfuse.sshfs",
            "osxfuse",
            "osxfusefs",
        ] {
            assert_eq!(classify(&FsType::Name(name.to_string())), FsKind::Network, "{name}");
        }
        for name in ["apfs", "hfs", "msdos", "exfat", "devfs", "nfsx", "fuse"] {
            assert_eq!(classify(&FsType::Name(name.to_string())), FsKind::Local, "{name}");
        }
        assert_eq!(classify(&FsType::Unreadable("no".to_string())), FsKind::Unknown);
        assert!(!FsKind::Unknown.is_local() && !FsKind::Network.is_local() && FsKind::Local.is_local());
    }

    #[test]
    fn a_type_is_named_with_its_number() {
        assert_eq!(FsType::Magic(0x6969).to_string(), "nfs (0x6969)");
        assert_eq!(FsType::Magic(0xEF53).to_string(), "0xEF53");
        assert_eq!(FsType::Name("apfs".to_string()).to_string(), "apfs");
    }

    /// The folder this test runs in is on this machine's own disk, and a path not made yet is read
    /// from its nearest existing parent. On the Mac this was written on (Nov 28, 2026) the type read
    /// is `apfs`.
    #[test]
    fn a_local_folder_reads_local_and_a_missing_one_its_parent() {
        let dir = tempfile::tempdir().unwrap();
        let (kind, found) = filesystem_kind(dir.path());
        if cfg!(any(target_os = "linux", target_os = "macos")) {
            assert_eq!(kind, FsKind::Local, "{found}");
        } else {
            assert_eq!(kind, FsKind::Unknown, "{found}");
        }
        assert_eq!(filesystem_type(&dir.path().join("a/b/c")), filesystem_type(dir.path()));
    }

    #[cfg(unix)]
    #[test]
    fn the_temporary_folder_is_made_private_and_refused_when_others_can_reach_it() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let uid = current_uid().unwrap();
        let folder = dir.path().join("tensorquill-x");
        prepare_tmp_folder(&folder, uid).unwrap();
        let mode = std::fs::metadata(&folder).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o700);
        std::fs::set_permissions(&folder, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(prepare_tmp_folder(&folder, uid)
            .unwrap_err()
            .contains("others have access"));
        assert!(prepare_tmp_folder(&folder, uid + 1)
            .unwrap_err()
            .contains("owned by user"));
        let link = dir.path().join("tensorquill-link");
        std::os::unix::fs::symlink(&folder, &link).unwrap();
        assert!(prepare_tmp_folder(&link, uid).unwrap_err().contains("link"));
    }

    #[test]
    fn the_store_root_is_read_from_a_path_or_a_file_url_and_none_for_a_cloud_store() {
        let dir = tempfile::tempdir().unwrap();
        let real = dir.path().canonicalize().unwrap();
        assert_eq!(local_store_root(dir.path().to_str().unwrap()), Some(real.clone()));
        let url = url::Url::from_directory_path(dir.path()).unwrap();
        assert_eq!(local_store_root(url.as_str()), Some(real.clone()));
        assert_eq!(local_store_root("s3://bucket/prefix"), None);
        assert_eq!(local_store_root("gs://bucket"), None);
        assert_eq!(
            real_path(&dir.path().join("x/../y/z.sqlite3")),
            real.join("y/z.sqlite3")
        );
    }

    /// The shared case `catalog_place`: section 1.2's rule, row by row, with each folder's type as the
    /// row gives it.
    #[test]
    fn catalog_place() {
        use serde_json::{json, Value};
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../sdk/tests/fixtures/wave_an/cases.json");
        let document: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let case = document["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| case["name"] == "catalog_place")
            .unwrap()
            .clone();
        let given = &case["input"];
        let text = |value: &Value| value.as_str().unwrap().to_string();
        let folders = Folders {
            state: Some(PathBuf::from(text(&given["state"]))),
            tmp: PathBuf::from(text(&given["tmp"])),
            uid: Some(given["uid"].as_u64().unwrap() as u32),
        };
        let root = PathBuf::from(text(&given["store_root"]));
        let kind = |word: &Value| match word.as_str().unwrap() {
            "local" => FsKind::Local,
            "network" => FsKind::Network,
            "unknown" => FsKind::Unknown,
            other => panic!("no kind {other}"),
        };
        let rows = given["rows"].as_array().unwrap();
        let expect = case["expect"].as_array().unwrap();
        assert_eq!(rows.len(), expect.len());
        for (row, expect) in rows.iter().zip(expect) {
            let setting = match row["flag"].as_str() {
                None => CatalogSetting::Default,
                Some(flag) => CatalogSetting::parse(flag),
            };
            let flag_folder = row["flag"]
                .as_str()
                .and_then(|flag| Path::new(flag).parent().map(Path::to_path_buf));
            let mut kind_of = |path: &Path| {
                let found = if Some(path) == flag_folder.as_deref() {
                    kind(&row["flag_fs"])
                } else if path.starts_with(folders.state.as_ref().unwrap()) {
                    kind(&row["state_fs"])
                } else if path.starts_with(&folders.tmp) {
                    kind(&row["tmp_fs"])
                } else {
                    panic!("no type for {}", path.display())
                };
                (found, found.as_str().to_string())
            };
            let usable = row["tmp_usable"].as_bool().unwrap_or(true);
            let mut tmp_usable = |_: &Path| if usable { Ok(()) } else { Err("not usable".to_string()) };
            let place = decide(
                &setting,
                &text(&given["store_id"]),
                given["schema"].as_u64().unwrap() as u32,
                &folders,
                Some(&root),
                &mut kind_of,
                &mut tmp_usable,
            );
            let got = match &place {
                Place::File { path, .. } => json!({"catalog": path.to_str().unwrap()}),
                Place::Off { reason, .. } => json!({"catalog": null, "said": reason.as_str()}),
                Place::Refused { why, .. } => json!({"refused": why.as_str()}),
            };
            assert_eq!(&got, expect, "{row}: {place:?}");
        }
    }

    /// The folders are resolved as the store root is: a state folder and a temporary folder reached
    /// through a link to the store's own folder are under the store root, and passed over.
    #[cfg(unix)]
    #[test]
    fn the_default_folders_are_resolved_before_they_are_held_to_the_store_root() {
        let dir = tempfile::tempdir().unwrap();
        let store = dir.path().join("store");
        std::fs::create_dir_all(&store).unwrap();
        let link = dir.path().join("link");
        std::os::unix::fs::symlink(&store, &link).unwrap();
        let folders = Folders {
            state: Some(link.join("state")),
            tmp: link.clone(),
            uid: current_uid(),
        };
        let place = resolve_with(&CatalogSetting::Default, "s", 1, folders.clone(), Some(&store));
        assert!(
            matches!(&place, Place::Off { reason: OffReason::NoLocalFolder, line } if line.contains("under the store root")),
            "{place:?}"
        );
        let elsewhere = dir.path().join("elsewhere");
        let place = resolve_with(&CatalogSetting::Default, "s", 1, folders, Some(&elsewhere));
        assert!(
            matches!(
                &place,
                Place::File {
                    from: PlaceFrom::State,
                    ..
                }
            ),
            "{place:?}"
        );
    }

    #[test]
    fn the_flag_is_off_or_a_path() {
        assert_eq!(CatalogSetting::parse("off"), CatalogSetting::Off);
        assert_eq!(
            CatalogSetting::parse("/a/b"),
            CatalogSetting::Path(PathBuf::from("/a/b"))
        );
        assert_eq!(CatalogSetting::default(), CatalogSetting::Default);
    }
}
