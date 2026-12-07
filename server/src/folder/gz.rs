//! The gzip form of a records file (lane GZ, the owner's decision of Nov 28, 2026): `<run_id>.rank<N>.jsonl.gz`,
//! gzip members joined end to end, one for each batch the SDK's writer flushes, each holding the same JSON lines as
//! the plain form. Read here member by member with the one reading rule the SDK reads by (`sink.read_members`),
//! held to the same cases (`sdk/tests/fixtures/gz_members/cases.json`), a header's CRC-16 included (since Dec 6, 2026):
//!
//! - A member starts at the file's start or where the one before it ended, and is complete when its deflate data
//!   ends where its header's `TQ` length says (the SDK's members carry one: an extra field, RFC 1952 section
//!   2.3.1.1, of 4 bytes, the member's whole length) or, for a member with none (a `gzip` tool's), where the
//!   deflate data ends; and its trailer's CRC-32 and length match the text (and its header's CRC-16, when it has
//!   one). A text longer than
//!   [`MEMBER_MOST_BYTES`] (256 MiB, the converter's largest batch) is not complete, and no more than that is
//!   ever held. A complete member whose text does not end in a newline is read with one added.
//! - A member that is not complete is cut when a complete member with the SDK's header starts after it: the bytes
//!   up to that member stand as one line that is not JSON ([`CUT_LINE`]), which the converter skips and counts as
//!   it does a line torn by a killed process (`lines_skipped`).
//! - A member that is not complete with no complete member after it is no new line yet: the offset waits at its
//!   start, as at a last line with no newline.
//!
//! So the follower's offset counts the file's own (compressed) bytes and is always a member's start; the
//! identity at the offset (`offset::Fingerprint`) is taken over those bytes as for a plain file.
//!
//! The deflate data is inflated by `flate2`'s raw `Decompress` (its default `miniz_oxide` backend), and the
//! header and trailer are read here: `flate2`'s `MultiGzDecoder` reads joined members as one stream and gives no
//! member's end, which the offset needs, and its `GzDecoder` gives no `TQ` field or bound of its own.

use std::io::{Read, Seek, SeekFrom};

use flate2::{Crc, Decompress, FlushDecompress, Status};

/// The gzip form's suffix (`sink.GZIP_SUFFIX`).
pub const GZIP_SUFFIX: &str = ".jsonl.gz";
/// The most text one member may hold (`sink.MEMBER_MOST_BYTES`).
pub const MEMBER_MOST_BYTES: usize = 256 << 20;
/// What stands for a cut member among the lines (`sink.CUT_LINE`).
pub const CUT_LINE: &[u8] = b"tensorquill: a gzip member cut short (a killed write) was passed over here\n";
const TQ_MAGIC: [u8; 4] = [0x1f, 0x8b, 0x08, 0x04];
const TQ_EXTRA: [u8; 6] = [0x08, 0x00, b'T', b'Q', 0x04, 0x00];
const TQ_HEADER: usize = 20;
const HEADER_MOST: u64 = 128 * 1024;
const READ_BLOCK: u64 = 1 << 20;

/// What [`read_members`] read (`sink.MembersRead`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MembersRead {
    /// The text of the complete members, a [`CUT_LINE`] in place of each run of cut ones.
    pub data: Vec<u8>,
    /// The offset after the last member read or passed over: a member's start.
    pub end: u64,
    /// Cut members passed over.
    pub cut: u64,
    /// Complete members read.
    pub members: u64,
    /// The read stopped at a member that is not complete and may still be.
    pub waiting: bool,
    /// The units of `data`, in order (lane S2, the record proof): each complete member's range in the file's bytes
    /// with its count of lines, and each run of cut members passed over as one unit of one line (its [`CUT_LINE`]).
    pub units: Vec<MemberUnit>,
}

/// One unit of the members read: `[start, end)` of the file's bytes and the lines of its text in `data`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemberUnit {
    pub start: u64,
    pub end: u64,
    pub lines: usize,
}

enum Header {
    Ok(u64, Option<u32>),
    Short,
    Bad,
}

enum Member {
    Done(Vec<u8>, u64),
    Short,
    Bad,
}

fn read_at<R: Read + Seek>(file: &mut R, at: u64, len: u64) -> std::io::Result<Vec<u8>> {
    file.seek(SeekFrom::Start(at))?;
    let mut buffer = vec![0u8; len as usize];
    let mut got = 0;
    while got < buffer.len() {
        match file.read(&mut buffer[got..]) {
            Ok(0) => break,
            Ok(n) => got += n,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    buffer.truncate(got);
    Ok(buffer)
}

fn header_at<R: Read + Seek>(file: &mut R, at: u64, size: u64) -> std::io::Result<Header> {
    let head = read_at(file, at, (size - at).min(HEADER_MOST))?;
    let whole = at + head.len() as u64 >= size;
    let short_or_bad = if whole { Header::Short } else { Header::Bad };
    if head.len() < 10 {
        let magic = [0x1f, 0x8b, 0x08];
        let n = head.len().min(3);
        return Ok(if head[..n] == magic[..n] {
            Header::Short
        } else {
            Header::Bad
        });
    }
    if head[..3] != [0x1f, 0x8b, 0x08] || head[3] & 0xE0 != 0 {
        return Ok(Header::Bad);
    }
    let (flags, mut pos, mut declared) = (head[3], 10usize, None);
    if flags & 0x04 != 0 {
        if head.len() < pos + 2 {
            return Ok(short_or_bad);
        }
        let xlen = u16::from_le_bytes([head[pos], head[pos + 1]]) as usize;
        pos += 2;
        if head.len() < pos + xlen {
            return Ok(short_or_bad);
        }
        let extra = &head[pos..pos + xlen];
        let mut i = 0;
        while i + 4 <= xlen {
            let length = u16::from_le_bytes([extra[i + 2], extra[i + 3]]) as usize;
            if i + 4 + length > xlen {
                return Ok(Header::Bad);
            }
            if &extra[i..i + 2] == b"TQ" && length == 4 {
                declared = Some(u32::from_le_bytes([
                    extra[i + 4],
                    extra[i + 5],
                    extra[i + 6],
                    extra[i + 7],
                ]));
            }
            i += 4 + length;
        }
        pos += xlen;
    }
    for flag in [0x08u8, 0x10] {
        if flags & flag != 0 {
            match head[pos.min(head.len())..].iter().position(|byte| *byte == 0) {
                Some(nul) => pos += nul + 1,
                None => return Ok(short_or_bad),
            }
        }
    }
    if flags & 0x02 != 0 {
        // The header's CRC-16 (FHCRC, RFC 1952 section 2.3.1): the low 16 bits of the CRC-32 of the header before it,
        // checked as zlib checks it (the SDK's reader) and as flate2's own header parser does (`gz/mod.rs`, 1.1.11): one
        // that does not match is not a member.
        if head.len() < pos + 2 {
            return Ok(short_or_bad);
        }
        let mut check = Crc::new();
        check.update(&head[..pos]);
        if u16::from_le_bytes([head[pos], head[pos + 1]]) != check.sum() as u16 {
            return Ok(Header::Bad);
        }
        pos += 2;
    }
    if declared.is_some_and(|length| (length as usize) < pos + 10) {
        return Ok(Header::Bad);
    }
    Ok(Header::Ok(pos as u64, declared))
}

/// Raw deflate data from `at`, read no further than `stop`: its text and the offset after it, or none.
fn inflate<R: Read + Seek>(file: &mut R, at: u64, stop: u64, most: usize) -> std::io::Result<Member> {
    let mut inflater = Decompress::new(false);
    let mut text = Vec::new();
    let mut out = vec![0u8; 64 * 1024];
    let mut pos = at;
    while pos < stop {
        let chunk = read_at(file, pos, (stop - pos).min(READ_BLOCK))?;
        if chunk.is_empty() {
            break;
        }
        let mut used = 0usize;
        loop {
            let (before_in, before_out) = (inflater.total_in(), inflater.total_out());
            let Ok(status) = inflater.decompress(&chunk[used..], &mut out, FlushDecompress::None) else {
                return Ok(Member::Bad);
            };
            let consumed = (inflater.total_in() - before_in) as usize;
            let produced = (inflater.total_out() - before_out) as usize;
            used += consumed;
            if text.len() + produced > most {
                return Ok(Member::Bad);
            }
            text.extend_from_slice(&out[..produced]);
            if status == Status::StreamEnd {
                return Ok(Member::Done(text, pos + used as u64));
            }
            if (used == chunk.len() && produced < out.len()) || (consumed == 0 && produced == 0) {
                break;
            }
        }
        pos += chunk.len() as u64;
    }
    Ok(Member::Short)
}

fn member_at<R: Read + Seek>(file: &mut R, at: u64, size: u64, most: usize) -> std::io::Result<Member> {
    let (length, declared) = match header_at(file, at, size)? {
        Header::Ok(length, declared) => (length, declared),
        Header::Short => return Ok(Member::Short),
        Header::Bad => return Ok(Member::Bad),
    };
    let (text, stop) = match declared {
        Some(declared) => {
            let declared = u64::from(declared);
            if at + declared > size {
                return Ok(Member::Short);
            }
            let stop = at + declared - 8;
            match inflate(file, at + length, stop, most)? {
                Member::Done(text, ended) if ended == stop => (text, stop),
                _ => return Ok(Member::Bad),
            }
        }
        None => match inflate(file, at + length, size, most)? {
            Member::Done(text, stop) if stop + 8 > size => {
                drop(text);
                return Ok(Member::Short);
            }
            Member::Done(text, stop) => (text, stop),
            other => return Ok(other),
        },
    };
    let trailer = read_at(file, stop, 8)?;
    if trailer.len() != 8 {
        return Ok(Member::Short);
    }
    let crc = u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
    let length = u32::from_le_bytes([trailer[4], trailer[5], trailer[6], trailer[7]]);
    let mut check = Crc::new();
    check.update(&text);
    if check.sum() != crc || length != text.len() as u32 {
        return Ok(Member::Bad);
    }
    Ok(Member::Done(text, stop + 8))
}

/// The first complete member with the SDK's fixed header that starts at or after `after`: its text, start and end.
fn next_member<R: Read + Seek>(
    file: &mut R,
    after: u64,
    size: u64,
    most: usize,
) -> std::io::Result<Option<(Vec<u8>, u64, u64)>> {
    let mut pos = after;
    while pos < size {
        let window = read_at(file, pos, (size - pos).min(READ_BLOCK))?;
        if window.len() < TQ_MAGIC.len() {
            return Ok(None);
        }
        for found in 0..=window.len() - TQ_MAGIC.len() {
            if window[found..found + TQ_MAGIC.len()] != TQ_MAGIC {
                continue;
            }
            let start = pos + found as u64;
            let header = read_at(file, start, TQ_HEADER as u64)?;
            if header.len() == TQ_HEADER && header[10..16] == TQ_EXTRA {
                if let Member::Done(text, end) = member_at(file, start, size, most)? {
                    return Ok(Some((text, start, end)));
                }
            }
        }
        if pos + window.len() as u64 >= size {
            return Ok(None);
        }
        pos += (window.len() - (TQ_MAGIC.len() - 1)) as u64;
    }
    Ok(None)
}

/// The members of a gzip records file from `offset` (a member's start) to `size`, by the reading rule of the
/// module (`sink.read_members`): complete members until their text reaches `most_bytes` or `most_lines` lines (at
/// least one member is read), a [`CUT_LINE`] for each run of cut members passed over. With `whole`, a member that
/// is not complete at the end is one cut line and the end is `size`; without it the read stops there, waiting.
pub fn read_members<R: Read + Seek>(
    file: &mut R,
    offset: u64,
    size: u64,
    most_bytes: Option<usize>,
    most_lines: Option<usize>,
    whole: bool,
    most: usize,
) -> std::io::Result<MembersRead> {
    let mut read = MembersRead {
        data: Vec::new(),
        end: offset,
        cut: 0,
        members: 0,
        waiting: false,
        units: Vec::new(),
    };
    let mut lines = 0usize;
    while read.end < size {
        if read.members > 0
            && (most_bytes.is_some_and(|most| read.data.len() >= most) || most_lines.is_some_and(|most| lines >= most))
        {
            break;
        }
        let (mut text, start, end) = match member_at(file, read.end, size, most)? {
            Member::Done(text, end) => (text, read.end, end),
            Member::Short | Member::Bad => match next_member(file, read.end + 1, size, most)? {
                Some((text, start, end)) => {
                    read.data.extend_from_slice(CUT_LINE);
                    read.cut += 1;
                    lines += 1;
                    read.units.push(MemberUnit {
                        start: read.end,
                        end: start,
                        lines: 1,
                    });
                    (text, start, end)
                }
                None => {
                    if whole {
                        read.data.extend_from_slice(CUT_LINE);
                        read.cut += 1;
                        read.units.push(MemberUnit {
                            start: read.end,
                            end: size,
                            lines: 1,
                        });
                        read.end = size;
                    } else {
                        read.waiting = true;
                    }
                    break;
                }
            },
        };
        if text.last().is_some_and(|byte| *byte != b'\n') {
            text.push(b'\n');
        }
        let count = text.iter().filter(|byte| **byte == b'\n').count();
        lines += count;
        read.units.push(MemberUnit {
            start,
            end,
            lines: count,
        });
        read.data.extend_from_slice(&text);
        read.members += 1;
        read.end = end;
    }
    Ok(read)
}

/// Whether a records file's name is of the gzip form.
pub fn is_gzip(file: &str) -> bool {
    file.ends_with(GZIP_SUFFIX)
}

/// `data` (whole lines) without the lines longer than `max_line` bytes, their newline counted, and how many were
/// left out: the plain form's bound on a line (`ReadConfig::max_line_bytes`), applied to a member's text.
pub fn without_long_lines(data: Vec<u8>, max_line: u64) -> (Vec<u8>, u64) {
    if !data
        .split_inclusive(|byte| *byte == b'\n')
        .any(|line| line.len() as u64 > max_line)
    {
        return (data, 0);
    }
    let mut kept = Vec::with_capacity(data.len());
    let mut left_out = 0;
    for line in data.split_inclusive(|byte| *byte == b'\n') {
        if line.len() as u64 > max_line {
            left_out += 1;
        } else {
            kept.extend_from_slice(line);
        }
    }
    (kept, left_out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_file_reads_nothing_and_two_bytes_of_a_header_wait_or_are_one_cut_line() {
        // The shared cases (sdk/tests/fixtures/gz_members/cases.json) are read in server/tests/lane_gz_members_test.rs;
        // here the two smallest files: no byte, and the first two bytes of a header.
        let mut file = std::io::Cursor::new(Vec::<u8>::new());
        let read = read_members(&mut file, 0, 0, None, None, false, MEMBER_MOST_BYTES).unwrap();
        assert_eq!((read.end, read.cut, read.members, read.waiting), (0, 0, 0, false));
        let mut file = std::io::Cursor::new(b"\x1f\x8b".to_vec());
        let read = read_members(&mut file, 0, 2, None, None, false, MEMBER_MOST_BYTES).unwrap();
        assert!(read.waiting);
        let read = read_members(&mut file, 0, 2, None, None, true, MEMBER_MOST_BYTES).unwrap();
        assert_eq!((read.end, read.cut, read.data.as_slice()), (2, 1, CUT_LINE));
    }

    #[test]
    fn long_lines_are_left_out_and_counted() {
        let (kept, left_out) = without_long_lines(b"ab\nabcdef\nc\n".to_vec(), 4);
        assert_eq!((kept.as_slice(), left_out), (b"ab\nc\n".as_slice(), 1));
    }
}
