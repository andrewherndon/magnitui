//! Reading TensorBoard event files.
//!
//! An event file is a TFRecord stream of serialized protobuf `Event` messages.
//! Each record is framed as:
//!
//! ```text
//! u64 length (LE) | u32 masked-CRC32C(length) | length payload bytes | u32 masked-CRC32C(payload)
//! ```
//!
//! We skip both CRCs. This is a read-only viewer; a corrupt record costs us one
//! bad point on screen, and verifying every checksum on every poll is real work
//! for no benefit.

use anyhow::{Result, anyhow, bail};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;

/// One scalar observation from one run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point {
    pub step: i64,
    pub wall_time: f64,
    pub value: f32,
}

/// Sanity bound on a record length. Anything larger means we've lost framing
/// (or are reading a file that isn't a TFRecord stream at all).
const MAX_RECORD: u64 = 512 * 1024 * 1024;

// TensorProto DataType values we can pull a scalar out of.
const DT_FLOAT: u64 = 1;
const DT_DOUBLE: u64 = 2;
const DT_INT32: u64 = 3;
const DT_INT64: u64 = 9;

// ---------------------------------------------------------------------------
// protobuf wire format
// ---------------------------------------------------------------------------
// We need six fields out of the Event / Summary / TensorProto schema. Vendoring
// the .proto files and taking a build-time dependency on protoc costs far more
// than decoding those fields by hand.

struct Decoder<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Decoder<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn at_end(&self) -> bool {
        self.pos >= self.buf.len()
    }

    /// Returns `(field_number, wire_type)`.
    fn key(&mut self) -> Result<(u32, u8)> {
        let k = self.varint()?;
        Ok(((k >> 3) as u32, (k & 7) as u8))
    }

    fn varint(&mut self) -> Result<u64> {
        let mut out = 0u64;
        let mut shift = 0;
        loop {
            let b = *self
                .buf
                .get(self.pos)
                .ok_or_else(|| anyhow!("truncated varint"))?;
            self.pos += 1;
            out |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return Ok(out);
            }
            shift += 7;
            if shift >= 64 {
                bail!("varint longer than 64 bits");
            }
        }
    }

    fn fixed32(&mut self) -> Result<u32> {
        let end = self.pos + 4;
        let s = self
            .buf
            .get(self.pos..end)
            .ok_or_else(|| anyhow!("truncated fixed32"))?;
        self.pos = end;
        Ok(u32::from_le_bytes(s.try_into().unwrap()))
    }

    fn fixed64(&mut self) -> Result<u64> {
        let end = self.pos + 8;
        let s = self
            .buf
            .get(self.pos..end)
            .ok_or_else(|| anyhow!("truncated fixed64"))?;
        self.pos = end;
        Ok(u64::from_le_bytes(s.try_into().unwrap()))
    }

    fn len_delim(&mut self) -> Result<&'a [u8]> {
        let n = self.varint()? as usize;
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| anyhow!("length overflow"))?;
        let s = self
            .buf
            .get(self.pos..end)
            .ok_or_else(|| anyhow!("truncated length-delimited field"))?;
        self.pos = end;
        Ok(s)
    }

    fn skip(&mut self, wire: u8) -> Result<()> {
        match wire {
            0 => {
                self.varint()?;
            }
            1 => {
                self.fixed64()?;
            }
            2 => {
                self.len_delim()?;
            }
            5 => {
                self.fixed32()?;
            }
            _ => bail!("unsupported wire type {wire}"),
        }
        Ok(())
    }
}

/// Pull a scalar out of a serialized `TensorProto`.
///
/// Modern TensorBoard writes scalars here rather than in `simple_value`. The
/// value lands in either `tensor_content` (raw little-endian bytes) or one of
/// the typed `*_val` repeated fields, depending on the writer.
fn tensor_scalar(buf: &[u8]) -> Option<f32> {
    let mut d = Decoder::new(buf);
    let mut dtype = 0u64;
    let mut content: Option<&[u8]> = None;
    let mut float_val: Option<f32> = None;
    let mut double_val: Option<f64> = None;

    while !d.at_end() {
        let (field, wire) = d.key().ok()?;
        match (field, wire) {
            (1, 0) => dtype = d.varint().ok()?,
            (4, 2) => content = Some(d.len_delim().ok()?),
            // float_val, unpacked
            (5, 5) => {
                let v = f32::from_bits(d.fixed32().ok()?);
                float_val.get_or_insert(v);
            }
            // float_val, packed
            (5, 2) => {
                let b = d.len_delim().ok()?;
                if b.len() >= 4 {
                    float_val.get_or_insert(f32::from_le_bytes(b[..4].try_into().ok()?));
                }
            }
            // double_val, unpacked
            (6, 1) => {
                let v = f64::from_bits(d.fixed64().ok()?);
                double_val.get_or_insert(v);
            }
            // double_val, packed
            (6, 2) => {
                let b = d.len_delim().ok()?;
                if b.len() >= 8 {
                    double_val.get_or_insert(f64::from_le_bytes(b[..8].try_into().ok()?));
                }
            }
            _ => d.skip(wire).ok()?,
        }
    }

    if let Some(c) = content {
        let v = match dtype {
            DT_FLOAT if c.len() >= 4 => f32::from_le_bytes(c[..4].try_into().ok()?),
            DT_DOUBLE if c.len() >= 8 => f64::from_le_bytes(c[..8].try_into().ok()?) as f32,
            DT_INT64 if c.len() >= 8 => i64::from_le_bytes(c[..8].try_into().ok()?) as f32,
            DT_INT32 if c.len() >= 4 => i32::from_le_bytes(c[..4].try_into().ok()?) as f32,
            _ => return float_val.or(double_val.map(|v| v as f32)),
        };
        return Some(v);
    }
    float_val.or(double_val.map(|v| v as f32))
}

/// Decode one `Summary.Value`, appending it to `out` if it carries a scalar.
fn decode_summary_value(buf: &[u8], step: i64, wall_time: f64, out: &mut Vec<(String, Point)>) {
    let mut d = Decoder::new(buf);
    let mut tag: Option<String> = None;
    let mut value: Option<f32> = None;

    while !d.at_end() {
        let Ok((field, wire)) = d.key() else { return };
        match (field, wire) {
            (1, 2) => {
                let Ok(b) = d.len_delim() else { return };
                tag = Some(String::from_utf8_lossy(b).into_owned());
            }
            // simple_value — the legacy path, still what torch's SummaryWriter
            // (and therefore SB3) emits by default.
            (2, 5) => {
                let Ok(bits) = d.fixed32() else { return };
                value = Some(f32::from_bits(bits));
            }
            // tensor — what current TensorBoard writes.
            (8, 2) => {
                let Ok(b) = d.len_delim() else { return };
                if let Some(v) = tensor_scalar(b) {
                    value = Some(v);
                }
            }
            _ => {
                if d.skip(wire).is_err() {
                    return;
                }
            }
        }
    }

    if let (Some(tag), Some(value)) = (tag, value)
        && value.is_finite()
    {
        out.push((
            tag,
            Point {
                step,
                wall_time,
                value,
            },
        ));
    }
}

/// Decode one `Event` message, appending any scalars it carries to `out`.
fn decode_event(buf: &[u8], out: &mut Vec<(String, Point)>) -> Result<()> {
    let mut d = Decoder::new(buf);
    let mut wall_time = 0f64;
    let mut step = 0i64;
    let mut summary: Option<&[u8]> = None;

    while !d.at_end() {
        let (field, wire) = d.key()?;
        match (field, wire) {
            (1, 1) => wall_time = f64::from_bits(d.fixed64()?),
            (2, 0) => step = d.varint()? as i64,
            (5, 2) => summary = Some(d.len_delim()?),
            _ => d.skip(wire)?,
        }
    }

    // A Summary holds `repeated Value value = 1`.
    if let Some(summary) = summary {
        let mut s = Decoder::new(summary);
        while !s.at_end() {
            let (field, wire) = s.key()?;
            if (field, wire) == (1, 2) {
                decode_summary_value(s.len_delim()?, step, wall_time, out);
            } else {
                s.skip(wire)?;
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// TFRecord framing
// ---------------------------------------------------------------------------

/// A single event file, tracking how far into it we've already read so repeated
/// polls only parse newly-appended bytes.
#[derive(Debug)]
pub struct EventFile {
    pub path: PathBuf,
    offset: u64,
    /// Set once framing is lost. A truncated tail is normal and handled by
    /// waiting, but a bad length prefix never repairs itself — without this the
    /// same error would be raised on every poll, forever.
    failed: bool,
}

impl EventFile {
    pub fn new(path: PathBuf) -> Self {
        Self {
            path,
            offset: 0,
            failed: false,
        }
    }

    pub fn is_failed(&self) -> bool {
        self.failed
    }

    /// Parse records appended since the last call, pushing scalars into `out`.
    ///
    /// A trailing partial record (the writer is mid-flush) is left alone and
    /// picked up on a later poll.
    pub fn read_new(&mut self, out: &mut Vec<(String, Point)>) -> Result<()> {
        if self.failed {
            return Ok(());
        }
        let mut f = File::open(&self.path)?;
        let len = f.metadata()?.len();

        // Shrunk means the file was replaced or truncated — start over, and give
        // a previously-broken file another chance since it's clearly new bytes.
        if len < self.offset {
            self.offset = 0;
        }
        if len == self.offset {
            return Ok(());
        }

        f.seek(SeekFrom::Start(self.offset))?;
        let mut buf = Vec::with_capacity((len - self.offset) as usize);
        f.read_to_end(&mut buf)?;

        let mut pos = 0usize;
        while pos + 12 <= buf.len() {
            let n = u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap());
            if n > MAX_RECORD {
                self.failed = true;
                self.offset += pos as u64;
                bail!(
                    "record length {n} at byte {} is implausible — lost framing, giving up on this file",
                    self.offset
                );
            }
            let start = pos + 12;
            let Some(end) = start.checked_add(n as usize) else {
                self.failed = true;
                bail!("record length overflow");
            };
            // Payload plus its trailing CRC must both be present.
            if end + 4 > buf.len() {
                break;
            }
            // One malformed record shouldn't stop us reading the rest.
            let _ = decode_event(&buf[start..end], out);
            pos = end + 4;
        }

        self.offset += pos as u64;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a TFRecord frame around a payload. CRC fields are zeroed — we don't
    /// check them, and this documents that.
    fn frame(payload: &[u8]) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        v.extend_from_slice(&0u32.to_le_bytes());
        v.extend_from_slice(payload);
        v.extend_from_slice(&0u32.to_le_bytes());
        v
    }

    fn varint(mut n: u64) -> Vec<u8> {
        let mut v = Vec::new();
        loop {
            let b = (n & 0x7f) as u8;
            n >>= 7;
            if n == 0 {
                v.push(b);
                return v;
            }
            v.push(b | 0x80);
        }
    }

    fn tagged(field: u32, wire: u8) -> Vec<u8> {
        varint(u64::from(field) << 3 | u64::from(wire))
    }

    fn len_delim(field: u32, body: &[u8]) -> Vec<u8> {
        let mut v = tagged(field, 2);
        v.extend(varint(body.len() as u64));
        v.extend_from_slice(body);
        v
    }

    /// Wrap a `Summary.Value` body into a full Event message.
    fn event(step: i64, wall_time: f64, value_body: &[u8]) -> Vec<u8> {
        let summary = len_delim(1, value_body);
        let mut e = Vec::new();
        e.extend(tagged(1, 1));
        e.extend_from_slice(&wall_time.to_bits().to_le_bytes());
        e.extend(tagged(2, 0));
        e.extend(varint(step as u64));
        e.extend(len_delim(5, &summary));
        e
    }

    fn simple_value_body(tag: &str, v: f32) -> Vec<u8> {
        let mut b = len_delim(1, tag.as_bytes());
        b.extend(tagged(2, 5));
        b.extend_from_slice(&v.to_bits().to_le_bytes());
        b
    }

    fn tensor_body(tag: &str, v: f32) -> Vec<u8> {
        // TensorProto { dtype: DT_FLOAT, tensor_content: <4 LE bytes> }
        let mut t = tagged(1, 0);
        t.extend(varint(DT_FLOAT));
        t.extend(len_delim(4, &v.to_le_bytes()));
        let mut b = len_delim(1, tag.as_bytes());
        b.extend(len_delim(8, &t));
        b
    }

    fn decode_all(bytes: &[u8]) -> Vec<(String, Point)> {
        let mut out = Vec::new();
        decode_event(bytes, &mut out).unwrap();
        out
    }

    #[test]
    fn decodes_legacy_simple_value() {
        let got = decode_all(&event(100, 1.5, &simple_value_body("train/loss", 0.25)));
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].0, "train/loss");
        assert_eq!(got[0].1.step, 100);
        assert_eq!(got[0].1.value, 0.25);
        assert_eq!(got[0].1.wall_time, 1.5);
    }

    #[test]
    fn decodes_modern_tensor_scalar() {
        let got = decode_all(&event(700_000, 9.0, &tensor_body("eval/mean_reward", 42.5)));
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].0, "eval/mean_reward");
        assert_eq!(got[0].1.step, 700_000);
        assert_eq!(got[0].1.value, 42.5);
    }

    #[test]
    fn tensor_scalar_reads_float_val_fallback() {
        // Some writers use the repeated float_val field instead of tensor_content.
        let mut t = tagged(1, 0);
        t.extend(varint(DT_FLOAT));
        t.extend(tagged(5, 5));
        t.extend_from_slice(&7.25f32.to_bits().to_le_bytes());
        assert_eq!(tensor_scalar(&t), Some(7.25));
    }

    #[test]
    fn skips_unknown_fields() {
        // A file_version event (field 3) carries no summary and must not error.
        let mut e = tagged(1, 1);
        e.extend_from_slice(&0f64.to_bits().to_le_bytes());
        e.extend(len_delim(3, b"brain.Event:2"));
        assert!(decode_all(&e).is_empty());
    }

    #[test]
    fn drops_non_finite_values() {
        let got = decode_all(&event(1, 0.0, &simple_value_body("train/loss", f32::NAN)));
        assert!(got.is_empty());
    }

    #[test]
    fn reads_framed_records_and_resumes_from_offset() {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("magnitui-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("events.out.tfevents.1.host");

        let mut f = File::create(&path).unwrap();
        f.write_all(&frame(&event(1, 0.0, &simple_value_body("a", 1.0))))
            .unwrap();
        f.flush().unwrap();

        let mut ef = EventFile::new(path.clone());
        let mut out = Vec::new();
        ef.read_new(&mut out).unwrap();
        assert_eq!(out.len(), 1);

        // Append a second record; the reader must return only the new one.
        let mut f = File::options().append(true).open(&path).unwrap();
        f.write_all(&frame(&event(2, 0.0, &simple_value_body("a", 2.0))))
            .unwrap();
        f.flush().unwrap();

        out.clear();
        ef.read_new(&mut out).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].1.step, 2);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn gives_up_on_a_file_whose_framing_is_lost() {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("magnitui-corrupt-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("events.out.tfevents.3.host");

        // A length prefix far beyond any real record.
        let mut f = File::create(&path).unwrap();
        f.write_all(&u64::MAX.to_le_bytes()).unwrap();
        f.write_all(&[0u8; 64]).unwrap();
        f.flush().unwrap();

        let mut ef = EventFile::new(path.clone());
        let mut out = Vec::new();
        assert!(ef.read_new(&mut out).is_err(), "bad framing is reported once");
        assert!(ef.is_failed());
        assert!(
            ef.read_new(&mut out).is_ok(),
            "a dead file is skipped rather than re-erroring every poll"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn leaves_partial_trailing_record_for_next_poll() {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("magnitui-partial-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("events.out.tfevents.2.host");

        let full = frame(&event(1, 0.0, &simple_value_body("a", 1.0)));
        let mut f = File::create(&path).unwrap();
        f.write_all(&full).unwrap();
        // A half-written second record, as a live writer would leave it.
        f.write_all(&full[..full.len() / 2]).unwrap();
        f.flush().unwrap();

        let mut ef = EventFile::new(path.clone());
        let mut out = Vec::new();
        ef.read_new(&mut out).unwrap();
        assert_eq!(out.len(), 1, "partial record must not be parsed");

        // Complete it; the reader picks it up without re-reporting the first.
        let mut f = File::options().append(true).open(&path).unwrap();
        f.write_all(&full[full.len() / 2..]).unwrap();
        f.flush().unwrap();

        out.clear();
        ef.read_new(&mut out).unwrap();
        assert_eq!(out.len(), 1);

        std::fs::remove_dir_all(&dir).ok();
    }
}
