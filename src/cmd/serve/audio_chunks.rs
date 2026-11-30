//! Long uploads to `/v1/audio/transcriptions` on a llama-server backend.
//!
//! The speech encoders behind llama-server's mtmd audio path (Whisper's,
//! and so Voxtral's) read 30 s windows. A longer clip sent as one request
//! comes back as a few sentences, with no error. So an upload longer than
//! [`WINDOW_SECS`] is cut into chunks of at most that, each is transcribed
//! in order against the same backend, and the replies are joined into the
//! one the backend would have given a short clip.
//!
//! Chunked: PCM WAV (any rate, channel count and sample width, cut without
//! re-encoding), and mp3, m4a/mp4, ogg, webm/mkv, flac and aac when an
//! `ffmpeg` binary is installed (converted to 16 kHz mono WAV first, as
//! `mediagen` runs it). Everything else, a stream, and any
//! `response_format` but `json` and `text` (timestamps would need an
//! offset per chunk) go to the backend as they came.
//!
//! A chunk asks for `temperature` 0 unless the request names one: at the
//! backend's default sampling the same audio came back with 3 to 25 words
//! run to run, because the model sometimes ends a chunk after one sentence.

use std::ops::Range;

use anyhow::Context;
use axum::body::Bytes;
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::Response;
use reqwest::Client;
use serde_json::Value;

use super::openai::{multipart_parser, part_head};
use super::relay::{post_proxied, relay};
use super::sched::ActivityGuard;
use super::{AppError, Target};

/// The longest audio the backend is sent in one request, in seconds. The
/// encoder reads 30 s, but measured on Voxtral Mini Q4_K_M (greedy, one clip
/// cut into equal tiles) the transcript is already thin from about 20 s a
/// request and loses most of the speech by 28 s, while tiles of 12 to 18 s
/// kept it. llmman does not read a window from the model (an mmproj GGUF
/// names none for Voxtral), so this one value serves every llama-server model.
pub(super) const WINDOW_SECS: usize = 15;

/// How far before a chunk's end the quietest point is looked for, in seconds.
const SEARCH_SECS: usize = 3;

/// The shortest chunk a cut may leave at the end, in seconds: a stub of a
/// few samples makes a model invent words.
const MIN_TAIL_SECS: usize = 1;

/// Length of the span whose energy is compared, in samples per second / this.
const PROBE_DIVISOR: usize = 50;

/// Longest an `ffmpeg` conversion may run.
const FFMPEG_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(300);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sample {
    U8,
    I16,
    I24,
    I32,
    F32,
    F64,
}

impl Sample {
    fn size(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::I16 => 2,
            Self::I24 => 3,
            Self::I32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }

    /// The sample at the start of `b`, as an amplitude in about -1..1.
    fn read(self, b: &[u8]) -> f32 {
        match self {
            Self::U8 => (f32::from(b[0]) - 128.0) / 128.0,
            Self::I16 => f32::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0,
            Self::I24 => {
                let v = i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8;
                v as f32 / 8_388_608.0
            }
            Self::I32 => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 / 2_147_483_648.0,
            Self::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            Self::F64 => {
                f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32
            }
        }
    }
}

/// A WAV file's layout, over bytes the caller keeps.
#[derive(Debug)]
struct Wav {
    /// The `fmt ` chunk body, written unchanged into every chunk.
    fmt: Vec<u8>,
    rate: u32,
    channels: usize,
    sample: Sample,
    /// Bytes per frame (one sample of every channel).
    block: usize,
    /// The sample bytes, a whole number of frames.
    data: Range<usize>,
}

fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

impl Wav {
    /// The layout of an uncompressed WAV (integer PCM, or IEEE float, also
    /// as `WAVE_FORMAT_EXTENSIBLE`); `None` for anything else. Lenient where
    /// a streamed file is: a `data` length of 0xFFFFFFFF, or past the end,
    /// runs to the end of the input.
    fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
            return None;
        }
        let mut fmt: Option<(Vec<u8>, u32, usize, Sample)> = None;
        let mut pos = 12;
        while bytes.len().checked_sub(pos)? >= 8 {
            let id = &bytes[pos..pos + 4];
            let declared = u32_at(bytes, pos + 4) as usize;
            let body = pos + 8;
            let avail = bytes.len() - body;
            if id == b"data" {
                let (fmt, rate, channels, sample) = fmt?;
                let len = if declared > avail { avail } else { declared };
                let block = channels * sample.size();
                let len = len - len % block;
                return Some(Self {
                    fmt,
                    rate,
                    channels,
                    sample,
                    block,
                    data: body..body + len,
                });
            }
            if declared > avail {
                return None;
            }
            if id == b"fmt " {
                fmt = Some(Self::parse_fmt(&bytes[body..body + declared])?);
            }
            pos = body + declared + (declared & 1);
        }
        None
    }

    fn parse_fmt(body: &[u8]) -> Option<(Vec<u8>, u32, usize, Sample)> {
        if body.len() < 16 {
            return None;
        }
        let mut tag = u16_at(body, 0);
        let channels = usize::from(u16_at(body, 2));
        let rate = u32_at(body, 4);
        let block_align = usize::from(u16_at(body, 12));
        if tag == 0xFFFE {
            // The sub-format GUID starts with the real tag.
            if body.len() < 26 {
                return None;
            }
            tag = u16_at(body, 24);
        }
        if channels == 0 || rate == 0 || block_align == 0 || block_align % channels != 0 {
            return None;
        }
        let sample = match (tag, block_align / channels) {
            (1, 1) => Sample::U8,
            (1, 2) => Sample::I16,
            (1, 3) => Sample::I24,
            (1, 4) => Sample::I32,
            (3, 4) => Sample::F32,
            (3, 8) => Sample::F64,
            _ => return None,
        };
        Some((body.to_vec(), rate, channels, sample))
    }

    fn frames(&self) -> usize {
        self.data.len() / self.block
    }

    /// Mean square of the samples of frame `i` of `bytes` (the file this
    /// was parsed from).
    fn energy(&self, bytes: &[u8], i: usize) -> f32 {
        let at = self.data.start + i * self.block;
        let size = self.sample.size();
        let sum: f32 = (0..self.channels)
            .map(|c| {
                let v = self.sample.read(&bytes[at + c * size..]);
                v * v
            })
            .sum();
        sum / self.channels as f32
    }

    /// A WAV file of frames `range` of `bytes`, with this file's format.
    fn chunk(&self, bytes: &[u8], range: Range<usize>) -> Vec<u8> {
        let data = &bytes
            [self.data.start + range.start * self.block..self.data.start + range.end * self.block];
        let fmt_pad = self.fmt.len() & 1;
        let data_pad = data.len() & 1;
        let riff = 4 + 8 + self.fmt.len() + fmt_pad + 8 + data.len() + data_pad;
        let mut out = Vec::with_capacity(riff + 8);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(riff as u32).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&(self.fmt.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.fmt);
        out.resize(out.len() + fmt_pad, 0);
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
        out.resize(out.len() + data_pad, 0);
        out
    }
}

/// The frame boundaries `[0, .., total]` that cut `total` frames at `rate`
/// into chunks of at most [`WINDOW_SECS`]. Each cut is the middle of the
/// quietest span (by `energy`, the mean square of a frame) in the last
/// [`SEARCH_SECS`] before the chunk is full, the latest if several are as
/// quiet; a hard cut at the window only if there is no room to search. A
/// cut leaves at least [`MIN_TAIL_SECS`] behind it.
fn cut_points(total: usize, rate: usize, energy: impl Fn(usize) -> f32) -> Vec<usize> {
    let (window, search, min_tail) = (WINDOW_SECS * rate, SEARCH_SECS * rate, MIN_TAIL_SECS * rate);
    let probe = (rate / PROBE_DIVISOR).max(1);
    let step = (probe / 2).max(1);
    let mut cuts = vec![0];
    let mut start = 0;
    while total - start > window {
        let limit = start + window.min(total - start - min_tail);
        let lo = limit.saturating_sub(search).max(start + 1);
        let mut cut = limit;
        let mut quietest = f32::INFINITY;
        let mut pos = lo;
        while pos + probe <= limit {
            let e: f32 = (pos..pos + probe).map(&energy).sum();
            if e <= quietest {
                quietest = e;
                cut = pos + probe / 2;
            }
            pos += step;
        }
        cuts.push(cut);
        start = cut;
    }
    cuts.push(total);
    cuts
}

/// Whether `bytes` start like a container `ffmpeg` is asked to convert.
fn is_audio_container(bytes: &[u8]) -> bool {
    let head = |n: usize| bytes.get(..n).unwrap_or_default();
    head(3) == b"ID3"
        || head(4) == b"OggS"
        || head(4) == b"fLaC"
        || head(4) == [0x1A, 0x45, 0xDF, 0xA3]
        || bytes.get(4..8) == Some(b"ftyp")
        // an MPEG audio or ADTS AAC frame sync
        || (bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] & 0xE0 == 0xE0)
        // a RIFF/WAVE that is not PCM (ADPCM, a-law, ...)
        || (head(4) == b"RIFF" && bytes.get(8..12) == Some(b"WAVE"))
}

/// `bytes` as 16 kHz mono PCM16 WAV through `ffmpeg`; `None` if there is no
/// `ffmpeg` or it cannot read them.
async fn ffmpeg_wav(bytes: &[u8]) -> Option<Vec<u8>> {
    let mut seed = [0u8; 4];
    crate::auth::fill_random(&mut seed).ok()?;
    let dir = std::env::temp_dir().join(format!(
        "llmman-stt-{}-{:08x}",
        std::process::id(),
        u32::from_le_bytes(seed)
    ));
    tokio::fs::create_dir(&dir).await.ok()?;
    let run = async {
        let (src, dst) = (dir.join("in.bin"), dir.join("out.wav"));
        tokio::fs::write(&src, bytes).await.ok()?;
        let mut cmd = tokio::process::Command::new("ffmpeg");
        cmd.args(["-nostdin", "-loglevel", "error", "-y", "-i"])
            .arg(&src)
            .args(["-vn", "-map", "0:a:0", "-ac", "1", "-ar", "16000"])
            .args(["-c:a", "pcm_s16le", "-f", "wav"])
            .arg(&dst)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .kill_on_drop(true);
        let status = tokio::time::timeout(FFMPEG_TIMEOUT, cmd.status())
            .await
            .ok()?
            .ok()?;
        if !status.success() {
            return None;
        }
        tokio::fs::read(&dst).await.ok()
    };
    let out = run.await;
    let _ = tokio::fs::remove_dir_all(&dir).await;
    out
}

/// One form part other than the audio, as it came.
struct Part {
    disposition: HeaderValue,
    content_type: Option<HeaderValue>,
    data: Vec<u8>,
}

/// An upload longer than [`WINDOW_SECS`], ready to be sent in chunks.
pub(super) struct LongAudio {
    boundary: String,
    /// The parts in request order, `None` standing in for the audio.
    parts: Vec<Option<Part>>,
    /// WAV of the whole upload, and its layout.
    audio: Vec<u8>,
    wav: Wav,
    /// Frame ranges, one per chunk.
    chunks: Vec<Range<usize>>,
    /// Whether the reply is plain text rather than JSON.
    text: bool,
    /// Whether the form sets `temperature`; if not, each chunk asks for 0.
    temperature: bool,
}

impl LongAudio {
    /// The request for chunk `i`: the upload's own form with the audio
    /// replaced by that chunk, as a WAV.
    fn body(&self, i: usize) -> Bytes {
        let chunk = self.wav.chunk(&self.audio, self.chunks[i].clone());
        let mut out = Vec::with_capacity(chunk.len() + 1024);
        for part in &self.parts {
            match part {
                Some(p) => {
                    out.extend_from_slice(&part_head(
                        &self.boundary,
                        p.disposition.as_bytes(),
                        p.content_type.as_ref().map(HeaderValue::as_bytes),
                    ));
                    out.extend_from_slice(&p.data);
                }
                None => {
                    let disposition =
                        format!("form-data; name=\"file\"; filename=\"chunk-{}.wav\"", i + 1);
                    out.extend_from_slice(&part_head(
                        &self.boundary,
                        disposition.as_bytes(),
                        Some(b"audio/wav"),
                    ));
                    out.extend_from_slice(&chunk);
                }
            }
            out.extend_from_slice(b"\r\n");
        }
        if !self.temperature {
            out.extend_from_slice(&part_head(
                &self.boundary,
                b"form-data; name=\"temperature\"",
                None,
            ));
            out.extend_from_slice(b"0\r\n");
        }
        out.extend_from_slice(format!("--{}--\r\n", self.boundary).as_bytes());
        Bytes::from(out)
    }
}

/// The chunks of a transcription request, or `None` if it goes to the
/// backend as it came: not a recognisable audio upload, a stream, a reply
/// format that is not chunked, or audio of at most [`WINDOW_SECS`].
pub(super) async fn plan(body: &Bytes, headers: &HeaderMap) -> Option<LongAudio> {
    let (boundary, mut multipart) = multipart_parser(body, headers)?;
    let mut parts = Vec::new();
    let mut file: Option<Vec<u8>> = None;
    let (mut stream, mut format, mut temperature) = (false, String::new(), false);
    while let Some(mut field) = multipart.next_field().await.ok()? {
        if (field.headers().keys()).any(|k| k != "content-disposition" && k != "content-type") {
            return None;
        }
        let disposition = field.headers().get("content-disposition")?.clone();
        let content_type = field.headers().get("content-type").cloned();
        let name = field.name().map(str::to_string);
        let mut data = Vec::new();
        while let Some(chunk) = field.chunk().await.ok()? {
            data.extend_from_slice(&chunk);
        }
        match name.as_deref() {
            Some("file") => {
                if file.replace(data).is_some() {
                    return None;
                }
                parts.push(None);
                continue;
            }
            Some("stream") => stream = data.trim_ascii() == b"true",
            Some("temperature") => temperature = true,
            Some("response_format") => format = String::from_utf8(data.clone()).ok()?,
            _ => {}
        }
        parts.push(Some(Part {
            disposition,
            content_type,
            data,
        }));
    }
    let format = format.trim();
    if stream || !matches!(format, "" | "json" | "text") {
        return None;
    }
    let upload = file?;
    let (audio, wav) = match Wav::parse(&upload) {
        Some(wav) => (upload, wav),
        None if is_audio_container(&upload) => {
            let audio = ffmpeg_wav(&upload).await?;
            let wav = Wav::parse(&audio)?;
            (audio, wav)
        }
        None => return None,
    };
    let rate = wav.rate as usize;
    let total = wav.frames();
    if total <= WINDOW_SECS * rate {
        return None;
    }
    let cuts = cut_points(total, rate, |i| wav.energy(&audio, i));
    let chunks = cuts.windows(2).map(|w| w[0]..w[1]).collect();
    Some(LongAudio {
        boundary,
        parts,
        audio,
        wav,
        chunks,
        text: format == "text",
        temperature,
    })
}

/// `texts` as one transcript: each trimmed, empty ones dropped, a single
/// space between.
fn join_texts(texts: &[&str]) -> String {
    let mut out = String::new();
    for text in texts.iter().map(|t| t.trim()).filter(|t| !t.is_empty()) {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(text);
    }
    out
}

/// Adds the numbers of `from` into `into`, through nested objects; other
/// values (`"type": "tokens"`) stay as `into` has them, and a key only
/// `from` has is taken.
fn add_usage(into: &mut Value, from: &Value) {
    match (into, from) {
        (Value::Number(a), Value::Number(b)) => {
            if let (Some(x), Some(y)) = (a.as_u64(), b.as_u64()) {
                *a = (x + y).into();
            } else if let (Some(x), Some(y)) = (a.as_i64(), b.as_i64()) {
                *a = (x + y).into();
            } else if let Some(sum) = serde_json::Number::from_f64(
                a.as_f64().unwrap_or_default() + b.as_f64().unwrap_or_default(),
            ) {
                *a = sum;
            }
        }
        (Value::Object(a), Value::Object(b)) => {
            for (key, value) in b {
                match a.get_mut(key) {
                    Some(mine) => add_usage(mine, value),
                    None => {
                        a.insert(key.clone(), value.clone());
                    }
                }
            }
        }
        _ => {}
    }
}

/// The reply to the whole request from the JSON replies to its chunks: the
/// first one with `text` joined and `usage` summed. `Err` names a reply
/// that has no `text`.
fn merge_json(replies: &[Bytes]) -> Result<Bytes, String> {
    let mut merged: Option<Value> = None;
    let mut texts = Vec::new();
    for (i, raw) in replies.iter().enumerate() {
        let reply: Value = serde_json::from_slice(raw)
            .map_err(|e| format!("chunk {} of the transcription is not JSON: {e}", i + 1))?;
        let text = reply["text"]
            .as_str()
            .ok_or_else(|| format!("chunk {} of the transcription has no \"text\"", i + 1))?
            .to_string();
        texts.push(text);
        match &mut merged {
            None => merged = Some(reply),
            Some(first) => {
                if let Some(usage) = reply.get("usage") {
                    match first.get_mut("usage") {
                        Some(sum) => add_usage(sum, usage),
                        None => first["usage"] = usage.clone(),
                    }
                }
            }
        }
    }
    let mut merged = merged.ok_or("no chunks")?;
    let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
    merged["text"] = Value::String(join_texts(&texts));
    serde_json::to_vec(&merged)
        .map(Bytes::from)
        .map_err(|e| e.to_string())
}

/// Sends the chunks of `long` to `route` on `target` one after another and
/// answers with the one transcript. A chunk the backend refuses ends it:
/// that reply goes back unchanged.
pub(super) async fn transcribe(
    client: &Client,
    target: &Target,
    route: &str,
    headers: &HeaderMap,
    long: LongAudio,
    activity: ActivityGuard,
) -> Result<Response, AppError> {
    eprintln!(
        "[llmman] transcription audio is over {WINDOW_SECS} s: sent as {} chunks",
        long.chunks.len()
    );
    let mut replies = Vec::with_capacity(long.chunks.len());
    let mut first = None;
    for i in 0..long.chunks.len() {
        let resp = post_proxied(client, target, route, headers, long.body(i)).await?;
        if !resp.status().is_success() {
            return Ok(relay(resp, activity));
        }
        if first.is_none() {
            first = Some((resp.status(), resp.headers().clone()));
        }
        replies.push(
            resp.bytes()
                .await
                .context("read inference backend response")?,
        );
    }
    drop(activity);
    let merged = if long.text {
        let texts: Vec<_> = replies
            .iter()
            .map(|r| String::from_utf8_lossy(r).into_owned())
            .collect();
        let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
        Ok(Bytes::from(join_texts(&texts)))
    } else {
        merge_json(&replies)
    };
    let body = merged.map_err(|e| AppError::status(StatusCode::BAD_GATEWAY, e))?;
    let (status, reply_headers) = first.context("no chunks")?;
    let mut builder = Response::builder().status(status.as_u16());
    for (k, v) in &reply_headers {
        if k != reqwest::header::CONTENT_LENGTH && k != reqwest::header::TRANSFER_ENCODING {
            builder = builder.header(k, v);
        }
    }
    Ok(builder.body(axum::body::Body::from(body)).unwrap())
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{multipart_parts, multipart_upload, Part, BOUNDARY};
    use super::*;

    const RATE: u32 = 8000;

    /// PCM16 mono samples as a WAV file.
    fn wav_i16(samples: &[i16], rate: u32) -> Vec<u8> {
        let mut fmt = Vec::new();
        for v in [1u16, 1] {
            fmt.extend_from_slice(&v.to_le_bytes());
        }
        fmt.extend_from_slice(&rate.to_le_bytes());
        fmt.extend_from_slice(&(rate * 2).to_le_bytes());
        fmt.extend_from_slice(&2u16.to_le_bytes());
        fmt.extend_from_slice(&16u16.to_le_bytes());
        let data: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        riff(&fmt, &data)
    }

    fn riff(fmt: &[u8], data: &[u8]) -> Vec<u8> {
        let mut out = b"RIFF".to_vec();
        out.extend_from_slice(&((4 + 8 + fmt.len() + 8 + data.len()) as u32).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
        out.extend_from_slice(fmt);
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
        out
    }

    /// `secs` of a 440 Hz tone, with `gaps` (start s, length s) silent.
    fn tone(secs: usize, rate: u32, gaps: &[(f64, f64)]) -> Vec<i16> {
        (0..secs * rate as usize)
            .map(|i| {
                let t = i as f64 / f64::from(rate);
                if gaps.iter().any(|(at, len)| t >= *at && t < at + len) {
                    0
                } else {
                    (f64::sin(t * 440.0 * std::f64::consts::TAU) * 12000.0) as i16
                }
            })
            .collect()
    }

    fn samples_of(wav: &[u8]) -> Vec<i16> {
        let wav_file = Wav::parse(wav).unwrap();
        wav[wav_file.data]
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect()
    }

    #[test]
    fn a_split_wav_keeps_every_sample_and_has_valid_headers() {
        let samples = tone(70, RATE, &[]);
        let file = wav_i16(&samples, RATE);
        let wav = Wav::parse(&file).unwrap();
        assert_eq!(
            (wav.rate, wav.channels, wav.frames()),
            (RATE, 1, samples.len())
        );
        let cuts = cut_points(wav.frames(), RATE as usize, |i| wav.energy(&file, i));
        assert!(cuts.len() >= 4, "{cuts:?}");
        let mut joined = Vec::new();
        for w in cuts.windows(2) {
            let chunk = wav.chunk(&file, w[0]..w[1]);
            let inner = Wav::parse(&chunk).unwrap();
            assert_eq!(inner.frames(), w[1] - w[0]);
            assert_eq!(u32_at(&chunk, 4) as usize + 8, chunk.len());
            joined.extend(samples_of(&chunk));
        }
        assert_eq!(joined, samples);
    }

    #[test]
    fn the_cut_is_the_quietest_point_before_the_window_is_full() {
        // a pause 1.2 s before the end of the window, inside the 3 s search
        let gap = (WINDOW_SECS as f64 - 1.2, 0.2);
        let samples = tone(WINDOW_SECS + 12, RATE, &[gap]);
        let file = wav_i16(&samples, RATE);
        let wav = Wav::parse(&file).unwrap();
        let cuts = cut_points(wav.frames(), RATE as usize, |i| wav.energy(&file, i));
        assert_eq!(cuts.len(), 3, "{cuts:?}");
        let at = cuts[1] as f64 / f64::from(RATE);
        assert!(at >= gap.0 && at <= gap.0 + gap.1, "cut at {at} s");
    }

    #[test]
    fn a_gap_past_the_search_range_is_not_used() {
        let samples = tone(WINDOW_SECS + 12, RATE, &[(WINDOW_SECS as f64 - 6.0, 0.5)]);
        let file = wav_i16(&samples, RATE);
        let wav = Wav::parse(&file).unwrap();
        let cuts = cut_points(wav.frames(), RATE as usize, |i| wav.energy(&file, i));
        let at = cuts[1] as f64 / f64::from(RATE);
        assert!(
            at > (WINDOW_SECS - SEARCH_SECS) as f64 && at <= WINDOW_SECS as f64,
            "{at}"
        );
    }

    #[test]
    fn chunks_are_within_the_window_and_leave_no_stub() {
        let rate = RATE as usize;
        for secs in [WINDOW_SECS + 1, 2 * WINDOW_SECS, 3 * WINDOW_SECS + 1, 200] {
            let total = secs * rate + 123;
            let cuts = cut_points(total, rate, |i| (i % 97) as f32);
            assert_eq!((cuts[0], *cuts.last().unwrap()), (0, total), "{secs}");
            for w in cuts.windows(2) {
                assert!(
                    w[1] > w[0] && w[1] - w[0] <= WINDOW_SECS * rate,
                    "{secs}: {cuts:?}"
                );
            }
            let tail = cuts[cuts.len() - 1] - cuts[cuts.len() - 2];
            assert!(tail >= MIN_TAIL_SECS * rate, "{secs}: tail {tail}");
            let spans = cuts.len() - 1;
            assert_eq!(spans, total.div_ceil(WINDOW_SECS * rate), "{secs}");
        }
    }

    #[test]
    fn a_flat_signal_is_cut_at_the_latest_point() {
        let cuts = cut_points(60 * 100, 100, |_| 0.25);
        let limit = WINDOW_SECS * 100;
        assert!(cuts[1] <= limit && cuts[1] > limit - 10, "{cuts:?}");
    }

    #[test]
    fn other_wav_encodings_are_split_whole_frames_at_a_time() {
        // stereo 24-bit
        let frames = 40 * RATE as usize;
        let mut data = Vec::new();
        for i in 0..frames {
            for c in 0..2u8 {
                let v = (i as i32 % 1000) * 300 + i32::from(c);
                data.extend_from_slice(&v.to_le_bytes()[..3]);
            }
        }
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&1u16.to_le_bytes());
        fmt.extend_from_slice(&2u16.to_le_bytes());
        fmt.extend_from_slice(&RATE.to_le_bytes());
        fmt.extend_from_slice(&(RATE * 6).to_le_bytes());
        fmt.extend_from_slice(&6u16.to_le_bytes());
        fmt.extend_from_slice(&24u16.to_le_bytes());
        let file = riff(&fmt, &data);
        let wav = Wav::parse(&file).unwrap();
        assert_eq!(
            (wav.channels, wav.sample, wav.frames()),
            (2, Sample::I24, frames)
        );
        let chunk = wav.chunk(&file, 10..25);
        let inner = Wav::parse(&chunk).unwrap();
        assert_eq!(inner.fmt, fmt);
        assert_eq!(&chunk[inner.data.clone()], &data[10 * 6..25 * 6]);

        // float32 mono, as WAVE_FORMAT_EXTENSIBLE
        let mut ext = Vec::new();
        ext.extend_from_slice(&0xFFFEu16.to_le_bytes());
        ext.extend_from_slice(&1u16.to_le_bytes());
        ext.extend_from_slice(&RATE.to_le_bytes());
        ext.extend_from_slice(&(RATE * 4).to_le_bytes());
        ext.extend_from_slice(&4u16.to_le_bytes());
        ext.extend_from_slice(&32u16.to_le_bytes());
        ext.extend_from_slice(&22u16.to_le_bytes());
        ext.extend_from_slice(&32u16.to_le_bytes());
        ext.extend_from_slice(&4u32.to_le_bytes());
        ext.extend_from_slice(&3u16.to_le_bytes());
        ext.extend_from_slice(&[0; 14]);
        let floats: Vec<u8> = [0.5f32, -0.5]
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let wav = Wav::parse(&riff(&ext, &floats)).unwrap();
        assert_eq!((wav.sample, wav.frames()), (Sample::F32, 2));
    }

    #[test]
    fn what_is_not_uncompressed_wav_is_not_parsed() {
        assert!(Wav::parse(b"").is_none());
        assert!(Wav::parse(b"ID3\x04 not a wav").is_none());
        // ADPCM
        let mut fmt = vec![0u8; 16];
        fmt[0] = 2;
        fmt[2] = 1;
        fmt[4..8].copy_from_slice(&RATE.to_le_bytes());
        fmt[12] = 1;
        assert!(Wav::parse(&riff(&fmt, &[0; 8])).is_none());
        // no fmt chunk before data
        let file = wav_i16(&[0; 4], RATE);
        let mut no_fmt = file[..12].to_vec();
        no_fmt.extend_from_slice(&file[36..]);
        assert!(Wav::parse(&no_fmt).is_none());
        // a truncated header
        assert!(Wav::parse(&file[..30]).is_none());
    }

    #[test]
    fn a_streamed_header_runs_to_the_end_of_the_input() {
        let mut file = wav_i16(&tone(1, RATE, &[]), RATE);
        file.push(0); // half a frame
        file[40..44].copy_from_slice(&u32::MAX.to_le_bytes());
        let wav = Wav::parse(&file).unwrap();
        assert_eq!(wav.frames(), RATE as usize);
    }

    #[test]
    fn containers_are_recognised_by_their_first_bytes() {
        for head in [
            &b"ID3\x04\0\0"[..],
            b"OggS\0\x02",
            b"fLaC\0\0",
            &[0x1A, 0x45, 0xDF, 0xA3, 0x9F],
            b"\0\0\0\x20ftypM4A ",
            &[0xFF, 0xFB, 0x90, 0x00],
            &[0xFF, 0xF1, 0x50, 0x80],
        ] {
            assert!(is_audio_container(head), "{head:?}");
        }
        for head in [
            &b"{\"a\":1}"[..],
            b"",
            b"\xFF",
            b"hello world",
            &[0xFF, 0x00],
        ] {
            assert!(!is_audio_container(head), "{head:?}");
        }
    }

    #[test]
    fn transcripts_are_joined_by_one_space() {
        assert_eq!(join_texts(&["a b", " c.\n", "", "d"]), "a b c. d");
        assert_eq!(join_texts(&[]), "");
        assert_eq!(join_texts(&["only"]), "only");
    }

    fn reply(text: &str, usage: serde_json::Value) -> Bytes {
        Bytes::from(
            serde_json::json!({"type": "transcript.text.done", "text": text, "usage": usage})
                .to_string(),
        )
    }

    #[test]
    fn json_replies_merge_into_one_with_summed_usage() {
        let usage = |i, o| {
            serde_json::json!({
                "type": "tokens", "input_tokens": i, "output_tokens": o, "total_tokens": i + o,
                "input_token_details": {"text_tokens": 10, "audio_tokens": i - 10},
            })
        };
        let merged = merge_json(&[
            reply("one two", usage(300, 5)),
            reply("three", usage(250, 2)),
            reply(" four", usage(100, 1)),
        ])
        .unwrap();
        let merged: serde_json::Value = serde_json::from_slice(&merged).unwrap();
        assert_eq!(merged["type"], "transcript.text.done");
        assert_eq!(merged["text"], "one two three four");
        assert_eq!(merged["usage"]["type"], "tokens");
        assert_eq!(merged["usage"]["input_tokens"], 650);
        assert_eq!(merged["usage"]["output_tokens"], 8);
        assert_eq!(merged["usage"]["total_tokens"], 658);
        assert_eq!(merged["usage"]["input_token_details"]["text_tokens"], 30);
        assert_eq!(merged["usage"]["input_token_details"]["audio_tokens"], 620);
    }

    #[test]
    fn a_json_reply_without_text_is_an_error_not_a_partial_transcript() {
        let ok = reply("x", serde_json::json!({}));
        for bad in ["not json", r#"{"error":"boom"}"#, r#"{"text":3}"#] {
            let err = merge_json(&[ok.clone(), Bytes::from(bad)]).unwrap_err();
            assert!(err.contains("chunk 2"), "{err}");
        }
        // a reply with no usage at all merges too
        let bare = Bytes::from(r#"{"text":"y"}"#);
        let merged = merge_json(&[bare.clone(), bare]).unwrap();
        assert_eq!(&merged[..], br#"{"text":"y y"}"#);
    }

    fn form(audio: &[u8], extra: &[(&'static str, &'static str)]) -> (Bytes, HeaderMap) {
        let mut parts: Vec<Part> = vec![
            ("model", None, b"m"),
            ("file", Some(("voice.wav", "audio/wav")), audio),
        ];
        for (k, v) in extra {
            parts.push((k, None, v.as_bytes()));
        }
        multipart_upload(&parts)
    }

    #[tokio::test]
    async fn a_long_upload_is_planned_as_ordered_chunks_of_the_same_form() {
        let samples = tone(70, RATE, &[]);
        let (body, headers) = form(
            &wav_i16(&samples, RATE),
            &[("prompt", "Transcribe."), ("response_format", "json")],
        );
        let long = plan(&body, &headers).await.unwrap();
        assert_eq!(long.chunks.len(), 5);
        let mut joined = Vec::new();
        for i in 0..long.chunks.len() {
            let chunk_body = long.body(i);
            let parts = multipart_parts(&chunk_body, &headers).await;
            let names: Vec<_> = parts.iter().map(|p| p.0.as_str()).collect();
            assert_eq!(
                names,
                ["model", "file", "prompt", "response_format", "temperature"]
            );
            assert_eq!(parts[4].3, b"0");
            assert_eq!(parts[0].3, b"m");
            assert_eq!(parts[2].3, b"Transcribe.");
            assert_eq!(parts[1].2.as_deref(), Some("audio/wav"));
            joined.extend(samples_of(&parts[1].3));
        }
        assert_eq!(joined, samples);
    }

    #[tokio::test]
    async fn a_temperature_the_client_set_is_kept() {
        let (body, headers) = form(
            &wav_i16(&tone(40, RATE, &[]), RATE),
            &[("temperature", "0.7")],
        );
        let long = plan(&body, &headers).await.unwrap();
        let chunk_body = long.body(0);
        let parts = multipart_parts(&chunk_body, &headers).await;
        let temps: Vec<_> = parts.iter().filter(|p| p.0 == "temperature").collect();
        assert_eq!(temps.len(), 1);
        assert_eq!(temps[0].3, b"0.7");
    }

    #[tokio::test]
    async fn anything_else_is_left_for_the_backend_as_it_came() {
        let long_wav = wav_i16(&tone(WINDOW_SECS + 12, RATE, &[]), RATE);
        let short_wav = wav_i16(&tone(WINDOW_SECS, RATE, &[]), RATE);
        assert!(plan(&form(&long_wav, &[]).0, &form(&long_wav, &[]).1)
            .await
            .is_some());
        let cases: Vec<(&str, (Bytes, HeaderMap))> = vec![
            ("at the window", form(&short_wav, &[])),
            ("a stream", form(&long_wav, &[("stream", "true")])),
            ("srt", form(&long_wav, &[("response_format", "srt")])),
            (
                "verbose_json",
                form(&long_wav, &[("response_format", "verbose_json")]),
            ),
            ("vtt", form(&long_wav, &[("response_format", "vtt")])),
            ("not audio", form(b"hello, this is not audio", &[])),
            ("empty", form(b"", &[])),
        ];
        for (what, (body, headers)) in cases {
            assert!(plan(&body, &headers).await.is_none(), "{what}");
        }
        // text and json are chunked
        for format in ["text", "json"] {
            let (body, headers) = form(&long_wav, &[("response_format", format)]);
            assert!(plan(&body, &headers).await.is_some(), "{format}");
        }
        // no file, two files, not multipart, a part with extra headers
        let (body, headers) = multipart_upload(&[("model", None, b"m")]);
        assert!(plan(&body, &headers).await.is_none());
        let (body, headers) = multipart_upload(&[
            ("file", Some(("a.wav", "audio/wav")), &long_wav),
            ("file", Some(("b.wav", "audio/wav")), &long_wav),
        ]);
        assert!(plan(&body, &headers).await.is_none());
        let json = HeaderMap::new();
        assert!(plan(&Bytes::from_static(b"{}"), &json).await.is_none());
        let (_, headers) = form(&long_wav, &[]);
        let odd = format!(
            "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"\r\nX-Extra: 1\r\n\r\nabc\r\n--{BOUNDARY}--\r\n"
        );
        assert!(plan(&Bytes::from(odd), &headers).await.is_none());
    }

    /// A container is converted by `ffmpeg` when there is one; the test is
    /// skipped where there is not.
    #[tokio::test]
    async fn a_long_flac_upload_is_converted_and_chunked() {
        if !crate::mediagen::encode::has_ffmpeg() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("llmman-chunk-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (src, dst) = (dir.join("in.wav"), dir.join("out.flac"));
        std::fs::write(&src, wav_i16(&tone(65, 16_000, &[]), 16_000)).unwrap();
        let status = std::process::Command::new("ffmpeg")
            .args(["-nostdin", "-loglevel", "error", "-y", "-i"])
            .arg(&src)
            .arg(&dst)
            .status()
            .unwrap();
        assert!(status.success());
        let flac = std::fs::read(&dst).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();

        let (body, headers) = form(&flac, &[]);
        let long = plan(&body, &headers).await.unwrap();
        assert_eq!(long.chunks.len(), 5);
        assert_eq!(long.wav.rate, 16_000);
        assert_eq!(long.wav.frames(), 65 * 16_000);
        // a short one is not
        let (body, headers) = form(&flac[..flac.len() / 10], &[]);
        assert!(plan(&body, &headers).await.is_none());
    }
}
