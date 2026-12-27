use std::fmt::Write;

use axum::{
    Json,
    http::header,
    response::{IntoResponse, Response},
};
use serde::Serialize;
use serde_json::json;
use tinyasr::Word;

use crate::inference::Transcript;

pub enum Format {
    Json,
    Text,
    Verbose { words: bool, segments: bool },
    Srt,
    Vtt,
}

#[derive(Serialize)]
struct TimedWord<'a> {
    word: &'a str,
    start: f32,
    end: f32,
}

#[derive(Serialize)]
struct Segment {
    id: usize,
    seek: u64,
    start: f32,
    end: f32,
    text: String,
    // Required by OpenAI clients. TinyASR exposes no Whisper token IDs or scores.
    tokens: [u32; 0],
    temperature: f32,
    avg_logprob: f32,
    compression_ratio: f32,
    no_speech_prob: f32,
}

fn text<'a>(words: impl Iterator<Item = &'a Word>) -> String {
    let mut result = String::new();
    for word in words {
        if !result.is_empty() && !word.join {
            result.push(' ');
        }
        result.push_str(&word.text);
    }
    result
}

fn segments(transcript: &Transcript) -> impl Iterator<Item = Segment> + '_ {
    transcript
        .pieces
        .iter()
        .filter_map(|piece| {
            let mut spoken = piece.iter().filter(|w| !w.text.trim().is_empty());
            let first = spoken.next()?;
            let last = spoken.next_back().unwrap_or(first);
            Some((first.start, last.end, text(piece.iter())))
        })
        .enumerate()
        .map(|(id, (start, end, text))| Segment {
            id,
            seek: (start * 100.0).round() as u64,
            start,
            end,
            text: text.trim().to_owned(),
            tokens: [],
            temperature: 0.0,
            avg_logprob: 0.0,
            compression_ratio: 0.0,
            no_speech_prob: 0.0,
        })
}

impl Format {
    pub fn render(self, transcript: Transcript) -> Response {
        let words = || transcript.pieces.iter().flatten();
        let usage = json!({"type": "duration", "seconds": transcript.duration.ceil() as u64});
        match self {
            Self::Json => Json(json!({ "text": text(words()), "usage": usage })).into_response(),
            Self::Text => text(words()).into_response(),
            Self::Verbose {
                words: include_words,
                segments: include_segments,
            } => {
                let mut body = json!({
                    "task": "transcribe",
                    "language": transcript.language,
                    "duration": transcript.duration,
                    "text": text(words()),
                    "usage": usage,
                });
                if include_segments {
                    body["segments"] = json!(segments(&transcript).collect::<Vec<_>>());
                }
                if include_words {
                    let timings: Vec<_> = words()
                        .filter(|w| !w.text.trim().is_empty())
                        .map(|w| TimedWord {
                            word: &w.text,
                            start: w.start,
                            end: w.end,
                        })
                        .collect();
                    body["words"] = json!(timings);
                }
                Json(body).into_response()
            }
            Self::Srt | Self::Vtt => {
                let vtt = matches!(self, Self::Vtt);
                let (mime, separator, mut body) = if vtt {
                    ("text/vtt; charset=utf-8", '.', String::from("WEBVTT\n\n"))
                } else {
                    ("application/x-subrip; charset=utf-8", ',', String::new())
                };
                for segment in segments(&transcript) {
                    let start = timestamp(segment.start, separator);
                    let end = timestamp(segment.end, separator);
                    let line = segment.text.replace('\n', " ");
                    if !vtt {
                        writeln!(body, "{}", segment.id + 1).unwrap();
                    }
                    writeln!(body, "{start} --> {end}\n{line}\n").unwrap();
                }
                ([(header::CONTENT_TYPE, mime)], body).into_response()
            }
        }
    }
}

fn timestamp(seconds: f32, separator: char) -> String {
    let ms = (f64::from(seconds) * 1000.0).round() as u64;
    format!(
        "{:02}:{:02}:{:02}{separator}{:03}",
        ms / 3_600_000,
        ms / 60_000 % 60,
        ms / 1000 % 60,
        ms % 1000
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamps_round_before_splitting_into_hours() {
        assert_eq!(timestamp(3599.9998, ','), "01:00:00,000");
        assert_eq!(timestamp(63.125, '.'), "00:01:03.125");
    }

    #[test]
    fn respects_word_boundaries_and_paragraphs() {
        let words = [
            ("One", false),
            ("two.", false),
            ("\n\n", true),
            ("日", true),
            ("本", true),
        ]
        .map(|(s, join)| Word {
            text: s.into(),
            start: 0.0,
            end: 1.0,
            join,
        });
        assert_eq!(text(words.iter()), "One two.\n\n日本");
    }
}
