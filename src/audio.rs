use std::{fs::File, io, process::Stdio, time::Duration};

use tinyasr::SAMPLE_RATE;
use tokio::{io::AsyncReadExt, process::Command, sync::mpsc, time::timeout};

const CHUNK_BYTES: u64 = SAMPLE_RATE as u64 * 2;
const DECODE_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug)]
pub enum DecodeError {
    InvalidAudio,
    TooLong,
    Io(io::Error),
}

fn ffmpeg() -> Command {
    let mut command = Command::new("ffmpeg");
    command
        .env_remove("API_KEY")
        .env_remove("FFREPORT")
        .kill_on_drop(true)
        .stderr(Stdio::null());
    command
}

pub async fn check_ffmpeg() -> anyhow::Result<()> {
    let status = ffmpeg()
        .arg("-version")
        .stdout(Stdio::null())
        .status()
        .await?;
    anyhow::ensure!(status.success(), "ffmpeg -version failed");
    Ok(())
}

/// Read an anonymous, seekable upload, so MP4s with metadata at the end work.
/// Only the inherited descriptor is accessible to input demuxers.
pub async fn decode(
    file: File,
    max_seconds: u32,
    sender: mpsc::Sender<Vec<f32>>,
) -> Result<(), DecodeError> {
    let mut child = ffmpeg()
        .args(["-nostdin", "-xerror", "-threads", "1"])
        .args(["-protocol_whitelist", "fd"])
        .args([
            "-format_whitelist",
            "aac,aiff,flac,matroska,webm,mov,mp4,m4a,mp3,ogg,wav",
        ])
        .args(["-i", "fd:", "-map", "0:a:0", "-ac", "1", "-ar"])
        .arg(SAMPLE_RATE.to_string())
        .args(["-f", "s16le", "pipe:1"])
        .stdin(file)
        .stdout(Stdio::piped())
        .spawn()
        .map_err(DecodeError::Io)?;
    let mut output = child.stdout.take().expect("piped stdout");
    let mut bytes = Vec::with_capacity(CHUNK_BYTES as usize);
    let mut total = 0;
    loop {
        bytes.clear();
        let n = timeout(
            DECODE_TIMEOUT,
            (&mut output).take(CHUNK_BYTES).read_to_end(&mut bytes),
        )
        .await
        .map_err(|_| DecodeError::InvalidAudio)?
        .map_err(DecodeError::Io)?;
        if n == 0 {
            break;
        }
        total += n as u64;
        if total > u64::from(max_seconds) * CHUNK_BYTES {
            return Err(DecodeError::TooLong);
        }
        let (frames, tail) = bytes.as_chunks::<2>();
        if !tail.is_empty() {
            return Err(DecodeError::InvalidAudio);
        }
        let samples = frames
            .iter()
            .map(|&sample| f32::from(i16::from_le_bytes(sample)) / 32768.0)
            .collect();
        if sender.send(samples).await.is_err() {
            return Ok(());
        }
    }
    let status = timeout(DECODE_TIMEOUT, child.wait())
        .await
        .map_err(|_| DecodeError::InvalidAudio)?
        .map_err(DecodeError::Io)?;
    if !status.success() || total == 0 {
        return Err(DecodeError::InvalidAudio);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::{Seek, Write};

    use super::*;

    fn upload(bytes: &[u8]) -> File {
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(bytes).unwrap();
        file.rewind().unwrap();
        file
    }

    #[tokio::test]
    async fn rejects_invalid_audio_and_playlists() {
        for input in [
            b"not audio".as_slice(),
            b"#EXTM3U\nhttps://example.com/foo.wav",
        ] {
            let (tx, _rx) = mpsc::channel(1);
            assert!(matches!(
                decode(upload(input), 10, tx).await,
                Err(DecodeError::InvalidAudio)
            ));
        }
    }

    #[tokio::test]
    async fn resamples_and_enforces_decoded_duration() {
        // Two seconds of 8 kHz mono signed 16-bit PCM.
        let mut wav = b"RIFF\x24\x7d\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\x40\x1f\0\0\x80\x3e\0\0\x02\0\x10\0data\0\x7d\0\0".to_vec();
        wav.resize(wav.len() + 32000, 0);
        let (tx, mut rx) = mpsc::channel(2);
        decode(upload(&wav), 2, tx).await.unwrap();
        for _ in 0..2 {
            assert_eq!(rx.recv().await.unwrap().len(), SAMPLE_RATE as usize);
        }
        let (tx, _rx) = mpsc::channel(2);
        assert!(matches!(
            decode(upload(&wav), 1, tx).await,
            Err(DecodeError::TooLong)
        ));
    }
}
