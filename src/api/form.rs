use std::{collections::HashMap, fs::File};

use axum::extract::{Multipart, multipart::Field};
use tokio::io::{AsyncSeekExt, AsyncWriteExt};

use super::{MODELS, error::ApiError, response::Format};

pub const FORM_OVERHEAD: usize = 64 * 1024;

pub struct Upload {
    pub file: File,
    pub language: Option<String>,
    pub prompt: String,
    pub keywords: Vec<String>,
    pub format: Format,
}

impl Upload {
    pub async fn parse(mut body: Multipart, limit: usize) -> Result<Self, ApiError> {
        let mut file = None;
        let mut fields = HashMap::new();
        let mut keywords = Vec::new();
        let (mut words, mut segments) = (false, false);
        let mut remaining = FORM_OVERHEAD;
        while let Some(mut field) = body.next_field().await? {
            let name = field.name().unwrap_or_default().to_owned();
            if name == "file" {
                if file.is_some() {
                    return Err(ApiError::invalid("file", "Send exactly one file."));
                }
                file = Some(save_file(field, limit).await?);
                continue;
            }
            let mut data = Vec::new();
            while let Some(chunk) = field.chunk().await? {
                remaining = remaining
                    .checked_sub(chunk.len())
                    .ok_or_else(ApiError::too_large)?;
                data.extend_from_slice(&chunk);
            }
            let value = String::from_utf8(data)
                .map_err(|_| ApiError::invalid("form", "Form fields must be UTF-8."))?;
            match name.as_str() {
                "timestamp_granularities[]" | "timestamp_granularities" => match value.as_str() {
                    "word" => words = true,
                    "segment" => segments = true,
                    _ => {
                        return Err(ApiError::invalid(
                            "timestamp_granularities",
                            "Use word or segment.",
                        ));
                    }
                },
                "keywords[]" | "keywords" => {
                    if keywords.len() >= 64 || value.len() > 256 || value.trim().is_empty() {
                        return Err(ApiError::invalid(
                            "keywords",
                            "Use up to 64 keywords of 1–256 bytes each.",
                        ));
                    }
                    keywords.push(value);
                }
                "language" | "languages[]" | "model" | "prompt" | "temperature"
                | "response_format" | "stream" | "chunking_strategy" => {
                    let key = if name == "languages[]" {
                        "language".to_owned()
                    } else {
                        name
                    };
                    if fields.insert(key, value).is_some() {
                        return Err(ApiError::invalid(
                            "form",
                            "Duplicate field. Specify at most one language.",
                        ));
                    }
                }
                _ => {
                    return Err(ApiError::invalid(
                        "form",
                        "Unsupported transcription field.",
                    ));
                }
            }
        }
        let model = fields
            .remove("model")
            .ok_or_else(|| ApiError::invalid("model", "Missing model."))?;
        if !MODELS.contains(&model.as_str()) {
            return Err(ApiError::model_not_found());
        }
        let file = file.ok_or_else(|| ApiError::invalid("file", "Missing audio file."))?;
        if fields
            .get("temperature")
            .is_some_and(|v| v.parse::<f32>() != Ok(0.0))
        {
            return Err(ApiError::invalid(
                "temperature",
                "TinyASR only supports temperature 0.",
            ));
        }
        if fields.get("stream").is_some_and(|v| v != "false") {
            return Err(ApiError::invalid(
                "stream",
                "Streaming responses are not supported.",
            ));
        }
        if fields.get("chunking_strategy").is_some_and(|v| v != "auto") {
            return Err(ApiError::invalid(
                "chunking_strategy",
                "TinyASR uses automatic segmentation.",
            ));
        }
        let prompt = fields.remove("prompt").unwrap_or_default();
        if !prompt.is_empty() && !keywords.is_empty() {
            return Err(ApiError::invalid(
                "prompt",
                "Choose either prompt or keywords.",
            ));
        }
        let format = match fields
            .get("response_format")
            .map(String::as_str)
            .unwrap_or("json")
        {
            "verbose_json" => Format::Verbose {
                words,
                segments: segments || !words,
            },
            _ if words || segments => {
                return Err(ApiError::invalid(
                    "timestamp_granularities",
                    "Timestamps require response_format=verbose_json.",
                ));
            }
            "json" => Format::Json,
            "text" => Format::Text,
            "srt" => Format::Srt,
            "vtt" => Format::Vtt,
            _ => {
                return Err(ApiError::invalid(
                    "response_format",
                    "Use json, verbose_json, text, srt or vtt.",
                ));
            }
        };
        Ok(Self {
            file,
            language: fields.remove("language"),
            prompt,
            keywords,
            format,
        })
    }
}

async fn save_file(mut field: Field<'_>, limit: usize) -> Result<File, ApiError> {
    let mut file = tokio::fs::File::from_std(tempfile::tempfile().map_err(ApiError::internal)?);
    let mut size = 0;
    while let Some(chunk) = field.chunk().await? {
        size += chunk.len();
        if size > limit {
            return Err(ApiError::too_large());
        }
        file.write_all(&chunk).await.map_err(ApiError::internal)?;
    }
    if size == 0 {
        return Err(ApiError::invalid("file", "The audio file is empty."));
    }
    file.flush().await.map_err(ApiError::internal)?;
    file.rewind().await.map_err(ApiError::internal)?;
    Ok(file.into_std().await)
}
