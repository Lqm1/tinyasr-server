use std::fmt::Display;

use axum::{
    Json,
    extract::multipart::MultipartError,
    http::{StatusCode, header},
    response::{IntoResponse, Response},
};
use serde_json::json;

use crate::{audio::DecodeError, inference::InferenceError};

#[derive(Debug)]
pub struct ApiError {
    status: StatusCode,
    code: &'static str,
    param: Option<&'static str>,
    message: &'static str,
}

impl ApiError {
    pub fn new(status: StatusCode, code: &'static str, message: &'static str) -> Self {
        Self {
            status,
            code,
            param: None,
            message,
        }
    }

    pub fn invalid(param: &'static str, message: &'static str) -> Self {
        Self {
            param: Some(param),
            ..Self::new(StatusCode::BAD_REQUEST, "invalid_value", message)
        }
    }

    pub fn model_not_found() -> Self {
        Self {
            param: Some("model"),
            ..Self::new(
                StatusCode::NOT_FOUND,
                "model_not_found",
                "Use model tinyasr or whisper-1.",
            )
        }
    }

    pub fn too_large() -> Self {
        Self::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "file_too_large",
            "The upload exceeds the configured size limit.",
        )
    }

    pub fn internal(error: impl Display) -> Self {
        eprintln!("Transcription failed: {error}");
        Self::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "Could not process the request.",
        )
    }
}

impl From<MultipartError> for ApiError {
    fn from(error: MultipartError) -> Self {
        if error.status() == StatusCode::PAYLOAD_TOO_LARGE {
            Self::too_large()
        } else {
            Self::new(
                StatusCode::BAD_REQUEST,
                "invalid_multipart",
                "Malformed multipart body.",
            )
        }
    }
}

impl From<DecodeError> for ApiError {
    fn from(error: DecodeError) -> Self {
        match error {
            DecodeError::InvalidAudio => Self::invalid("file", "Invalid or unsupported audio."),
            DecodeError::TooLong => Self::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                "audio_too_long",
                "Decoded audio exceeds the configured duration limit.",
            ),
            DecodeError::Io(e) => Self::internal(e),
        }
    }
}

impl From<InferenceError> for ApiError {
    fn from(error: InferenceError) -> Self {
        match error {
            InferenceError::UnsupportedLanguage => Self::invalid(
                "language",
                "This language or script is not supported by the installed TinyASR packs.",
            ),
            InferenceError::Model(e) => Self::internal(e),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let kind = match self.status {
            StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
            status if status.is_server_error() => "server_error",
            _ => "invalid_request_error",
        };
        let body = Json(json!({
            "error": { "message": self.message, "type": kind, "param": self.param, "code": self.code }
        }));
        let mut response = (self.status, body).into_response();
        if self.status == StatusCode::UNAUTHORIZED {
            response
                .headers_mut()
                .insert(header::WWW_AUTHENTICATE, "Bearer".parse().unwrap());
        } else if self.status == StatusCode::TOO_MANY_REQUESTS {
            response
                .headers_mut()
                .insert(header::RETRY_AFTER, "1".parse().unwrap());
        }
        response
    }
}
