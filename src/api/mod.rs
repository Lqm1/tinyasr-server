mod error;
mod form;
mod response;
#[cfg(test)]
mod tests;

use std::{sync::Arc, time::Duration};

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Multipart, Path, Request, State, multipart::MultipartRejection},
    http::{StatusCode, header},
    middleware::{self, Next},
    response::Response,
    routing::{get, post},
};
use serde_json::{Value, json};
use subtle::ConstantTimeEq;
use tokio::{
    sync::{Semaphore, mpsc},
    task,
    time::timeout,
};

use self::{error::ApiError, form::Upload};
use crate::{audio, config::Config, inference::Engine};

const MODELS: [&str; 2] = ["tinyasr", "whisper-1"];

struct AppState {
    engine: Engine,
    slots: Arc<Semaphore>,
    max_upload_bytes: usize,
    max_audio_seconds: u32,
}

pub fn router(config: Config) -> anyhow::Result<Router> {
    config.validate()?;
    let max_upload_bytes = config.max_upload_bytes();
    let state = Arc::new(AppState {
        engine: Engine::load(config.inference)?,
        slots: Arc::new(Semaphore::new(config.max_concurrent_requests.into())),
        max_upload_bytes,
        max_audio_seconds: config.max_audio_seconds,
    });
    let mut api = Router::new()
        .route("/models", get(list_models))
        .route("/models/{id}", get(get_model))
        .route("/audio/transcriptions", post(transcribe))
        .layer(DefaultBodyLimit::max(
            max_upload_bytes + form::FORM_OVERHEAD,
        ))
        .with_state(state);
    if let Some(key) = config.api_key {
        api = api.route_layer(middleware::from_fn_with_state(
            Arc::<str>::from(key),
            authenticate,
        ));
    }
    Ok(Router::new()
        .route("/health", get(async || Json(json!({"status": "ok"}))))
        .nest("/v1", api)
        .fallback(async || ApiError::new(StatusCode::NOT_FOUND, "not_found", "Unknown endpoint."))
        .method_not_allowed_fallback(async || {
            ApiError::new(
                StatusCode::METHOD_NOT_ALLOWED,
                "method_not_allowed",
                "Unsupported method.",
            )
        }))
}

async fn authenticate(
    State(key): State<Arc<str>>,
    request: Request,
    next: Next,
) -> Result<Response, ApiError> {
    let authorized = request
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split_once(' '))
        .is_some_and(|(scheme, token)| {
            scheme.eq_ignore_ascii_case("bearer")
                && bool::from(token.as_bytes().ct_eq(key.as_bytes()))
        });
    if !authorized {
        return Err(ApiError::new(
            StatusCode::UNAUTHORIZED,
            "invalid_api_key",
            "Missing or incorrect API key.",
        ));
    }
    Ok(next.run(request).await)
}

fn model(id: &str) -> Value {
    // Creation time of the pinned upstream revision.
    json!({ "id": id, "object": "model", "created": 1798022601, "owned_by": "local" })
}

async fn list_models() -> Json<Value> {
    Json(json!({ "object": "list", "data": MODELS.map(model) }))
}

async fn get_model(Path(id): Path<String>) -> Result<Json<Value>, ApiError> {
    if !MODELS.contains(&id.as_str()) {
        return Err(ApiError::model_not_found());
    }
    Ok(Json(model(&id)))
}

async fn transcribe(
    State(state): State<Arc<AppState>>,
    body: Result<Multipart, MultipartRejection>,
) -> Result<Response, ApiError> {
    let body = body.map_err(|_| {
        ApiError::new(
            StatusCode::BAD_REQUEST,
            "invalid_multipart",
            "Expected multipart/form-data with a boundary.",
        )
    })?;
    let permit = state.slots.clone().try_acquire_owned().map_err(|_| {
        ApiError::new(
            StatusCode::TOO_MANY_REQUESTS,
            "server_busy",
            "All transcription slots are in use. Try again shortly.",
        )
    })?;
    let upload = timeout(
        Duration::from_secs(120),
        Upload::parse(body, state.max_upload_bytes),
    )
    .await
    .map_err(|_| {
        ApiError::new(
            StatusCode::REQUEST_TIMEOUT,
            "upload_timeout",
            "Audio upload timed out.",
        )
    })??;

    // Backpressure keeps the decoded audio in memory bounded. The blocking task
    // owns the permit so a disconnected client cannot free an active slot early.
    let (sender, mut receiver) = mpsc::channel(2);
    let decode = audio::decode(upload.file, state.max_audio_seconds, sender);
    let worker = task::spawn_blocking(move || {
        let _permit = permit;
        let chunks = std::iter::from_fn(|| receiver.blocking_recv());
        state.engine.transcribe(
            chunks,
            upload.language.as_deref(),
            &upload.prompt,
            &upload.keywords,
        )
    });
    let (decoded, result) = tokio::join!(decode, worker);
    decoded?;
    let transcript = result.map_err(ApiError::internal)??;
    Ok(upload.format.render(transcript))
}
