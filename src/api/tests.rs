use axum::{
    body::{Body, to_bytes},
    extract::FromRequest,
    http::Method,
    response::IntoResponse,
};
use tower::ServiceExt;

use super::{response::Format, *};

async fn json_body(response: Response) -> Value {
    let bytes = to_bytes(response.into_body(), 64 * 1024).await.unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test]
async fn bearer_authentication_returns_an_openai_error_before_reading_the_body() {
    let app = Router::new()
        .route("/models", get(list_models))
        .route_layer(middleware::from_fn_with_state(
            Arc::<str>::from("secret"),
            authenticate,
        ));
    for auth in ["", "Basic secret", "Bearer wrong", "Bearer secret-suffix"] {
        let request = Request::get("/models")
            .header(header::AUTHORIZATION, auth)
            .body(Body::empty())
            .unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(response.headers()[header::WWW_AUTHENTICATE], "Bearer");
        assert_eq!(
            json_body(response).await["error"]["code"],
            "invalid_api_key"
        );
    }
    let request = Request::get("/models")
        .header(header::AUTHORIZATION, "bearer secret")
        .body(Body::empty())
        .unwrap();
    let response = app.oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(json_body(response).await["data"][0]["id"], "tinyasr");
}

async fn parse(fields: &[(&str, &str)]) -> Result<Upload, ApiError> {
    let mut body = String::new();
    for (name, value) in fields {
        body.push_str(&format!(
            "--test\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
        ));
    }
    body.push_str("--test--\r\n");
    let request = Request::builder()
        .method(Method::POST)
        .header(header::CONTENT_TYPE, "multipart/form-data; boundary=test")
        .body(Body::from(body))
        .unwrap();
    Upload::parse(Multipart::from_request(request, &()).await.unwrap(), 4).await
}

#[tokio::test]
async fn accepts_both_sdk_timestamp_fields_and_keeps_the_file_seekable() {
    use std::io::Read;
    let mut request = parse(&[
        ("file", "data"),
        ("model", "whisper-1"),
        ("response_format", "verbose_json"),
        ("timestamp_granularities[]", "segment"),
        ("timestamp_granularities[]", "word"),
        ("temperature", "0.0"),
        ("language", "ja"),
    ])
    .await
    .unwrap();
    assert!(matches!(
        request.format,
        Format::Verbose {
            words: true,
            segments: true
        }
    ));
    assert_eq!(request.language.as_deref(), Some("ja"));
    let mut contents = String::new();
    request.file.read_to_string(&mut contents).unwrap();
    assert_eq!(contents, "data");
}

#[tokio::test]
async fn rejects_missing_duplicate_excessive_or_unsupported_fields() {
    for (fields, status) in [
        (vec![("file", "data")], 400),
        (vec![("model", "tinyasr")], 400),
        (vec![("model", "other"), ("file", "data")], 404),
        (vec![("model", "tinyasr"), ("file", "")], 400),
        (vec![("model", "tinyasr"), ("file", "12345")], 413),
        (
            vec![("model", "tinyasr"), ("file", "a"), ("file", "b")],
            400,
        ),
        (
            vec![("model", "tinyasr"), ("file", "a"), ("stream", "true")],
            400,
        ),
        (
            vec![("model", "tinyasr"), ("file", "a"), ("temperature", "0.5")],
            400,
        ),
        (
            vec![
                ("model", "tinyasr"),
                ("file", "a"),
                ("timestamp_granularities[]", "word"),
            ],
            400,
        ),
    ] {
        let error = parse(&fields)
            .await
            .err()
            .expect("invalid form")
            .into_response();
        assert_eq!(error.status().as_u16(), status, "{fields:?}");
        assert!(json_body(error).await["error"]["message"].is_string());
    }
}
