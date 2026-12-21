//! Embedded static file serving using rust-embed

use axum::{
    body::Body,
    http::{header, Response, StatusCode, Uri},
    response::IntoResponse,
};
use rust_embed::RustEmbed;
use std::borrow::Cow;

/// Embedded frontend assets
/// In development, files are read from disk
/// In release, files are embedded in the binary
#[derive(RustEmbed)]
#[folder = "../../frontend/dist"]
#[prefix = ""]
pub struct FrontendAssets;

/// Handler for serving static files
pub async fn static_handler(uri: Uri) -> impl IntoResponse {
    let path = uri.path().trim_start_matches('/');

    // Default to index.html for root
    let path = if path.is_empty() { "index.html" } else { path };

    serve_asset(path)
}

/// Serve a static asset by path
fn serve_asset(path: &str) -> Response<Body> {
    match FrontendAssets::get(path) {
        Some(content) => {
            let mime = mime_guess::from_path(path).first_or_octet_stream();

            let body = match content.data {
                Cow::Borrowed(bytes) => Body::from(bytes),
                Cow::Owned(bytes) => Body::from(bytes),
            };

            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, mime.as_ref())
                .header(header::CACHE_CONTROL, cache_control(path))
                .body(body)
                .unwrap()
        }
        None => {
            // SPA fallback: serve index.html for unknown routes
            // This allows client-side routing to work
            if !path.contains('.') {
                if let Some(content) = FrontendAssets::get("index.html") {
                    let body = match content.data {
                        Cow::Borrowed(bytes) => Body::from(bytes),
                        Cow::Owned(bytes) => Body::from(bytes),
                    };

                    return Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "text/html; charset=utf-8")
                        .header(header::CACHE_CONTROL, "no-cache")
                        .body(body)
                        .unwrap();
                }
            }

            // 404 for actual missing files
            Response::builder()
                .status(StatusCode::NOT_FOUND)
                .header(header::CONTENT_TYPE, "text/plain")
                .body(Body::from("Not Found"))
                .unwrap()
        }
    }
}

/// Determine cache control header based on file type
fn cache_control(path: &str) -> &'static str {
    if path.ends_with(".html") {
        // HTML files should not be cached aggressively
        "no-cache"
    } else if path.contains("assets/") || path.ends_with(".js") || path.ends_with(".css") {
        // Hashed assets can be cached indefinitely
        "public, max-age=31536000, immutable"
    } else if path.ends_with(".woff2") || path.ends_with(".woff") || path.ends_with(".ttf") {
        // Fonts can be cached for a long time
        "public, max-age=31536000"
    } else if path.ends_with(".png") || path.ends_with(".jpg") || path.ends_with(".svg") {
        // Images can be cached
        "public, max-age=86400"
    } else {
        // Default: short cache
        "public, max-age=3600"
    }
}

/// Check if frontend assets are available
pub fn has_frontend() -> bool {
    FrontendAssets::get("index.html").is_some()
}

/// List all embedded assets (for debugging)
pub fn list_assets() -> Vec<String> {
    FrontendAssets::iter().map(|s| s.to_string()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cache_control() {
        assert_eq!(cache_control("index.html"), "no-cache");
        assert_eq!(
            cache_control("assets/main.abc123.js"),
            "public, max-age=31536000, immutable"
        );
        assert_eq!(
            cache_control("main.css"),
            "public, max-age=31536000, immutable"
        );
        assert_eq!(cache_control("logo.png"), "public, max-age=86400");
    }
}
