use jarvis_context_router_mcp::l2_live::{L2ClientConfig, L2LiveError};
use jarvis_context_router_mcp::l3_live::{L3ClientConfig, L3LiveError};
use jarvis_context_router_mcp::mcp_client::{McpError, RmcpConnectOptions, RmcpStreamableClient};
use jarvis_context_router_mcp::url_resolver::{UrlResolveError, resolve_voice_url};

#[tokio::test]
async fn mcp_client_bearer_validation_rejects_multibyte_utf8_without_panicking() {
    // 6 ASCII bytes + 2-byte UTF-8 'é' = 8 bytes total; byte index 7 is mid-char.
    for bad_token in [
        "aaaaaa\u{00E9}",
        "aaaaa\u{20AC}z",
        "bearer\u{00A0}secret",
        "\u{20AC}\u{20AC}\u{20AC}",
    ] {
        let opts = RmcpConnectOptions {
            auth_token: Some(bad_token.to_string()),
            ..RmcpConnectOptions::default()
        };
        let err =
            match RmcpStreamableClient::connect_with_options("http://127.0.0.1:9999/mcp", opts)
                .await
            {
                Err(err) => err,
                Ok(_) => panic!("non-ASCII auth token must return InvalidArguments, not succeed"),
            };
        match err {
            McpError::InvalidArguments(msg) => {
                assert!(
                    msg.contains("forbidden whitespace or control characters"),
                    "unexpected error message for `{bad_token}`: {msg}"
                );
            }
            other => panic!("expected InvalidArguments for `{bad_token}`, got {other:?}"),
        }
    }

    // ASCII `Bearer ` prefix must still be rejected with the dedicated prefix message.
    let opts = RmcpConnectOptions {
        auth_token: Some("BeArEr secret-token-123".to_string()),
        ..RmcpConnectOptions::default()
    };
    let err =
        match RmcpStreamableClient::connect_with_options("http://127.0.0.1:9999/mcp", opts).await {
            Err(err) => err,
            Ok(_) => panic!("Bearer prefix must be rejected"),
        };
    match err {
        McpError::InvalidArguments(msg) => {
            assert!(
                msg.contains("omit the `Bearer ` prefix"),
                "unexpected error message: {msg}"
            );
        }
        other => panic!("expected InvalidArguments for Bearer prefix, got {other:?}"),
    }
}

#[test]
fn live_l2_and_l3_api_key_validation_rejects_multibyte_utf8_without_panicking() {
    for bad_key in [
        "aaaaaa\u{00E9}",
        "aaaaa\u{20AC}z",
        "bearer\u{00A0}secret",
        "\u{20AC}\u{20AC}\u{20AC}",
    ] {
        let l2_err = L2ClientConfig::new("http://127.0.0.1:8080/v1/chat/completions", "test-l2")
            .expect("valid L2 base config")
            .with_api_key(bad_key)
            .expect_err("non-ASCII L2 API key must return InvalidConfig, not panic");
        match l2_err {
            L2LiveError::InvalidConfig(msg) => {
                assert!(
                    msg.contains("forbidden whitespace or control characters"),
                    "unexpected L2 error for `{bad_key}`: {msg}"
                );
            }
            other => panic!("expected L2 InvalidConfig for `{bad_key}`, got {other:?}"),
        }

        let l3_err = L3ClientConfig::new("http://127.0.0.1:8080/v1/chat/completions", "test-l3")
            .expect("valid L3 base config")
            .with_api_key(bad_key)
            .expect_err("non-ASCII L3 API key must return InvalidConfig, not panic");
        match l3_err {
            L3LiveError::InvalidConfig(msg) => {
                assert!(
                    msg.contains("forbidden whitespace or control characters"),
                    "unexpected L3 error for `{bad_key}`: {msg}"
                );
            }
            other => panic!("expected L3 InvalidConfig for `{bad_key}`, got {other:?}"),
        }
    }

    // Valid ASCII graphic keys still succeed; Bearer-prefixed keys still produce the prefix error.
    let l2_ok = L2ClientConfig::new("http://127.0.0.1:8080/v1/chat/completions", "test-l2")
        .expect("valid L2 base config")
        .with_api_key("  valid-ascii-key-123  ")
        .expect("valid ASCII L2 key must succeed");
    assert_eq!(l2_ok.api_key.as_deref(), Some("valid-ascii-key-123"));

    let l3_prefix = L3ClientConfig::new("http://127.0.0.1:8080/v1/chat/completions", "test-l3")
        .expect("valid L3 base config")
        .with_api_key("BEARER raw-secret")
        .expect_err("Bearer prefix must be rejected");
    assert!(matches!(
        l3_prefix,
        L3LiveError::InvalidConfig(msg) if msg.contains("omit the `Bearer ` prefix")
    ));
}

#[test]
fn url_resolver_rejects_zone_id_ports_malformed_zones_and_nested_unbalanced_brackets() {
    for dangerous in [
        "open [fe80::1%eth0]:8080 and check status",
        "open [fe80::1%25eth0]:8080 and check status",
        "open [fe80::1%] and check status",
        "open {fe80::1%} and check status",
        "open [fe80::1%a%b] and check status",
        "open ::1%eth0 and check status",
        "open [[[::1]:9222]] and check status",
        "open [[::1]:9222 and check status",
        "open [::1]:9222] and check status",
        "open [[[fe80::1]:8080]] and check status",
    ] {
        let err = resolve_voice_url(dangerous, None)
            .expect_err(&format!("expected error for `{dangerous}`"));
        assert!(
            matches!(err, UrlResolveError::InvalidUrl(_)),
            "expected InvalidUrl for `{dangerous}`, got {err:?}"
        );
    }

    // Legitimate bracketed IPv6 loopback on a non-debug port still resolves cleanly.
    let ok = resolve_voice_url("open [::1]:3000", None)
        .expect("valid loopback IPv6 with non-debug port must succeed")
        .expect("must resolve to browser_act navigate");
    assert_eq!(ok.tool, "browser_act");
    assert_eq!(ok.arguments["url"], "http://[::1]:3000");
}
