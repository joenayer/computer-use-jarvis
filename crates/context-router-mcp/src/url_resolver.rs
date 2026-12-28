//! Zero-LLM local URL resolver (`<5ms`, 0 LLM tokens).
//!
//! Resolves voice navigation utterances (`"go to github"`, `"open docs.rs/rmcp"`,
//! `"visit localhost:3000/health"`) directly into `browser_act(navigate)` calls
//! while strictly validating URL authority, rejecting userinfo/backslash/homograph
//! tricks, and blocking dangerous schemes (`javascript:`, `data:`, `file:`,
//! non-loopback `http:`, etc.).

use crate::McpToolCall;
use serde_json::json;
use std::collections::HashMap;
use std::fmt;
use std::net::{Ipv4Addr, Ipv6Addr};

const NAV_PREFIXES: &[&str] = &["navigate to ", "browse to ", "go to ", "visit ", "open "];

const FORBIDDEN_SCHEME_PREFIXES: &[&str] = &[
    "javascript:",
    "data:",
    "file:",
    "vbscript:",
    "blob:",
    "about:",
    "mailto:",
    "tel:",
];

/// Common local file extensions that must NOT be misclassified as bare web domains
/// when preceded by `"open "` (e.g. `"open settings.json"` or `"open readme.md"`).
const NON_DOMAIN_FILE_EXTENSIONS: &[&str] = &[
    "json", "md", "txt", "rs", "toml", "yaml", "yml", "ts", "tsx", "js", "jsx", "py", "csv", "pdf",
    "png", "jpg", "jpeg", "gif", "svg", "html", "htm", "css", "xml", "log", "sh", "env", "lock",
    "cfg", "ini", "conf", "sql", "zip", "tar", "gz",
];

/// Browser/Node debug ports blocked from voice-driven loopback navigation.
const BLOCKED_LOOPBACK_PORTS: &[u16] = &[9222, 9229];

const BUILTIN_ALIASES: &[(&str, &str)] = &[
    ("github", "https://github.com"),
    ("gmail", "https://mail.google.com"),
    ("calendar", "https://calendar.google.com"),
    ("google calendar", "https://calendar.google.com"),
    ("drive", "https://drive.google.com"),
    ("google drive", "https://drive.google.com"),
    ("docs", "https://docs.google.com"),
    ("google docs", "https://docs.google.com"),
    ("sheets", "https://sheets.google.com"),
    ("google sheets", "https://sheets.google.com"),
    ("youtube", "https://www.youtube.com"),
    ("reddit", "https://www.reddit.com"),
    ("wikipedia", "https://www.wikipedia.org"),
    ("hacker news", "https://news.ycombinator.com"),
    ("hn", "https://news.ycombinator.com"),
    ("linkedin", "https://www.linkedin.com"),
    ("twitter", "https://x.com"),
    ("x", "https://x.com"),
];

/// Error returned when a navigation target violates fail-closed URL safety rules.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UrlResolveError {
    ForbiddenScheme(String),
    InvalidUrl(String),
}

impl fmt::Display for UrlResolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ForbiddenScheme(scheme) => write!(f, "forbidden URL scheme: `{scheme}`"),
            Self::InvalidUrl(reason) => write!(f, "invalid URL target: {reason}"),
        }
    }
}

impl std::error::Error for UrlResolveError {}

/// Parse a URL authority (`host` or `host:port` or `[ipv6]` or `[ipv6]:port`),
/// strictly rejecting userinfo (`@`), backslashes, empty hosts, and invalid ports.
fn parse_authority(authority: &str) -> Result<(&str, Option<u16>), UrlResolveError> {
    if authority.is_empty() {
        return Err(UrlResolveError::InvalidUrl(
            "empty URL authority".to_string(),
        ));
    }
    if authority.contains('@') {
        return Err(UrlResolveError::InvalidUrl(
            "URL userinfo (`@`) is forbidden".to_string(),
        ));
    }

    if let Some(after_open) = authority.strip_prefix('[') {
        let Some((ipv6_str, rest)) = after_open.split_once(']') else {
            return Err(UrlResolveError::InvalidUrl(
                "unterminated IPv6 host bracket".to_string(),
            ));
        };
        if ipv6_str.parse::<Ipv6Addr>().is_err() {
            return Err(UrlResolveError::InvalidUrl(
                "invalid IPv6 literal in URL host".to_string(),
            ));
        }
        let port = if rest.is_empty() {
            None
        } else if let Some(port_str) = rest.strip_prefix(':') {
            Some(parse_port(port_str)?)
        } else {
            return Err(UrlResolveError::InvalidUrl(
                "unexpected characters after IPv6 host".to_string(),
            ));
        };
        return Ok((ipv6_str, port));
    }

    if let Some((host, port_str)) = authority.split_once(':') {
        if host.is_empty() || port_str.contains(':') {
            return Err(UrlResolveError::InvalidUrl(
                "malformed host:port authority".to_string(),
            ));
        }
        let port = parse_port(port_str)?;
        Ok((host, Some(port)))
    } else {
        Ok((authority, None))
    }
}

fn parse_port(port_str: &str) -> Result<u16, UrlResolveError> {
    if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(UrlResolveError::InvalidUrl(format!(
            "non-numeric URL port `{port_str}`"
        )));
    }
    let port = port_str
        .parse::<u16>()
        .map_err(|_| UrlResolveError::InvalidUrl(format!("out-of-range URL port `{port_str}`")))?;
    if port == 0 {
        return Err(UrlResolveError::InvalidUrl(
            "port 0 is not allowed".to_string(),
        ));
    }
    Ok(port)
}

fn is_exact_loopback_host(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    if let Ok(v4) = host.parse::<Ipv4Addr>() {
        return v4.is_loopback();
    }
    if let Ok(v6) = host.parse::<Ipv6Addr>() {
        return v6.is_loopback();
    }
    false
}

fn is_valid_domain_host(host: &str) -> bool {
    if host.is_empty() || host.len() > 253 {
        return false;
    }
    let labels: Vec<&str> = host.split('.').collect();
    if labels.len() < 2 {
        return false;
    }
    let valid_labels = labels.iter().all(|l| {
        let lower = l.to_ascii_lowercase();
        !l.is_empty()
            && l.len() <= 63
            && !l.starts_with('-')
            && !l.ends_with('-')
            && !lower.starts_with("xn--")
            && l.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')
    });
    let tld = labels.last().copied().unwrap_or("");
    valid_labels && tld.len() >= 2 && tld.chars().all(|c| c.is_ascii_alphabetic())
}

fn extract_authority(after_slashes: &str) -> &str {
    let end = after_slashes
        .find(['/', '?', '#'])
        .unwrap_or(after_slashes.len());
    &after_slashes[..end]
}

fn is_cgnat_v4(v4: Ipv4Addr) -> bool {
    let o = v4.octets();
    o[0] == 100 && (64..=127).contains(&o[1])
}

fn is_forbidden_v4(v4: Ipv4Addr, allow_loopback: bool) -> bool {
    if !allow_loopback && v4.is_loopback() {
        return true;
    }
    v4.is_unspecified()
        || v4.is_private()
        || v4.is_link_local()
        || v4.is_broadcast()
        || v4.is_multicast()
        || is_cgnat_v4(v4)
}

fn is_forbidden_ip_host(host: &str) -> bool {
    let trimmed = host
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(host);
    if trimmed.contains('%') {
        return true;
    }
    if let Ok(v4) = trimmed.parse::<Ipv4Addr>() {
        return is_forbidden_v4(v4, true);
    }
    if let Ok(v6) = trimmed.parse::<Ipv6Addr>() {
        let segs = v6.segments();
        let is_link_local = (segs[0] & 0xffc0) == 0xfe80;
        let is_ula = (segs[0] & 0xfe00) == 0xfc00;
        let is_nat64 = segs[0] == 0x0064 && segs[1] == 0xff9b && segs[2..6] == [0; 4];
        let is_ipv4_compat = segs[..6] == [0; 6] && !v6.is_loopback();
        if v6.is_unspecified()
            || v6.is_multicast()
            || is_link_local
            || is_ula
            || is_nat64
            || is_ipv4_compat
        {
            return true;
        }
        if let Some(mapped_v4) = v6.to_ipv4_mapped() {
            return is_forbidden_v4(mapped_v4, false);
        }
    }
    false
}

/// Validate that a URL uses an allowed scheme (`https://` or loopback `http://`)
/// and passes strict authority, port, userinfo, backslash, and punycode checks.
pub fn validate_safe_url(url: &str) -> Result<String, UrlResolveError> {
    if url
        .chars()
        .any(|c| c.is_control() || c.is_whitespace() || c == '\\')
    {
        return Err(UrlResolveError::InvalidUrl(
            "URL contains whitespace, backslash, or control characters".to_string(),
        ));
    }

    let Some((scheme, rest)) = url.split_once(':') else {
        return Err(UrlResolveError::InvalidUrl(
            "missing URL scheme".to_string(),
        ));
    };

    let scheme_lower = scheme.to_ascii_lowercase();
    match scheme_lower.as_str() {
        "https" => {
            let Some(after_slashes) = rest.strip_prefix("//") else {
                return Err(UrlResolveError::InvalidUrl(
                    "malformed https URL".to_string(),
                ));
            };
            let authority = extract_authority(after_slashes);
            let (host, port) = parse_authority(authority)?;
            if is_forbidden_ip_host(host) {
                return Err(UrlResolveError::InvalidUrl(format!(
                    "disallowed IP literal host `{host}`"
                )));
            }
            if is_exact_loopback_host(host)
                && let Some(p) = port
                && BLOCKED_LOOPBACK_PORTS.contains(&p)
            {
                return Err(UrlResolveError::InvalidUrl(format!(
                    "loopback debug port `{p}` is blocked"
                )));
            }
            if !is_exact_loopback_host(host)
                && host.parse::<Ipv4Addr>().is_err()
                && host.parse::<Ipv6Addr>().is_err()
                && !is_valid_domain_host(host)
            {
                return Err(UrlResolveError::InvalidUrl(format!(
                    "invalid or disallowed https host `{host}`"
                )));
            }
            Ok(url.to_string())
        }
        "http" => {
            let Some(after_slashes) = rest.strip_prefix("//") else {
                return Err(UrlResolveError::InvalidUrl(
                    "malformed http URL".to_string(),
                ));
            };
            let authority = extract_authority(after_slashes);
            let (host, port) = parse_authority(authority)?;
            if is_forbidden_ip_host(host) {
                return Err(UrlResolveError::InvalidUrl(format!(
                    "disallowed IP literal host `{host}`"
                )));
            }
            if !is_exact_loopback_host(host) {
                return Err(UrlResolveError::ForbiddenScheme(
                    "http (non-loopback)".to_string(),
                ));
            }
            if let Some(p) = port
                && BLOCKED_LOOPBACK_PORTS.contains(&p)
            {
                return Err(UrlResolveError::InvalidUrl(format!(
                    "loopback debug port `{p}` is blocked"
                )));
            }
            Ok(url.to_string())
        }
        other => Err(UrlResolveError::ForbiddenScheme(other.to_string())),
    }
}

fn looks_like_bare_loopback(candidate: &str) -> bool {
    if candidate.contains("://") || candidate.chars().any(char::is_whitespace) {
        return false;
    }
    let authority = extract_authority(candidate);
    let Ok((host, _)) = parse_authority(authority) else {
        return false;
    };
    is_exact_loopback_host(host)
}

fn looks_like_bare_domain_candidate(candidate: &str) -> bool {
    if candidate.contains("://")
        || candidate
            .chars()
            .any(|c| c.is_whitespace() || c.is_control() || c == '\\')
    {
        return false;
    }
    let authority = extract_authority(candidate);
    if authority.contains('@') {
        return false;
    }
    let host = authority.split(':').next().unwrap_or("");
    if !is_valid_domain_host(host) {
        return false;
    }
    // Avoid misclassifying local filenames like `settings.json` or `readme.md`
    // when there is no path or port.
    let has_path_or_port =
        candidate.contains('/') || candidate.contains('?') || authority.contains(':');
    if !has_path_or_port {
        let tld = host.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
        if NON_DOMAIN_FILE_EXTENSIONS.contains(&tld.as_str()) {
            return false;
        }
    }
    true
}

/// Resolve a voice navigation utterance to a `browser_act(navigate)` [`McpToolCall`]
/// without calling an LLM.
///
/// - Returns `Ok(Some(call))` when the utterance resolves to a safe URL.
/// - Returns `Ok(None)` when the utterance is not a navigation command or known site/domain.
/// - Returns `Err(UrlResolveError)` when a dangerous scheme or malformed URL is detected.
pub fn resolve_voice_url(
    utterance: &str,
    custom_aliases: Option<&HashMap<String, String>>,
) -> Result<Option<McpToolCall>, UrlResolveError> {
    let trimmed = utterance.trim().trim_end_matches(['.', '!', '?']).trim();
    let lower = trimmed.to_ascii_lowercase();

    let mut target_raw: Option<&str> = None;
    for prefix in NAV_PREFIXES {
        if lower.starts_with(prefix) {
            target_raw = Some(trimmed[prefix.len()..].trim());
            break;
        }
    }
    let Some(target) = target_raw else {
        return Ok(None);
    };
    if target.is_empty() {
        return Ok(None);
    }

    let target_lower = target.to_ascii_lowercase();

    // 1. Custom aliases take precedence (validated through the same strict URL guard).
    if let Some(map) = custom_aliases
        && let Some(mapped) = map.get(&target_lower)
    {
        let safe = validate_safe_url(mapped)?;
        return Ok(Some(McpToolCall::new(
            "browser_act",
            json!({ "action": "navigate", "url": safe }),
        )));
    }

    // 2. Built-in public site aliases.
    for (alias, url) in BUILTIN_ALIASES {
        if target_lower == *alias {
            return Ok(Some(McpToolCall::new(
                "browser_act",
                json!({ "action": "navigate", "url": url }),
            )));
        }
    }

    // 3. Explicit dangerous non-hierarchical schemes (javascript:, data:, file:, etc.)
    //    MUST fail closed immediately even if followed by spaces.
    if FORBIDDEN_SCHEME_PREFIXES
        .iter()
        .any(|prefix| target_lower.starts_with(prefix))
    {
        let scheme = target_lower.split(':').next().unwrap_or("unknown");
        return Err(UrlResolveError::ForbiddenScheme(scheme.to_string()));
    }

    // 4. Explicit scheme with `://` (https://, http://, ftp://, etc.) -> strict validation.
    if target.contains("://") {
        let safe = validate_safe_url(target)?;
        return Ok(Some(McpToolCall::new(
            "browser_act",
            json!({ "action": "navigate", "url": safe }),
        )));
    }

    // 5. Bare loopback (`localhost:3000/health`, `127.0.0.1:8080`, `[::1]:8080`) -> http://
    if looks_like_bare_loopback(target) {
        let safe = validate_safe_url(&format!("http://{target}"))?;
        return Ok(Some(McpToolCall::new(
            "browser_act",
            json!({ "action": "navigate", "url": safe }),
        )));
    }

    // 6. Bare domain (e.g. `docs.rs/rmcp`, `example.com:8443`) -> https://
    //    Validates port strictly via `validate_safe_url` (rejecting `:99999` / `:abc`).
    if looks_like_bare_domain_candidate(target) {
        let safe = validate_safe_url(&format!("https://{target}"))?;
        return Ok(Some(McpToolCall::new(
            "browser_act",
            json!({ "action": "navigate", "url": safe }),
        )));
    }

    Ok(None)
}
