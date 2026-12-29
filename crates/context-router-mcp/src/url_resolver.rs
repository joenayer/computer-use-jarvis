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
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::time::Duration;

const NAV_PREFIX_WORDS: &[&[&str]] = &[
    &["navigate", "to"],
    &["browse", "to"],
    &["go", "to"],
    &["visit"],
    &["open"],
];

fn strip_nav_prefix(raw: &str) -> Option<&str> {
    for words in NAV_PREFIX_WORDS {
        let mut rest = raw.trim_start();
        let mut matched = true;
        for (idx, word) in words.iter().enumerate() {
            if idx > 0 {
                let trimmed = rest.trim_start();
                if trimmed.len() == rest.len() {
                    matched = false;
                    break;
                }
                rest = trimmed;
            }
            if rest.len() < word.len()
                || !rest.is_char_boundary(word.len())
                || !rest[..word.len()].eq_ignore_ascii_case(word)
            {
                matched = false;
                break;
            }
            rest = &rest[word.len()..];
            if !rest.chars().next().is_some_and(char::is_whitespace) {
                matched = false;
                break;
            }
        }
        if matched {
            let target = rest.trim();
            if !target.is_empty() {
                return Some(target);
            }
        }
    }
    None
}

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
    let o = v4.octets();
    let is_this_network = o[0] == 0;
    let is_ietf_protocol = o[0] == 192 && o[1] == 0 && o[2] == 0;
    let is_benchmarking = o[0] == 198 && (o[1] == 18 || o[1] == 19);
    let is_reserved_future = o[0] >= 240;
    v4.is_unspecified()
        || is_this_network
        || v4.is_private()
        || v4.is_link_local()
        || v4.is_broadcast()
        || v4.is_multicast()
        || v4.is_documentation()
        || is_cgnat_v4(v4)
        || is_ietf_protocol
        || is_benchmarking
        || is_reserved_future
}

fn is_forbidden_v6(v6: Ipv6Addr, allow_loopback: bool) -> bool {
    if !allow_loopback && v6.is_loopback() {
        return true;
    }
    let segs = v6.segments();
    let is_link_local = (segs[0] & 0xffc0) == 0xfe80;
    let is_site_local = (segs[0] & 0xffc0) == 0xfec0;
    let is_ula = (segs[0] & 0xfe00) == 0xfc00;
    let is_nat64_well_known = segs[0] == 0x0064 && segs[1] == 0xff9b && segs[2..6] == [0; 4];
    let is_nat64_local = segs[0] == 0x0064 && segs[1] == 0xff9b && segs[2] == 0x0001;
    let is_6to4 = segs[0] == 0x2002;
    let is_teredo = segs[0] == 0x2001 && segs[1] == 0x0000;
    let is_doc = segs[0] == 0x2001 && segs[1] == 0x0db8;
    let is_ipv4_compat = segs[..6] == [0; 6] && !v6.is_loopback();
    if v6.is_unspecified()
        || v6.is_multicast()
        || is_link_local
        || is_site_local
        || is_ula
        || is_nat64_well_known
        || is_nat64_local
        || is_6to4
        || is_teredo
        || is_doc
        || is_ipv4_compat
    {
        return true;
    }
    if let Some(mapped_v4) = v6.to_ipv4_mapped() {
        return is_forbidden_v4(mapped_v4, false);
    }
    false
}

/// Returns `true` if `ip` belongs to a forbidden SSRF/internal range
/// (RFC 1918, CGNAT `100.64.0.0/10`, link-local, unspecified, broadcast,
/// multicast, IPv6 ULA `fc00::/7`, NAT64 `64:ff9b::/96`, IPv4-compat,
/// IPv4-mapped private/loopback, and loopback when `allow_loopback` is `false`).
#[must_use]
pub fn is_forbidden_ip_addr(ip: IpAddr, allow_loopback: bool) -> bool {
    match ip {
        IpAddr::V4(v4) => is_forbidden_v4(v4, allow_loopback),
        IpAddr::V6(v6) => is_forbidden_v6(v6, allow_loopback),
    }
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
        return is_forbidden_v6(v6, true);
    }
    false
}

/// Parsed and validated MCP endpoint URL ready for DNS resolution and IP pinning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedEndpoint {
    pub url: String,
    pub scheme: String,
    pub host: String,
    pub port: u16,
    pub is_loopback: bool,
}

/// MCP endpoint paired with DNS-validated, connect-time pinned socket addresses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinnedEndpoint {
    pub endpoint: ValidatedEndpoint,
    pub pinned_addrs: Vec<SocketAddr>,
}

/// Validate an MCP endpoint URL (`https://` or loopback `http://`) and extract
/// normalized scheme, host, port, and loopback status for DNS pinning.
pub fn validate_mcp_endpoint_url(url: &str) -> Result<ValidatedEndpoint, UrlResolveError> {
    let safe_url = validate_safe_url(url)?;
    let (scheme_raw, rest) = safe_url
        .split_once(':')
        .ok_or_else(|| UrlResolveError::InvalidUrl("missing URL scheme".to_string()))?;
    let scheme = scheme_raw.to_ascii_lowercase();
    let after_slashes = rest
        .strip_prefix("//")
        .ok_or_else(|| UrlResolveError::InvalidUrl("malformed URL authority".to_string()))?;
    let authority = extract_authority(after_slashes);
    let (host, port_opt) = parse_authority(authority)?;
    let default_port = if scheme == "https" { 443 } else { 80 };
    let port = port_opt.unwrap_or(default_port);
    let is_loopback = is_exact_loopback_host(host);
    let host = host.to_ascii_lowercase();
    Ok(ValidatedEndpoint {
        url: safe_url,
        scheme,
        host,
        port,
        is_loopback,
    })
}

/// Validate every resolved DNS address for `endpoint` and return pinned
/// [`SocketAddr`] entries normalized to `endpoint.port`.
///
/// Fails closed if `resolved` is empty or if ANY resolved address violates the
/// endpoint's loopback or public-only IP policy (blocking DNS rebinding).
pub fn filter_and_pin_addrs(
    endpoint: &ValidatedEndpoint,
    resolved: &[SocketAddr],
) -> Result<Vec<SocketAddr>, UrlResolveError> {
    if resolved.is_empty() {
        return Err(UrlResolveError::InvalidUrl(format!(
            "DNS resolution returned no addresses for `{}`",
            endpoint.host
        )));
    }

    let mut pinned = Vec::with_capacity(resolved.len());
    for addr in resolved {
        let ip = addr.ip();
        if endpoint.is_loopback {
            let strict_loopback = match ip {
                IpAddr::V4(v4) => v4.is_loopback(),
                IpAddr::V6(v6) => v6.is_loopback(),
            };
            if !strict_loopback {
                return Err(UrlResolveError::InvalidUrl(format!(
                    "loopback endpoint `{}` resolved to non-loopback IP `{ip}`",
                    endpoint.host
                )));
            }
        } else if is_forbidden_ip_addr(ip, false) {
            return Err(UrlResolveError::InvalidUrl(format!(
                "endpoint `{}` resolved to forbidden IP `{ip}`",
                endpoint.host
            )));
        }

        let normalized = SocketAddr::new(ip, endpoint.port);
        if !pinned.contains(&normalized) {
            pinned.push(normalized);
        }
    }

    Ok(pinned)
}

/// Validate an MCP endpoint URL, resolve its host via DNS (with a default 5s timeout),
/// and pin validated IPs at connect time to prevent DNS-rebinding SSRF.
pub async fn resolve_and_pin_endpoint(url: &str) -> Result<PinnedEndpoint, UrlResolveError> {
    resolve_and_pin_endpoint_with_timeout(url, Duration::from_secs(5)).await
}

/// Validate an MCP endpoint URL, resolve its host via DNS within `dns_timeout`,
/// and pin validated IPs at connect time to prevent DNS-rebinding SSRF.
pub async fn resolve_and_pin_endpoint_with_timeout(
    url: &str,
    dns_timeout: Duration,
) -> Result<PinnedEndpoint, UrlResolveError> {
    let endpoint = validate_mcp_endpoint_url(url)?;
    let resolved: Vec<SocketAddr> = if let Ok(ip) = endpoint.host.parse::<IpAddr>() {
        vec![SocketAddr::new(ip, endpoint.port)]
    } else {
        let lookup = tokio::net::lookup_host((endpoint.host.as_str(), endpoint.port));
        tokio::time::timeout(dns_timeout, lookup)
            .await
            .map_err(|_| {
                UrlResolveError::InvalidUrl(format!("DNS lookup timed out for `{}`", endpoint.host))
            })?
            .map_err(|e| {
                UrlResolveError::InvalidUrl(format!(
                    "DNS lookup failed for `{}`: {e}",
                    endpoint.host
                ))
            })?
            .collect()
    };

    let pinned_addrs = filter_and_pin_addrs(&endpoint, &resolved)?;
    Ok(PinnedEndpoint {
        endpoint,
        pinned_addrs,
    })
}

/// Validate that a URL uses an allowed scheme (`https://` or loopback `http://`)
/// and passes strict authority, port, userinfo, backslash, and punycode checks.
pub fn validate_safe_url(url: &str) -> Result<String, UrlResolveError> {
    if url.chars().any(|c| {
        c.is_control()
            || c.is_whitespace()
            || c == '\\'
            || crate::l2_stream::is_invisible_tag_char(c)
    }) {
        return Err(UrlResolveError::InvalidUrl(
            "URL contains whitespace, backslash, control, or invisible characters".to_string(),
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
    if candidate.contains("://")
        || candidate.chars().any(|c| {
            c.is_whitespace() || c.is_control() || crate::l2_stream::is_invisible_tag_char(c)
        })
    {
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
        || candidate.chars().any(|c| {
            c.is_whitespace()
                || c.is_control()
                || c == '\\'
                || crate::l2_stream::is_invisible_tag_char(c)
        })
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

fn is_ipv6_with_optional_zone(candidate: &str) -> bool {
    match candidate.split_once('%') {
        Some((addr, zone)) => {
            addr.parse::<Ipv6Addr>().is_ok() && !zone.chars().any(char::is_whitespace)
        }
        None => candidate.parse::<Ipv6Addr>().is_ok(),
    }
}

fn extract_host_candidate(token: &str) -> &str {
    let authority = extract_authority(token);
    if let Some(after_open) = authority.strip_prefix('[') {
        return after_open.split(']').next().unwrap_or(after_open);
    }
    if is_ipv6_with_optional_zone(authority) {
        return authority;
    }
    authority.split(':').next().unwrap_or(authority)
}

fn starts_with_bracketed_ipv6(token: &str) -> bool {
    token
        .strip_prefix('[')
        .and_then(|rest| rest.split_once(']'))
        .is_some_and(|(inner, _)| is_ipv6_with_optional_zone(inner))
}

fn strip_token_wrappers(raw_token: &str) -> &str {
    let mut token = raw_token.trim();
    loop {
        let mut next = token
            .trim_start_matches(['"', '\'', '(', '<', '`', '{'])
            .trim_end_matches(['"', '\'', ')', '>', '`', '}', ',', ';', '.', '!', '?']);
        if !starts_with_bracketed_ipv6(next) {
            next = next.strip_prefix('[').unwrap_or(next);
            next = next.strip_suffix(']').unwrap_or(next);
        }
        if next.len() == token.len() {
            break;
        }
        token = next;
    }
    token
}

fn validate_compound_url_token(
    raw_token: &str,
    is_nav_position: bool,
) -> Result<(), UrlResolveError> {
    let token = strip_token_wrappers(raw_token);
    if token.is_empty() {
        return Ok(());
    }
    let lower = token.to_ascii_lowercase();
    if FORBIDDEN_SCHEME_PREFIXES
        .iter()
        .any(|prefix| lower.starts_with(prefix))
    {
        let scheme = lower.split(':').next().unwrap_or("unknown");
        return Err(UrlResolveError::ForbiddenScheme(scheme.to_string()));
    }
    if token.contains("://") {
        validate_safe_url(token)?;
        return Ok(());
    }
    let host = extract_host_candidate(token);
    if is_exact_loopback_host(host) {
        validate_safe_url(&format!("http://{token}"))?;
        return Ok(());
    }
    if host.parse::<Ipv4Addr>().is_ok() || is_ipv6_with_optional_zone(host) {
        validate_safe_url(&format!("https://{token}"))?;
        return Ok(());
    }
    if looks_like_bare_domain_candidate(token)
        || (is_nav_position && (token.contains('@') || token.contains('\\')))
    {
        validate_safe_url(&format!("https://{token}"))?;
    }
    Ok(())
}

fn validate_compound_target_tokens(target: &str) -> Result<(), UrlResolveError> {
    let tokens: Vec<&str> = target.split_whitespace().collect();
    for (idx, token) in tokens.iter().enumerate() {
        let prev = idx.checked_sub(1).map(|i| {
            tokens[i]
                .trim_end_matches([',', ';', '.', '!', '?'])
                .to_ascii_lowercase()
        });
        let prev2 = idx.checked_sub(2).map(|i| {
            tokens[i]
                .trim_end_matches([',', ';', '.', '!', '?'])
                .to_ascii_lowercase()
        });
        let is_nav_position = idx == 0
            || matches!(prev.as_deref(), Some("open" | "visit"))
            || (prev.as_deref() == Some("to")
                && matches!(prev2.as_deref(), Some("go" | "navigate" | "browse")));
        validate_compound_url_token(token, is_nav_position)?;
    }
    Ok(())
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
    let stripped = crate::streaming::strip_voice_lead_in(utterance);
    let trimmed = stripped
        .trim()
        .trim_end_matches(['.', '!', '?', ',', ';'])
        .trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let Some(target) = strip_nav_prefix(trimmed) else {
        return Ok(None);
    };

    let target_lower = target.to_ascii_lowercase();
    let alias_key = target
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();

    // 1. Custom aliases take precedence (validated through the same strict URL guard).
    if let Some(map) = custom_aliases {
        let mapped = map.get(&alias_key).or_else(|| {
            map.iter().find_map(|(k, v)| {
                let norm_k = k
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .to_ascii_lowercase();
                (norm_k == alias_key).then_some(v)
            })
        });
        if let Some(mapped) = mapped {
            let safe = validate_safe_url(mapped)?;
            return Ok(Some(McpToolCall::new(
                "browser_act",
                json!({ "action": "navigate", "url": safe }),
            )));
        }
    }

    // 2. Built-in public site aliases.
    for (alias, url) in BUILTIN_ALIASES {
        if alias_key == *alias {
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

    // 3b. Multi-step compound voice commands (e.g. `"go to https://github.com and click Issues"`)
    //     defer to L3 (`Ok(None)`) instead of failing closed as whitespace-in-URL, while still
    //     validating every URL/scheme/IP/loopback token fail-closed across all clauses so unsafe
    //     schemes, disallowed IPs, userinfo, backslashes, and blocked debug ports are rejected.
    if crate::grounding::looks_like_unquoted_compound_step(target) {
        validate_compound_target_tokens(target)?;
        return Ok(None);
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
