//! Fail-closed CAPTCHA detection and human handoff state machine.
//!
//! When Cloudflare Turnstile, reCAPTCHA, hCaptcha, Arkose/FunCaptcha, DataDome,
//! PerimeterX, or a generic human-verification challenge appears, Jarvis pauses
//! automation immediately and refuses to resume until a non-empty fresh snapshot
//! confirms the challenge has been cleared by the user.

use serde::{Deserialize, Serialize};

/// Known human-verification / CAPTCHA challenge providers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CaptchaKind {
    CloudflareTurnstile,
    ReCaptcha,
    HCaptcha,
    ArkoseFunCaptcha,
    GenericHumanVerification,
}

/// Detected CAPTCHA challenge requiring human takeover.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaptchaChallenge {
    pub kind: CaptchaKind,
    pub indicator: String,
}

fn is_invisible_format_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{200B}'
            | '\u{200C}'
            | '\u{200D}'
            | '\u{200E}'
            | '\u{200F}'
            | '\u{FEFF}'
            | '\u{2060}'
            | '\u{00AD}'
            | '\u{034F}'
            | '\u{061C}'
            | '\u{180E}'
            | '\u{2061}'..='\u{2069}'
    )
}

fn normalize_captcha_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_ws = false;
    for ch in raw.chars() {
        if is_invisible_format_char(ch) {
            continue;
        }
        if ch.is_whitespace() {
            if !out.is_empty() && !prev_ws {
                out.push(' ');
                prev_ws = true;
            }
            continue;
        }
        prev_ws = false;
        match ch {
            '\u{2018}' | '\u{2019}' | '\u{02BC}' | '\u{2032}' | '\u{FF07}' => out.push('\''),
            _ => out.push(ch.to_ascii_lowercase()),
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn decode_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn normalize_captcha_url(page_url: Option<&str>) -> String {
    let raw = page_url.unwrap_or("");
    let cleaned: String = raw
        .chars()
        .filter(|&ch| !matches!(ch, '\t' | '\r' | '\n') && !is_invisible_format_char(ch))
        .collect();
    let trimmed = cleaned.trim();
    // Ignore query strings and fragments so benign search URLs do not false-positive.
    let head = trimmed
        .split_once(['?', '#'])
        .map_or(trimmed, |(before, _)| before);

    let bytes = head.as_bytes();
    let mut out = String::with_capacity(head.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (
                decode_hex_nibble(bytes[i + 1]),
                decode_hex_nibble(bytes[i + 2]),
            )
        {
            let decoded = (hi << 4) | lo;
            if (0x20..=0x7E).contains(&decoded) {
                out.push((decoded as char).to_ascii_lowercase());
                i += 3;
                continue;
            }
        }
        let ch = head[i..].chars().next().unwrap_or('\0');
        out.push(ch.to_ascii_lowercase());
        i += ch.len_utf8();
    }
    out
}

fn has_ascii_word(haystack: &str, word: &str) -> bool {
    haystack
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|token| token == word)
}

fn is_press_and_hold_challenge(snap_lower: &str) -> bool {
    if !snap_lower.contains("press and hold") && !snap_lower.contains("press & hold") {
        return false;
    }
    if snap_lower.contains("to record")
        || snap_lower.contains("to delete")
        || snap_lower.contains("power button")
        || snap_lower.contains("the power")
        || snap_lower.contains("to speak")
        || snap_lower.contains("to talk")
        || snap_lower.contains("to mute")
    {
        return false;
    }
    snap_lower.contains("human")
        || snap_lower.contains("robot")
        || has_ascii_word(snap_lower, "bot")
        || snap_lower.contains("verify")
        || snap_lower.contains("confirm")
        || snap_lower.contains("challenge")
        || snap_lower.contains("captcha")
        || snap_lower.contains("px-")
        || snap_lower.contains("perimeterx")
        || snap_lower.len() <= 48
}

/// Inspect a page URL and semantic snapshot for CAPTCHA or bot-challenge markers.
#[must_use]
pub fn detect_captcha(page_url: Option<&str>, snapshot: &str) -> Option<CaptchaChallenge> {
    let url_lower = normalize_captcha_url(page_url);
    let snap_lower = normalize_captcha_text(snapshot);

    // 1. Provider-specific Cloudflare Turnstile markers
    if url_lower.contains("challenges.cloudflare.com")
        || url_lower.contains("cdn-cgi/challenge-platform")
        || snap_lower.contains("challenges.cloudflare.com")
        || snap_lower.contains("cdn-cgi/challenge-platform")
        || snap_lower.contains("cloudflare turnstile")
        || snap_lower.contains("cf-challenge")
        || snap_lower.contains("cf-turnstile")
    {
        return Some(CaptchaChallenge {
            kind: CaptchaKind::CloudflareTurnstile,
            indicator: "Cloudflare Turnstile / human verification".to_string(),
        });
    }

    // 2. Provider-specific reCAPTCHA markers
    let passive_recaptcha_footer = snap_lower.contains("protected by recaptcha");
    if url_lower.contains("recaptcha.net")
        || url_lower.contains("/recaptcha")
        || snap_lower.contains("i'm not a robot")
        || snap_lower.contains("i am not a robot")
        || snap_lower.contains("g-recaptcha")
        || snap_lower.contains("recaptcha-checkbox")
        || snap_lower.contains("recaptcha/api2")
        || (snap_lower.contains("recaptcha") && !passive_recaptcha_footer)
    {
        return Some(CaptchaChallenge {
            kind: CaptchaKind::ReCaptcha,
            indicator: "reCAPTCHA challenge".to_string(),
        });
    }

    // 3. Provider-specific hCaptcha markers
    let passive_hcaptcha_footer = snap_lower.contains("protected by hcaptcha");
    if url_lower.contains("hcaptcha.com")
        || url_lower.contains("/hcaptcha")
        || url_lower.contains("/h-captcha")
        || snap_lower.contains("h-captcha")
        || snap_lower.contains("hcaptcha-box")
        || snap_lower.contains("hcaptcha.com")
        || (snap_lower.contains("hcaptcha") && !passive_hcaptcha_footer)
    {
        return Some(CaptchaChallenge {
            kind: CaptchaKind::HCaptcha,
            indicator: "hCaptcha challenge".to_string(),
        });
    }

    // 4. Provider-specific Arkose / FunCaptcha markers
    if url_lower.contains("arkoselabs")
        || url_lower.contains("funcaptcha")
        || snap_lower.contains("funcaptcha")
        || snap_lower.contains("arkoselabs")
        || snap_lower.contains("arkose labs")
        || snap_lower.contains("arkose-")
        || snap_lower.contains("arkose_")
    {
        return Some(CaptchaChallenge {
            kind: CaptchaKind::ArkoseFunCaptcha,
            indicator: "Arkose / FunCaptcha challenge".to_string(),
        });
    }

    // 5. Provider-specific DataDome / PerimeterX / GeeTest / active widget markers
    if url_lower.contains("captcha-delivery.com")
        || url_lower.contains("datadome")
        || url_lower.contains("perimeterx")
        || url_lower.contains("px-captcha")
        || url_lower.contains("geetest")
        || snap_lower.contains("datadome")
        || snap_lower.contains("perimeterx")
        || snap_lower.contains("px-captcha")
        || snap_lower.contains("geetest")
        || snap_lower.contains("data-sitekey=")
        || is_press_and_hold_challenge(&snap_lower)
    {
        return Some(CaptchaChallenge {
            kind: CaptchaKind::GenericHumanVerification,
            indicator: "human verification challenge".to_string(),
        });
    }

    // 6. Generic Cloudflare interstitial phrases (evaluated after specific providers)
    if snap_lower.contains("verify you are human")
        || snap_lower.contains("checking your browser")
        || (snap_lower.contains("just a moment")
            && (snap_lower.contains("enable javascript and cookies")
                || snap_lower.contains("cloudflare")))
    {
        return Some(CaptchaChallenge {
            kind: CaptchaKind::CloudflareTurnstile,
            indicator: "Cloudflare Turnstile / human verification".to_string(),
        });
    }

    // 7. Generic human-verification phrases
    if snap_lower.contains("complete the captcha")
        || snap_lower.contains("enter the captcha")
        || snap_lower.contains("are you a robot")
        || snap_lower.contains("human verification required")
    {
        return Some(CaptchaChallenge {
            kind: CaptchaKind::GenericHumanVerification,
            indicator: "human verification challenge".to_string(),
        });
    }

    None
}

/// Fail-closed CAPTCHA handoff controller.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CaptchaHandoff {
    active_challenge: Option<CaptchaChallenge>,
}

impl CaptchaHandoff {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `false` while paused for human CAPTCHA completion.
    #[must_use]
    pub fn is_automation_allowed(&self) -> bool {
        self.active_challenge.is_none()
    }

    #[must_use]
    pub fn active_challenge(&self) -> Option<&CaptchaChallenge> {
        self.active_challenge.as_ref()
    }

    /// Inspect the latest page state; transitions into paused state if a CAPTCHA
    /// is detected and returns the detected challenge.
    pub fn inspect(&mut self, page_url: Option<&str>, snapshot: &str) -> Option<CaptchaChallenge> {
        if let Some(challenge) = detect_captcha(page_url, snapshot) {
            self.active_challenge = Some(challenge.clone());
            return Some(challenge);
        }
        None
    }

    /// Attempt to resume automation after the human completes the CAPTCHA.
    /// Fails closed if the fresh snapshot is empty/unreadable (e.g. cross-origin
    /// CAPTCHA iframe or mid-navigation blank) OR still shows a CAPTCHA challenge.
    pub fn try_resume(&mut self, page_url: Option<&str>, snapshot: &str) -> Result<(), String> {
        if normalize_captcha_text(snapshot).is_empty() {
            return Err(
                "cannot resume: empty snapshot (possible cross-origin CAPTCHA iframe)".to_string(),
            );
        }
        if let Some(still_present) = detect_captcha(page_url, snapshot) {
            self.active_challenge = Some(still_present.clone());
            return Err(format!(
                "cannot resume: CAPTCHA still present ({})",
                still_present.indicator
            ));
        }
        self.active_challenge = None;
        Ok(())
    }
}
