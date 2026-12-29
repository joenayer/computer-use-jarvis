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

fn normalize_captcha_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_ws = false;
    for ch in raw.chars() {
        if ch.is_whitespace() {
            if !prev_ws {
                out.push(' ');
                prev_ws = true;
            }
            continue;
        }
        prev_ws = false;
        match ch {
            '\u{2018}' | '\u{2019}' | '\u{02BC}' => out.push('\''),
            _ => out.push(ch.to_ascii_lowercase()),
        }
    }
    out
}

/// Inspect a page URL and semantic snapshot for CAPTCHA or bot-challenge markers.
#[must_use]
pub fn detect_captcha(page_url: Option<&str>, snapshot: &str) -> Option<CaptchaChallenge> {
    let url_lower = page_url.unwrap_or("").to_ascii_lowercase();
    let snap_lower = normalize_captcha_text(snapshot);

    if url_lower.contains("challenges.cloudflare.com")
        || url_lower.contains("cdn-cgi/challenge-platform")
        || snap_lower.contains("challenges.cloudflare.com")
        || snap_lower.contains("cdn-cgi/challenge-platform")
        || snap_lower.contains("verify you are human")
        || snap_lower.contains("cloudflare turnstile")
        || snap_lower.contains("cf-challenge")
        || snap_lower.contains("cf-turnstile")
        || snap_lower.contains("checking your browser")
        || (snap_lower.contains("just a moment")
            && (snap_lower.contains("human")
                || snap_lower.contains("enable javascript and cookies")))
    {
        return Some(CaptchaChallenge {
            kind: CaptchaKind::CloudflareTurnstile,
            indicator: "Cloudflare Turnstile / human verification".to_string(),
        });
    }

    if url_lower.contains("recaptcha")
        || snap_lower.contains("i'm not a robot")
        || snap_lower.contains("i am not a robot")
        || snap_lower.contains("recaptcha")
        || snap_lower.contains("g-recaptcha")
    {
        return Some(CaptchaChallenge {
            kind: CaptchaKind::ReCaptcha,
            indicator: "reCAPTCHA challenge".to_string(),
        });
    }

    if url_lower.contains("hcaptcha")
        || url_lower.contains("h-captcha")
        || snap_lower.contains("hcaptcha")
        || snap_lower.contains("h-captcha")
    {
        return Some(CaptchaChallenge {
            kind: CaptchaKind::HCaptcha,
            indicator: "hCaptcha challenge".to_string(),
        });
    }

    if url_lower.contains("arkoselabs")
        || url_lower.contains("funcaptcha")
        || snap_lower.contains("funcaptcha")
        || snap_lower.contains("arkose")
    {
        return Some(CaptchaChallenge {
            kind: CaptchaKind::ArkoseFunCaptcha,
            indicator: "Arkose / FunCaptcha challenge".to_string(),
        });
    }

    if url_lower.contains("datadome")
        || url_lower.contains("perimeterx")
        || url_lower.contains("px-captcha")
        || url_lower.contains("geetest")
        || snap_lower.contains("complete the captcha")
        || snap_lower.contains("enter the captcha")
        || snap_lower.contains("are you a robot")
        || snap_lower.contains("human verification required")
        || snap_lower.contains("press and hold")
        || snap_lower.contains("press & hold")
        || snap_lower.contains("datadome")
        || snap_lower.contains("perimeterx")
        || snap_lower.contains("px-captcha")
        || snap_lower.contains("geetest")
        || snap_lower.contains("data-sitekey")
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
        if snapshot.trim().is_empty() {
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
