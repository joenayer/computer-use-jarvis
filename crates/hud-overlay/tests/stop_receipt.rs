use jarvis_hud_overlay::{ConsoleHudSink, HudSink, HudState, StopReceipt};

#[test]
fn stop_receipt_renders_done_queued_and_uncertain_buckets() {
    let receipt = StopReceipt {
        reason: "double-Esc".to_string(),
        done: vec!["scroll down".to_string()],
        queued: vec!["fill email".to_string(), "click Send".to_string()],
        uncertain: vec!["click Pay $49.00".to_string()],
    };
    assert!(receipt.has_uncertain());

    let mut sink = ConsoleHudSink::default();
    sink.render(&HudState::Stopped { receipt }, None);
    let line = sink.last_line.expect("rendered line");
    assert!(line.contains("STOPPED (double-Esc)"), "got: {line}");
    assert!(line.contains("done=[scroll down]"), "got: {line}");
    assert!(
        line.contains("queued=[fill email, click Send]"),
        "got: {line}"
    );
    assert!(line.contains("uncertain=[click Pay $49.00]"), "got: {line}");
}

#[test]
fn stop_receipt_clean_when_no_uncertain_actions() {
    let receipt = StopReceipt {
        reason: "voice barge-in".to_string(),
        done: vec!["open tab".to_string()],
        queued: vec![],
        uncertain: vec![],
    };
    assert!(!receipt.has_uncertain());
    let line = ConsoleHudSink::format_line(&HudState::Stopped { receipt }, None);
    assert!(line.contains("STOPPED (voice barge-in)"));
    assert!(line.contains("queued=[none]"));
    assert!(line.contains("uncertain=[none]"));
}
