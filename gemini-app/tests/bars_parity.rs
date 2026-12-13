//! Cross-language parity tests ensuring Rust's 4/4 downbeat cleaner and bar
//! table builder match the validated JavaScript `remix-engine.js` fixtures
//! beat-for-beat and character-for-character.

use std::path::PathBuf;

use serde::Deserialize;

use remixatron_server::beat_tracker::bars::{
    build_downbeat_bar_table, format_bar_table_for_prompt, normalize_four_four_downbeats, BarEntry,
};

#[derive(Debug, Deserialize)]
struct ParityFixture {
    duration_sec: f64,
    beats: Vec<f64>,
    downbeats: Vec<f64>,
    expected_cleaned_downbeats: Vec<f64>,
    expected_bars: Vec<BarEntry>,
    expected_prompt_table: String,
}

fn load_fixture(name: &str) -> ParityFixture {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name);
    let raw = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read fixture {}: {e}", path.display()));
    serde_json::from_str(&raw)
        .unwrap_or_else(|e| panic!("failed to parse fixture {}: {e}", path.display()))
}

fn assert_fixture_parity(name: &str) {
    let fix = load_fixture(name);

    let got_downbeats = normalize_four_four_downbeats(&fix.beats, &fix.downbeats);
    assert_eq!(
        got_downbeats.len(),
        fix.expected_cleaned_downbeats.len(),
        "{name}: downbeat count mismatch"
    );
    for (i, (got, exp)) in got_downbeats
        .iter()
        .zip(fix.expected_cleaned_downbeats.iter())
        .enumerate()
    {
        assert!(
            (got - exp).abs() < 1e-6,
            "{name}: downbeat[{i}] mismatch: got {got}, expected {exp}"
        );
    }

    let (_cleaned_dbs, got_bars) =
        build_downbeat_bar_table(&fix.beats, &fix.downbeats, fix.duration_sec);
    assert_eq!(
        got_bars.len(),
        fix.expected_bars.len(),
        "{name}: bar count mismatch"
    );
    for (i, (got, exp)) in got_bars.iter().zip(fix.expected_bars.iter()).enumerate() {
        assert_eq!(got.bar_index, exp.bar_index, "{name}: bar[{i}].bar_index");
        assert_eq!(
            got.beat_index, exp.beat_index,
            "{name}: bar[{i}].beat_index"
        );
        assert_eq!(
            got.beat_count, exp.beat_count,
            "{name}: bar[{i}].beat_count"
        );
        assert_eq!(got.bpm, exp.bpm, "{name}: bar[{i}].bpm");
        assert!(
            (got.time - exp.time).abs() < 1e-6,
            "{name}: bar[{i}].time got {}, expected {}",
            got.time,
            exp.time
        );
        assert!(
            (got.end_time - exp.end_time).abs() < 1e-6,
            "{name}: bar[{i}].end_time got {}, expected {}",
            got.end_time,
            exp.end_time
        );
    }

    let got_prompt = format_bar_table_for_prompt(&got_bars);
    assert_eq!(
        got_prompt, fix.expected_prompt_table,
        "{name}: formatted bar prompt table mismatch"
    );
}

#[test]
fn sledgehammer_bars_match_js_reference() {
    assert_fixture_parity("sledgehammer_bars.json");
}

#[test]
fn stay_with_me_bars_match_js_reference() {
    assert_fixture_parity("stay_with_me_bars.json");
}
