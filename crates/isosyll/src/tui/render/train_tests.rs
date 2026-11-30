use ratatui::backend::TestBackend;
use ratatui::Terminal;
use ultra_personal::RateBucket;

use crate::tui::app::App;
use crate::tui::render::Renderer;
use crate::tui::scheduler::PowerMode;
use crate::tui::tiers::ViewMode;

#[test]
fn train_pane_renders_prompt_rate_and_undo_strip_cleanly() {
    let tmp = tempfile::tempdir().unwrap();
    let mut app = App::new(
        "Shure MV7".into(),
        "48000 Hz · 1ch · i16".into(),
        "v4.2.0".into(),
        "test".into(),
        PowerMode::Auto,
        false,
    );
    app.train_cfg.personal_dir = Some(tmp.path().to_path_buf());
    app.train_cfg.rate = RateBucket::Turbo;
    app.ensure_train_session(1_000);
    app.set_view(ViewMode::Train);

    // Simulate a fast speech capture entering the default-save Undo countdown!
    let top_text = app
        .train
        .as_ref()
        .unwrap()
        .top_prompt()
        .unwrap()
        .spoken_text
        .clone();
    let pcm: Vec<i16> = (0..28_800)
        .map(|i| {
            let t = i as f32 / 16_000.0;
            ((2.0 * std::f32::consts::PI * 260.0 * t).sin() * 8_000.0) as i16
        })
        .collect();
    app.train
        .as_mut()
        .unwrap()
        .on_segment_complete(&top_text, pcm, 2_000)
        .unwrap();
    app.now_ms = 3_200;

    let backend = TestBackend::new(120, 32);
    let mut term = Terminal::new(backend).unwrap();
    let mut renderer = Renderer::default();
    term.draw(|f| renderer.draw(f, &app)).unwrap();

    let buf = term.backend().buffer();
    let text: String = buf.content().iter().map(|c| c.symbol()).collect();
    assert!(text.contains("F7 SELF-TRAIN"), "missing train header");
    assert!(text.contains("TURBO"), "missing rate bucket badge");
    assert!(text.contains("UNDO"), "missing pending auto-save undo bar");
}
