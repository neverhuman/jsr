use super::*;

const SAMPLE_LM: &str = "\
\\data\\
ngram 1=6
ngram 2=5
ngram 3=2

\\1-grams:
-4.0\t<unk>
-99.0\t<s>\t-0.3
-1.0\t2\t-0.2
-1.5\t3\t-0.4
-2.0\t4\t-0.1
-2.5\t5\t-0.5

\\2-grams:
-0.5\t<s> 2\t-0.15
-0.8\t2 3\t-0.25
-0.6\t3 4\t-0.35
-0.9\t2 4\t-0.05
-1.2\t4 5

\\3-grams:
-0.2\t<s> 2 3
-0.3\t2 3 4

\\end\\
";

const SAMPLE_LODR: &str = "\
\\data\\
ngram 1=5
ngram 2=2

\\1-grams:
-3.5\t<unk>
-99.0\t<s>\t-0.2
-1.1\t2\t-0.3
-1.4\t3\t-0.1
-1.8\t4

\\2-grams:
-0.7\t<s> 2
-0.5\t2 3

\\end\\
";

#[test]
fn exact_arpa_backoff_and_lodr_parity() {
    let lm = NgramLm::from_arpa_str(SAMPLE_LM, Some(SAMPLE_LODR), 8, false).expect("parse");
    let ln10 = std::f32::consts::LN_10;
    let approx = |a: f32, b: f32| (a - b).abs() < 1e-5;

    let c0 = lm.ctx_state(&[]);
    assert!(approx(lm.lm_logp(&c0, 2), -0.5 * ln10));
    assert!(approx(lm.lm_logp(&c0, 3), (-0.3 - 1.5) * ln10));
    assert!(approx(lm.lm_logp(&c0, 1), (-0.3 - 4.0) * ln10));
    assert!(approx(lm.lodr_logp(&c0, 2), -0.7 * ln10));
    assert!(approx(lm.lodr_logp(&c0, 3), (-0.2 - 1.4) * ln10));

    let c1 = lm.ctx_state(&[2]);
    assert!(approx(lm.lm_logp(&c1, 3), -0.2 * ln10));
    assert!(approx(lm.lm_logp(&c1, 4), (-0.15 - 0.9) * ln10));
    assert!(approx(lm.lm_logp(&c1, 5), (-0.15 - 0.2 - 2.5) * ln10));
    assert!(approx(lm.lodr_logp(&c1, 3), -0.5 * ln10));
    assert!(approx(lm.lodr_logp(&c1, 4), (-0.3 - 1.8) * ln10));

    let c2 = lm.ctx_state(&[2, 3]);
    assert!(approx(lm.lm_logp(&c2, 4), -0.3 * ln10));
    assert!(approx(lm.lm_logp(&c2, 5), (-0.25 - 0.4 - 2.5) * ln10));

    let c3 = lm.ctx_state(&[3, 5]);
    assert!(approx(lm.lm_logp(&c3, 2), (-0.5 - 1.0) * ln10));
    assert!(lm.max_lm_logp() <= 0.0);
}

#[test]
fn binary_save_load_and_tamper_detection() {
    let lm = NgramLm::from_arpa_str(SAMPLE_LM, Some(SAMPLE_LODR), 8, true).expect("parse q8");
    let tmp_v2 = std::env::temp_dir().join(format!("ultra_lm_v2_{}.ulm", std::process::id()));
    let tmp_v1 = std::env::temp_dir().join(format!("ultra_lm_v1_{}.ulm", std::process::id()));
    lm.save(&tmp_v2).expect("save v2");
    lm.save_v1(&tmp_v1).expect("save v1");
    let loaded_v2 = NgramLm::load(&tmp_v2).expect("load v2");
    let loaded_v1 = NgramLm::load(&tmp_v1).expect("load v1");
    for hist in [&[][..], &[2][..], &[2, 3][..], &[4, 5][..]] {
        let c0 = lm.ctx_state(hist);
        let c1 = loaded_v1.ctx_state(hist);
        let c2 = loaded_v2.ctx_state(hist);
        for k in 1..8 {
            assert_eq!(
                lm.lm_logp(&c0, k).to_bits(),
                loaded_v2.lm_logp(&c2, k).to_bits()
            );
            assert_eq!(
                lm.lm_logp(&c0, k).to_bits(),
                loaded_v1.lm_logp(&c1, k).to_bits()
            );
            assert_eq!(
                lm.lodr_logp(&c0, k).to_bits(),
                loaded_v2.lodr_logp(&c2, k).to_bits()
            );
            assert_eq!(
                lm.lodr_logp(&c0, k).to_bits(),
                loaded_v1.lodr_logp(&c1, k).to_bits()
            );
        }
    }
    let mut bytes = std::fs::read(&tmp_v2).expect("read");
    bytes[10] ^= 0x55;
    std::fs::write(&tmp_v2, &bytes).expect("corrupt");
    assert!(matches!(
        NgramLm::load(&tmp_v2),
        Err(EngineError::Integrity(_))
    ));
    let _ = std::fs::remove_file(&tmp_v2);
    let _ = std::fs::remove_file(&tmp_v1);
}
