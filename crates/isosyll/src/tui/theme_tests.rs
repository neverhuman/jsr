use super::*;

fn relative_luminance(rgb: [u8; 3]) -> f32 {
    0.2126 * srgb_to_linear(rgb[0])
        + 0.7152 * srgb_to_linear(rgb[1])
        + 0.0722 * srgb_to_linear(rgb[2])
}

fn contrast_ratio(a: [u8; 3], b: [u8; 3]) -> f32 {
    let la = relative_luminance(a);
    let lb = relative_luminance(b);
    let (hi, lo) = if la > lb { (la, lb) } else { (lb, la) };
    (hi + 0.05) / (lo + 0.05)
}

#[test]
fn oklab_round_trip_is_accurate() {
    for rgb in [
        [0, 0, 0],
        [255, 255, 255],
        [73, 216, 232],
        [248, 202, 108],
        [178, 52, 92],
    ] {
        let back = oklab_to_srgb(srgb_to_oklab(rgb));
        for c in 0..3 {
            assert!(
                rgb[c].abs_diff(back[c]) <= 1,
                "mismatch {rgb:?} -> {back:?}"
            );
        }
    }
}

#[test]
fn all_themes_meet_wcag_contrast_targets() {
    for theme in ThemeKind::ALL {
        let s = rgb_spec(theme);
        let fg_cr = contrast_ratio(s.fg, s.bg);
        let muted_cr = contrast_ratio(s.muted, s.bg);
        assert!(fg_cr >= 7.0, "theme {theme} text contrast {fg_cr:.2} < 7.0");
        assert!(
            muted_cr >= 4.5,
            "theme {theme} muted contrast {muted_cr:.2} < 4.5"
        );
    }
}

#[test]
fn all_colormaps_have_monotone_oklab_lightness() {
    for map in ColormapKind::ALL {
        let lut = map.build_lut();
        let mut prev_l = -1.0_f32;
        for (idx, &rgb) in lut.iter().enumerate() {
            let l = srgb_to_oklab(rgb)[0];
            assert!(
                l + 0.015 >= prev_l,
                "colormap {map} non-monotone lightness at {idx}: {l:.4} < {prev_l:.4}"
            );
            prev_l = prev_l.max(l);
        }
    }
}
