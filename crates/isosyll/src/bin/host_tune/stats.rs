//! Fixed exploratory promotion thresholds, kept independent of execution order.

pub(super) fn geometric_mean(values: &[f64]) -> f64 {
    (values.iter().map(|v| v.ln()).sum::<f64>() / values.len() as f64).exp()
}

pub(super) fn median(values: &[f64]) -> f64 {
    let mut values = values.to_vec();
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

pub(super) fn improves(current: &[f64], candidate: &[f64]) -> bool {
    candidate
        .iter()
        .zip(current)
        .all(|(new, old)| *new <= old * 1.05)
        && geometric_mean(candidate) <= geometric_mean(current) * 0.97
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn promotion_requires_gain_and_each_mode_guard() {
        assert!(!improves(&[1.0, 1.0, 1.0], &[0.98, 0.98, 0.98]));
        assert!(improves(&[1.0, 1.0, 1.0], &[0.96, 0.96, 0.96]));
        assert!(!improves(&[1.0, 1.0, 1.0], &[0.80, 0.80, 1.051]));
    }
}
