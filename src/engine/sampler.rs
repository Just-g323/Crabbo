//! Picks the next token from the model's scores.

#[derive(Debug, Clone)]
pub struct Settings {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat: f32,
    pub presence: f32,
    pub frequency: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.0,
            repeat: 1.0,
            presence: 0.0,
            frequency: 0.0,
        }
    }
}

/// How many of the latest tokens the penalties look at.
const MEMORY: usize = 256;
/// How many tokens are checked first when only some are allowed.
const LIKELY: usize = 256;

/// The tokens with the `keep` highest scores and a few more, in no special order.
/// Much quicker than sorting them all when there are hundreds of thousands.
fn best(scores: &[f32], keep: usize) -> Vec<u32> {
    let mut tops: Vec<f32> = scores
        .chunks(64)
        .map(|c| c.iter().fold(f32::MIN, |a, b| if *b > a { *b } else { a }))
        .collect();
    if keep == 0 || tops.len() < keep {
        return (0..scores.len() as u32).collect();
    }
    // That many groups have a score this high, so everything lower is out.
    let (_, floor, _) = tops.select_nth_unstable_by(keep - 1, |a, b| b.total_cmp(a));
    let floor = *floor;
    let all = scores.iter().enumerate();
    all.filter(|(_, v)| **v >= floor)
        .map(|(i, _)| i as u32)
        .collect()
}

pub struct Sampler {
    set: Settings,
    seed: u64,
}

impl Sampler {
    pub fn new(set: Settings, seed: u64) -> Self {
        Self { set, seed }
    }

    /// SplitMix64, as a number from 0 up to 1.
    fn random(&mut self) -> f32 {
        self.seed = self.seed.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }

    /// `written` holds the tokens of the reply so far. Only tokens that pass
    /// `allowed` are picked, if there are any.
    pub fn pick(
        &mut self,
        mut scores: Vec<f32>,
        written: &[u32],
        allowed: Option<&dyn Fn(u32) -> bool>,
    ) -> u32 {
        let s = &self.set;
        if s.repeat != 1.0 || s.presence != 0.0 || s.frequency != 0.0 {
            let recent = &written[written.len().saturating_sub(MEMORY)..];
            let mut counts = std::collections::HashMap::new();
            for t in recent {
                *counts.entry(*t).or_insert(0f32) += 1.0;
            }
            for (t, n) in counts {
                let v = &mut scores[t as usize];
                *v = if *v > 0.0 {
                    *v / s.repeat
                } else {
                    *v * s.repeat
                };
                *v -= s.presence + s.frequency * n;
            }
        }
        let keep = match s.top_k {
            _ if s.temperature <= 0.0 => 1,
            0 => 1000,
            k => k,
        };
        let mut order = match allowed {
            Some(_) => (0..scores.len() as u32).collect(),
            None => best(&scores, keep),
        };
        let by_score = |a: &u32, b: &u32| scores[*b as usize].total_cmp(&scores[*a as usize]);
        if let Some(allowed) = allowed {
            // The likeliest ones are nearly always enough.
            if order.len() > LIKELY {
                order.select_nth_unstable_by(LIKELY, by_score);
            }
            let (likely, rest) = order.split_at(LIKELY.min(order.len()));
            let pass = |part: &[u32]| -> Vec<u32> {
                part.iter().copied().filter(|t| allowed(*t)).collect()
            };
            let mut fits = pass(likely);
            if fits.is_empty() {
                fits = pass(rest);
            }
            if !fits.is_empty() {
                order = fits;
            }
        }
        if s.temperature <= 0.0 {
            return order.into_iter().min_by(by_score).unwrap_or(0);
        }
        if keep < order.len() {
            order.select_nth_unstable_by(keep, by_score);
            order.truncate(keep);
        }
        order.sort_unstable_by(by_score);
        let top = scores[order[0] as usize];
        let mut chances: Vec<f32> = order
            .iter()
            .map(|t| ((scores[*t as usize] - top) / s.temperature).exp())
            .collect();
        let sum: f32 = chances.iter().sum();
        chances.iter_mut().for_each(|c| *c /= sum);
        let floor = chances[0] * s.min_p;
        let mut kept = 0.0;
        let mut n = 0;
        for c in &chances {
            if n > 0 && (kept >= s.top_p || *c < floor) {
                break;
            }
            kept += c;
            n += 1;
        }
        let mut goal = self.random() * kept;
        for (t, c) in order.iter().zip(&chances[..n]) {
            goal -= c;
            if goal < 0.0 {
                return *t;
            }
        }
        order[n - 1]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_best_scores() {
        let mut dice = Sampler::new(Settings::default(), 3);
        for size in [5, 64, 1000, 20_000] {
            // Rounded, so that some are equal.
            let scores: Vec<f32> = (0..size)
                .map(|_| (dice.random() * 5000.0).round() / 100.0 - 30.0)
                .collect();
            let mut all: Vec<u32> = (0..size).collect();
            all.sort_by(|a, b| scores[*b as usize].total_cmp(&scores[*a as usize]));
            for keep in [1, 2, 40, 1000] {
                let found = best(&scores, keep);
                let floor = scores[all[keep.min(size as usize) - 1] as usize];
                let must = all.iter().filter(|t| scores[**t as usize] >= floor);
                assert!(must.clone().all(|t| found.contains(t)), "{size} {keep}");
            }
            let greedy = Settings {
                temperature: 0.0,
                ..Default::default()
            };
            assert_eq!(Sampler::new(greedy, 0).pick(scores, &[], None), all[0]);
        }
    }

    #[test]
    fn respects_its_settings() {
        let scores = || vec![1.0, 5.0, 4.9, -2.0];
        let with = |f: fn(&mut Settings)| {
            let mut s = Settings::default();
            f(&mut s);
            Sampler::new(s, 7)
        };
        let mut greedy = with(|s| s.temperature = 0.0);
        assert_eq!(greedy.pick(scores(), &[], None), 1);
        assert_eq!(greedy.pick(scores(), &[], Some(&|t| t != 1)), 2);
        assert_eq!(greedy.pick(scores(), &[], Some(&|_| false)), 1);
        let mut many = vec![1.0; 1000];
        many[7] = -5.0;
        assert_eq!(greedy.pick(many, &[], Some(&|t| t == 7)), 7);
        let mut penalised = with(|s| {
            s.temperature = 0.0;
            s.presence = 1.0;
        });
        assert_eq!(penalised.pick(scores(), &[1], None), 2);

        let mut free = with(|_| {});
        let picks: Vec<u32> = (0..200).map(|_| free.pick(scores(), &[], None)).collect();
        assert!(picks.contains(&1) && picks.contains(&2));
        assert!(!picks.contains(&3), "top_p must cut the unlikely ones");
        let mut narrow = with(|s| s.top_k = 1);
        assert!((0..50).all(|_| narrow.pick(scores(), &[], None) == 1));
    }
}
