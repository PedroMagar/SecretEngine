use rand::Rng;

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub max_tokens: usize,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            max_tokens: 2048,
        }
    }
}

pub fn sample_next_token(logits: &mut [f32], params: &SamplingParams) -> u32 {
    if params.temperature <= 1e-5 {
        return logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(idx, _)| idx as u32)
            .unwrap_or(0);
    }

    let inv_temp = 1.0 / params.temperature;
    let mut max_l = f32::NEG_INFINITY;
    for l in logits.iter_mut() {
        *l *= inv_temp;
        if *l > max_l {
            max_l = *l;
        }
    }

    let mut probs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &l)| (i, (l - max_l).exp()))
        .collect();

    let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
    let inv_sum = 1.0 / sum.max(1e-12);
    for (_, p) in probs.iter_mut() {
        *p *= inv_sum;
    }

    probs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

    if params.top_k > 0 && probs.len() > params.top_k {
        probs.truncate(params.top_k);
    }

    if params.min_p > 0.0 && !probs.is_empty() {
        let thresh = probs[0].1 * params.min_p;
        probs.retain(|(_, p)| *p >= thresh);
    }

    let mut cum_p = 0.0;
    let mut cutoff = probs.len();
    for (i, (_, p)) in probs.iter().enumerate() {
        cum_p += *p;
        if cum_p >= params.top_p {
            cutoff = i + 1;
            break;
        }
    }
    probs.truncate(cutoff.max(1));

    let norm: f32 = probs.iter().map(|(_, p)| *p).sum();
    let mut rng = rand::rng();
    let mut r = rng.random::<f32>() * norm;

    for (idx, p) in &probs {
        if r <= *p {
            return *idx as u32;
        }
        r -= *p;
    }
    probs[0].0 as u32
}