use super::Partition;
use crate::{Candidate, Window};

pub(super) fn preliminary_hands(
    candidates: &[Candidate],
    window_size: usize,
    partition: Partition,
    seed: u64,
) -> Vec<Window> {
    let hand_count = candidates.len().div_ceil(window_size);
    let mut hands: Vec<Window> = (0..hand_count)
        .map(|id| Window {
            id,
            candidates: Vec::new(),
        })
        .collect();
    match partition {
        Partition::Dealt => {
            for (index, candidate) in candidates.iter().enumerate() {
                hands[index % hand_count].candidates.push(candidate.clone());
            }
        }
        Partition::Contiguous => {
            let base = candidates.len() / hand_count;
            let extra = candidates.len() % hand_count;
            let mut start = 0;
            for (index, hand) in hands.iter_mut().enumerate() {
                let size = base + usize::from(index < extra);
                hand.candidates
                    .extend_from_slice(&candidates[start..start + size]);
                start += size;
            }
        }
        Partition::Random => {
            let indices = shuffled_indices(candidates.len(), seed);
            let mut assignments = vec![0; candidates.len()];
            for (index, original) in indices.into_iter().enumerate() {
                assignments[original] = index % hand_count;
            }
            for (candidate, hand) in candidates.iter().zip(assignments) {
                hands[hand].candidates.push(candidate.clone());
            }
        }
    }
    hands
}

fn shuffled_indices(count: usize, seed: u64) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..count).collect();
    let mut state = seed;
    for i in (1..indices.len()).rev() {
        let bound = (i + 1) as u64;
        let threshold = bound.wrapping_neg() % bound;
        let random = loop {
            state = state.wrapping_add(0x9e3779b97f4a7c15);
            let mut value = state;
            value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
            value ^= value >> 31;
            if value >= threshold {
                break value;
            }
        };
        indices.swap(i, (random % bound) as usize);
    }
    indices
}
