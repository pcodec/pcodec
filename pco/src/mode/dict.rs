use std::cmp;
use std::collections::HashMap;
use std::mem::MaybeUninit;

use crate::compression_intermediates::Bid;
use crate::data_types::{Latent, Number, SplitLatents};
use crate::dyn_slices::DynLatentSlice;
use crate::errors::{PcoError, PcoResult};
use crate::metadata::{DynLatents, Mode};

fn configure_less_specialized<L: Latent>(classic_nums: Vec<L>) -> (Mode, SplitLatents) {
  // Unique values are kept in order of first occurrence rather than HashMap
  // iteration order, which is randomly seeded per map. That makes the dict,
  // and therefore the compressed output, deterministic.
  let mut unique_idx_by_unique = HashMap::new();
  let mut unique_counts: Vec<(L, u32)> = Vec::new();
  for &num in &classic_nums {
    let unique_idx = *unique_idx_by_unique.entry(num).or_insert_with(|| {
      unique_counts.push((num, 0));
      (unique_counts.len() - 1) as u32
    });
    unique_counts[unique_idx as usize].1 += 1;
  }

  // We sort by frequency descending to maximize the benefit of binning, with
  // ties in order of first occurrence. We do this via an argsort instead of
  // directly sorting a Vec<(L, u32)> to reduce binary size.
  let mut sort_idx_counts = unique_counts
    .iter()
    .enumerate()
    .map(|(idx, &(_, count))| (idx as u32, count))
    .collect::<Vec<(u32, u32)>>();
  sort_idx_counts.sort_unstable_by_key(|&(idx, count)| (cmp::Reverse(count), idx));
  let dict = sort_idx_counts
    .into_iter()
    .map(|(sort_idx, _)| unique_counts[sort_idx as usize].0)
    .collect::<Vec<_>>();

  // Here we reuse the hashmap we no longer need.
  let mut dict_idx_by_unique = unique_idx_by_unique;
  for (i, &val) in dict.iter().enumerate() {
    dict_idx_by_unique.insert(val, i as u32);
  }
  let mode = Mode::Dict(DynLatents::new(dict));
  let indices = classic_nums
    .into_iter()
    .map(|num| *dict_idx_by_unique.get(&num.to_latent_ordered()).unwrap())
    .collect();
  let latents = DynLatents::U32(indices);
  (
    mode,
    SplitLatents {
      primary: latents,
      secondary: None,
    },
  )
}

/// Unlike other modes, dict has to build its dictionary from all the numbers,
/// which produces the latents as a byproduct. We keep them in the split_fn so
/// that the bid interface stays uniform.
pub fn compute_bid<T: Number>(nums: &[T]) -> Bid<T> {
  let classic_nums = nums
    .iter()
    .map(|&num| num.to_latent_ordered())
    .collect::<Vec<_>>();
  let (mode, latents) = configure_less_specialized(classic_nums);
  Bid {
    mode,
    bits_saved_per_num: 0.0,
    split_fn: Box::new(move |_nums| latents),
  }
}

pub fn join_latents<T: Number>(
  dict: &DynLatents,
  primary: DynLatentSlice,
  dst: &mut [MaybeUninit<T>],
) -> PcoResult<()> {
  let dict = dict.downcast_ref::<T::L>().unwrap();
  let idxs = primary.downcast::<u32>().unwrap();
  if idxs.iter().any(|idx| *idx >= dict.len() as u32) {
    // in some cases it is possible to prove the indices are in range from
    // looking at the bins ahead of time, but just keeping this simple for now
    return Err(PcoError::corruption(format!(
      "dict index exceeded dict length {}",
      dict.len()
    )));
  }

  for (idx, num) in idxs.iter().zip(dst.iter_mut()) {
    num.write(T::from_latent_ordered(dict[*idx as usize]));
  }
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::chunk_config::{ChunkConfig, ModeSpec};
  use crate::dyn_slices::DynLatentSlice;
  use crate::metadata::DynLatents;
  use crate::standalone::simple_compress;

  #[test]
  fn test_join_latents_oob_index_returns_err() {
    // dict has 3 entries; valid indices are 0, 1, 2
    let dict = DynLatents::new(vec![10_u32, 20_u32, 30_u32]);
    // index 3 == dict.len() — the off-by-one: currently passes the `> dict.len()`
    // guard and panics on dict[3]; after the fix it must return Err
    let idxs = [0_u32, 1_u32, 3_u32];
    let mut dst = [MaybeUninit::<u32>::uninit(); 3];
    let result = join_latents::<u32>(&dict, DynLatentSlice::new(&idxs), &mut dst);
    assert!(
      result.is_err(),
      "expected Err for out-of-range dict index"
    );
  }

  #[test]
  fn test_dict_orders_by_count_then_first_occurrence() {
    // 9 and 5 occur twice, 7 and 1 once; equal counts keep the order in which
    // the values first appear
    let (mode, _) = configure_less_specialized(vec![9_u32, 5, 5, 7, 9, 1]);
    let Mode::Dict(dict) = mode else {
      panic!("expected dict mode");
    };
    assert_eq!(
      *dict.downcast_ref::<u32>().unwrap(),
      vec![9, 5, 7, 1]
    );
  }

  #[test]
  fn test_dict_compression_is_deterministic() {
    // with equal counts, the order used to follow HashMap iteration, which is
    // seeded randomly per map, so the same input could compress differently
    let nums = vec![3_u64, 1 << 40, 7, 123_456].repeat(1000);
    let config = ChunkConfig::default().with_mode_spec(ModeSpec::TryDict);
    let expected = simple_compress(&nums, &config).unwrap();
    for _ in 0..16 {
      let compressed = simple_compress(&nums, &config).unwrap();
      assert!(
        compressed == expected,
        "compressed output changed between runs: {} vs {} bytes",
        compressed.len(),
        expected.len(),
      );
    }
  }
}

#[cfg(feature = "bench")]
mod micro {
  use divan::Bencher;
  use rand_xoshiro::rand_core::{RngCore, SeedableRng};
  use rand_xoshiro::Xoroshiro128PlusPlus;

  use crate::bench_utils::BENCH_N;
  use crate::constants::FULL_BATCH_N;
  use crate::data_types::{Latent, Number};
  use crate::dyn_slices::DynLatentSlice;
  use crate::metadata::DynLatents;
  use std::mem::MaybeUninit;

  const DICT_N: usize = 64;

  #[divan::bench(types = [u8, u16, u32, u64], name = crate::bench_utils::arch_bench_name!("join_latents"))]
  fn join_latents<T: Number<L = T> + Latent>(bencher: Bencher) {
    let mut rng = Xoroshiro128PlusPlus::seed_from_u64(0);
    let dict = DynLatents::new(
      (0..DICT_N)
        .map(|_| T::from_u64(rng.next_u64()))
        .collect::<Vec<T>>(),
    );
    let idxs = (0..BENCH_N)
      .map(|_| (rng.next_u64() % DICT_N as u64) as u32)
      .collect::<Vec<_>>();
    let mut dst = vec![MaybeUninit::uninit(); idxs.len()];
    bencher
      .counter(divan::counter::ItemsCount::new(BENCH_N))
      .bench_local(|| {
        for (batch_idx, dst_batch) in dst.chunks_mut(FULL_BATCH_N).enumerate() {
          let start = batch_idx * FULL_BATCH_N;
          super::join_latents::<T>(
            &dict,
            DynLatentSlice::new(&idxs[start..start + dst_batch.len()]),
            dst_batch,
          )
          .unwrap();
        }
      });
  }
}
