use std::mem::MaybeUninit;
use std::{array, cmp};

use crate::constants::{Bitlen, DeltaLookback};
use crate::data_types::Latent;
use crate::errors::{PcoError, PcoResult};
use crate::metadata::DeltaLookbackConfig;
use crate::FULL_BATCH_N;

// there are 3 types of proposed lookbacks:
// * brute force: just try the most recent few latents
// * repeating: try the most recent lookbacks we actually used
// * hash: look up similar values by hash
const PROPOSED_LOOKBACKS: usize = 16;
const BRUTE_LOOKBACKS: usize = 6;
const REPEATING_LOOKBACKS: usize = 4;
// To help locate similar latents for lookback encoding, we hash each latent at
// different "coarsenesses" and write them into a vector. e.g. a coarseness
// of 8 means that (l >> 8) gets hashed, so we can lookup recent values by
// quotient by 256.
const COARSENESSES: [Bitlen; 2] = [0, 8];

fn hash_lookup(
  l: u64,
  i: usize,
  hash_table_n: usize,
  window_n: usize,
  idx_hash_table: &mut [usize],
  proposed_lookbacks: &mut [usize; PROPOSED_LOOKBACKS],
) {
  let hash_mask = hash_table_n - 1;
  // might be possible to improve this hash fn
  let hash_fn = |mut x: u64| {
    // constant is roughly 2**64 / phi
    x = (x ^ (x >> 32)).wrapping_mul(11400714819323197441);
    x = x ^ (x >> 32);
    x as usize & hash_mask
  };

  let mut proposal_idx = BRUTE_LOOKBACKS + REPEATING_LOOKBACKS;
  let mut offset = 0;
  for coarseness in COARSENESSES {
    let bucket = l >> coarseness;
    let buckets = [bucket.wrapping_sub(1), bucket, bucket.wrapping_add(1)];
    let hashes = buckets.map(hash_fn);
    for h in hashes {
      // SAFETY: `h = hash_fn(...) & hash_mask < hash_table_n`, and
      // `offset` is a multiple of `hash_table_n` with at most
      // `COARSENESSES.len() - 1` increments, so `offset + h < idx_hash_table.len()`.
      let lookback_to_last_instance = unsafe { i - *idx_hash_table.get_unchecked(offset + h) };
      proposed_lookbacks[proposal_idx] = if lookback_to_last_instance <= window_n {
        lookback_to_last_instance
      } else {
        proposal_idx.min(i)
      };
      proposal_idx += 1;
    }
    let h = hashes[1];
    // SAFETY: same bounds argument as the read above.
    unsafe {
      *idx_hash_table.get_unchecked_mut(offset + h) = i;
    }
    offset += hash_table_n;
  }
}

#[inline(never)]
fn find_best_lookback<L: Latent>(
  l: L,
  i: usize,
  latents: &[L],
  proposed_lookbacks: &[usize; PROPOSED_LOOKBACKS],
  lookback_goodnesses: &[u8],
) -> usize {
  let mut best_goodness = 0;
  let mut best_lookback: usize = 0;
  for &lookback in proposed_lookbacks {
    // SAFETY: each `lookback` comes from `proposed_lookbacks`, whose entries
    // are initialised to `(k+1).min(state_n) >= 1` and subsequently updated
    // only to values in `[1, window_n]`.  `window_n <= lookback_goodnesses.len()`,
    // so `lookback - 1 < lookback_goodnesses.len()`.  `i >= state_n >= lookback`,
    // so `i - lookback` doesn't underflow and stays in `[0, latents.len())`.
    let (lookback_goodness, other) = unsafe {
      (
        *lookback_goodnesses.get_unchecked(lookback - 1),
        *latents.get_unchecked(i - lookback),
      )
    };
    let delta = L::min(l.wrapping_sub(other), other.wrapping_sub(l));
    let delta_goodness = delta.leading_zeros();
    let goodness = lookback_goodness as Bitlen + delta_goodness;
    if goodness > best_goodness {
      best_goodness = goodness;
      best_lookback = lookback;
    }
  }
  best_lookback
}

#[inline(never)]
pub fn choose_lookbacks<L: Latent>(
  config: DeltaLookbackConfig,
  latents: &[L],
) -> Vec<DeltaLookback> {
  let state_n = config.state_n();

  if latents.len() <= state_n {
    return vec![];
  }

  let hash_table_n_log = config.window_n_log + 1;
  let hash_table_n = 1 << hash_table_n_log;
  let window_n = config.window_n();
  assert!(
    window_n >= PROPOSED_LOOKBACKS,
    "we do not support tiny windows during compression"
  );

  let n_lookbacks = window_n.min(latents.len());
  let mut lookback_counts = vec![1_u32; n_lookbacks];
  // `lookback_goodnesses[j]` is always the bit width of `lookback_counts[j]`,
  // which only changes when the count crosses a power of two. Maintaining it
  // there keeps a `leading_zeros` out of the hot loop below.
  let mut lookback_goodnesses = vec![1_u8; n_lookbacks];
  let mut lookbacks = Vec::with_capacity(latents.len() - state_n);
  let uninit_lookbacks = lookbacks.spare_capacity_mut();
  let mut idx_hash_table = vec![0_usize; COARSENESSES.len() * hash_table_n];
  let mut proposed_lookbacks = array::from_fn::<_, PROPOSED_LOOKBACKS, _>(|i| (i + 1).min(state_n));
  let mut best_lookback = 1;
  let mut repeating_lookback_idx: usize = 0;
  for i in state_n..latents.len() {
    let l = latents[i];

    let new_brute_lookback = i.min(PROPOSED_LOOKBACKS);
    proposed_lookbacks[new_brute_lookback - 1] = new_brute_lookback;

    hash_lookup(
      l.to_u64(),
      i,
      hash_table_n,
      window_n,
      &mut idx_hash_table,
      &mut proposed_lookbacks,
    );
    let new_best_lookback = find_best_lookback(
      l,
      i,
      latents,
      &proposed_lookbacks,
      &lookback_goodnesses,
    );
    if new_best_lookback != best_lookback {
      repeating_lookback_idx += 1;
    }
    proposed_lookbacks[BRUTE_LOOKBACKS + (repeating_lookback_idx) % REPEATING_LOOKBACKS] =
      new_best_lookback;
    best_lookback = new_best_lookback;
    uninit_lookbacks[i - state_n] = MaybeUninit::new(best_lookback as DeltaLookback);
    let count = &mut lookback_counts[best_lookback - 1];
    *count += 1;
    if count.is_power_of_two() {
      lookback_goodnesses[best_lookback - 1] += 1;
    }
  }

  unsafe { lookbacks.set_len(latents.len() - state_n) };
  lookbacks
}

// All encode in place functions leave junk data (`state_n` latents in this
// case) at the front of the latents.
// Using the front instead of the back is preferable because it means we don't
// need an extra copy of the latents in this case.
#[inline(never)]
pub fn encode_in_place<L: Latent>(
  config: DeltaLookbackConfig,
  lookbacks: &[DeltaLookback],
  latents: &mut [L],
) -> Vec<L> {
  let state_n = config.state_n();
  let real_state_n = cmp::min(latents.len(), state_n);
  // TODO make this fast
  for i in (real_state_n..latents.len()).rev() {
    let lookback = lookbacks[i - state_n] as usize;
    latents[i] = latents[i].wrapping_sub(latents[i - lookback])
  }

  let mut state = vec![L::ZERO; state_n];
  state[state_n - real_state_n..].copy_from_slice(&latents[..real_state_n]);

  super::toggle_center_in_place(latents);

  state
}

/// The lookback window a page of `page_n` numbers needs.
///
/// A lookback can only reach back to the start of the page's delta state;
/// anything further reads the zeros before it. So a window larger than the
/// page decodes exactly like one capped at the page size, and the decoder
/// doesn't have to allocate for a window the chunk metadata claims (up to
/// 2^24) when the page is small.
fn page_window_n<L>(config: DeltaLookbackConfig, state: &[L], page_n: usize) -> usize {
  let needed = page_n.max(state.len()).max(FULL_BATCH_N);
  config.window_n().min(needed)
}

pub fn new_window_buffer_and_pos<L: Latent>(
  config: DeltaLookbackConfig,
  state: &[L],
  page_n: usize,
) -> (Vec<L>, usize) {
  let window_n = page_window_n(config, state, page_n);
  let buffer_n = cmp::max(window_n, FULL_BATCH_N) * 2;
  // TODO better default window
  let mut res = vec![L::ZERO; buffer_n];
  res[window_n - state.len()..window_n].copy_from_slice(state);
  (res, window_n)
}

// SAFETY: requires dst.len() >= latents.len() + start_pos and lookback >= 4
#[inline(never)]
unsafe fn decode_with_constant_lookback_ge_4<L: Latent>(
  lookback: DeltaLookback,
  latents: &[L],
  start_pos: usize,
  dst: &mut [L],
) {
  const LANES: usize = 4;

  let lookback = lookback as usize;
  debug_assert!(lookback >= LANES);
  debug_assert!(start_pos + latents.len() <= dst.len());
  let n = latents.len();
  let mut i = 0;
  while i + LANES <= n {
    let pos = start_pos + i;
    let (left, right) = dst.split_at_mut_unchecked(pos);
    for lane in 0..LANES {
      *right.get_unchecked_mut(lane) = latents
        .get_unchecked(i + lane)
        .toggle_center()
        .wrapping_add(*left.get_unchecked(pos - lookback + lane));
    }
    i += LANES;
  }
  while i < n {
    *dst.get_unchecked_mut(start_pos + i) = latents
      .get_unchecked(i)
      .toggle_center()
      .wrapping_add(*dst.get_unchecked(start_pos + i - lookback));
    i += 1;
  }
}

// SAFETY: requires dst.len() >= latents.len() + start_pos and lookbacks.len() == latents.len()
unsafe fn decode_general<L: Latent>(
  lookbacks: &[DeltaLookback],
  latents: &[L],
  start_pos: usize,
  dst: &mut [L],
) {
  debug_assert!(start_pos + latents.len() <= dst.len());
  debug_assert!(lookbacks.len() == latents.len());
  let dst = dst.as_mut_ptr().add(start_pos);
  for (i, &lookback) in lookbacks.iter().enumerate() {
    let latent = latents.get_unchecked(i).toggle_center();
    let dst = dst.add(i);
    *dst = latent.wrapping_add(*dst.sub(lookback as usize));
  }
}

// SAFETY: requires dst.len() >= latents.len() + start_pos, and every lookback
// is at most the configured window.
// Used when the page's window is smaller than the configured one. A lookback
// beyond the page's window reads before the page's state, which is zero.
#[inline(never)]
unsafe fn decode_before_page_start<L: Latent>(
  lookbacks: &[DeltaLookback],
  latents: &[L],
  start_pos: usize,
  dst: &mut [L],
) {
  for (i, &lookback) in lookbacks.iter().enumerate() {
    let latent = latents.get_unchecked(i).toggle_center();
    let pos = start_pos + i;
    let lookback = lookback as usize;
    // Before the buffer is the same as the zeros that sit before the page's
    // state in a full-size window.
    let reference = if lookback <= pos {
      *dst.get_unchecked(pos - lookback)
    } else {
      L::ZERO
    };
    *dst.get_unchecked_mut(pos) = latent.wrapping_add(reference);
  }
}

// Returns the decoded latents, which live in the window buffer.
// If an error is returned, the window buffer and its position are unchanged.
pub fn decode<'a, L: Latent>(
  config: DeltaLookbackConfig,
  lookbacks: &[DeltaLookback],
  window_buffer_pos: &mut usize,
  window_buffer: &'a mut [L],
  latents: &[L],
) -> PcoResult<&'a [L]> {
  let (config_window_n, state_n) = (config.window_n(), config.state_n());
  // The buffer holds twice the page's window, or twice a full batch if that
  // is more. The page's window is only below a full batch when the
  // configured window is.
  let window_n = config_window_n.min(window_buffer.len() / 2);
  // Lookbacks can be shorter than latents in the final batch,
  // but we always decompress latents.len() numbers
  let batch_n = latents.len();
  let lookbacks = &lookbacks[..cmp::min(batch_n, lookbacks.len())];

  let (min_lookback, max_lookback) = lookbacks.iter().fold(
    (DeltaLookback::MAX, 0),
    |(min_lookback, max_lookback), &lookback| {
      (
        min_lookback.min(lookback),
        max_lookback.max(lookback),
      )
    },
  );
  if max_lookback as usize > config_window_n {
    return Err(PcoError::corruption(
      "delta lookback exceeded window n",
    ));
  }

  let mut start_pos = *window_buffer_pos;
  if start_pos + batch_n > window_buffer.len() {
    // we need to cycle the buffer
    window_buffer.copy_within(start_pos - window_n..start_pos, 0);
    start_pos = window_n;
  }

  // SAFETY: the buffer was cycled so that start_pos + batch_n is in bounds,
  // and start_pos >= window_n >= lookback, so the lookback can't underflow.
  unsafe {
    if max_lookback as usize > window_n {
      // Only possible when the page's window is smaller than the configured
      // one. Such a lookback reaches before the page's state, where the full
      // window would hold zeros.
      decode_before_page_start(
        lookbacks,
        &latents[..lookbacks.len()],
        start_pos,
        window_buffer,
      );
    } else if min_lookback == max_lookback && min_lookback >= 4 {
      decode_with_constant_lookback_ge_4(
        min_lookback,
        &latents[..lookbacks.len()],
        start_pos,
        window_buffer,
      );
    } else {
      decode_general(
        lookbacks,
        &latents[..lookbacks.len()],
        start_pos,
        window_buffer,
      )
    }
  }

  let end_pos = start_pos + batch_n;
  *window_buffer_pos = end_pos;
  Ok(&window_buffer[start_pos - state_n..end_pos - state_n])
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::metadata::DeltaLookbackConfig;

  #[test]
  fn test_lookback_encode_decode() {
    let original_latents = {
      let mut res = vec![100_u32; 100];
      res[7] = 200;
      res[8] = 201;
      res[9] = 202;
      res[11] = 203;
      res[21] = 204;
      res[56] = 205;
      res
    };
    let config = DeltaLookbackConfig {
      window_n_log: 4,
      state_n_log: 3,
    };
    let window_n = config.window_n();
    assert_eq!(window_n, 16);
    let state_n = config.state_n();
    assert_eq!(state_n, 8);

    let mut cl_deltas = original_latents.clone(); // cl for constant lookback
    let mut deltas = original_latents.clone();
    let constant_lookbacks = vec![7 as DeltaLookback; deltas.len()];
    let lookbacks = choose_lookbacks(config, &original_latents);
    assert_eq!(
      lookbacks.len(),
      original_latents.len() - state_n
    );
    assert_eq!(lookbacks[0], 1); // 201 -> 200
    assert_eq!(lookbacks[2], 4); // 0 -> 0
    assert_eq!(lookbacks[13], 10); // 204 -> 203
    assert_eq!(lookbacks[48], 1); // 205 -> 0; 204 was outside window

    let cl_state = encode_in_place(config, &constant_lookbacks, &mut cl_deltas);
    let state = encode_in_place(config, &lookbacks, &mut deltas);
    assert_eq!(
      state,
      vec![100, 100, 100, 100, 100, 100, 100, 200]
    );

    // Encoding left junk deltas at the front,
    // but for decoding we need junk deltas at the end.
    let mut cl_deltas_to_decode = Vec::<u32>::new();
    let mut deltas_to_decode = Vec::<u32>::new();
    cl_deltas_to_decode.extend(&cl_deltas[state_n..]);
    deltas_to_decode.extend(&deltas[state_n..]);
    for _ in 0..state_n {
      cl_deltas_to_decode.push(1337);
      deltas_to_decode.push(1337);
    }

    let (mut cl_window_buffer, mut cl_pos) =
      new_window_buffer_and_pos(config, &cl_state, usize::MAX);
    let (mut window_buffer, mut pos) = new_window_buffer_and_pos(config, &state, usize::MAX);
    assert_eq!(pos, window_n);
    let cl_decoded = decode(
      config,
      &constant_lookbacks,
      &mut cl_pos,
      &mut cl_window_buffer,
      &cl_deltas_to_decode,
    );
    let decoded = decode(
      config,
      &lookbacks,
      &mut pos,
      &mut window_buffer,
      &deltas_to_decode,
    );
    assert_eq!(cl_decoded, Ok(original_latents.as_slice()));
    assert_eq!(cl_pos, window_n + original_latents.len());
    assert_eq!(decoded, Ok(original_latents.as_slice()));
    assert_eq!(pos, window_n + original_latents.len());
  }

  #[test]
  fn test_corrupt_lookbacks_do_not_panic() {
    let config = DeltaLookbackConfig {
      state_n_log: 0,
      window_n_log: 2,
    };
    let delta_state = vec![0_u32];
    let lookbacks = vec![5, 1, 1, 1];
    let latents = vec![1_u32, 2, 3, 4];
    let (mut window_buffer, mut pos) = new_window_buffer_and_pos(config, &delta_state, usize::MAX);
    let decoded = decode(
      config,
      &lookbacks,
      &mut pos,
      &mut window_buffer,
      &latents,
    );
    assert!(decoded.is_err());
  }

  #[test]
  fn test_page_window_n() {
    let config = DeltaLookbackConfig {
      window_n_log: 10,
      state_n_log: 2,
    };
    assert_eq!(
      page_window_n(config, &[0_u32; 4], 0),
      FULL_BATCH_N
    );
    assert_eq!(
      page_window_n(config, &[0_u32; 4], 100),
      FULL_BATCH_N
    );
    assert_eq!(page_window_n(config, &[0_u32; 4], 300), 300);
    assert_eq!(
      page_window_n(config, &[0_u32; 4], 1024),
      1024
    );
    assert_eq!(
      page_window_n(config, &[0_u32; 4], usize::MAX),
      1024
    );
    let small = DeltaLookbackConfig {
      window_n_log: 4,
      state_n_log: 0,
    };
    assert_eq!(page_window_n(small, &[0_u32], 0), 16);
    assert_eq!(page_window_n(small, &[0_u32], 1000), 16);
  }

  /// Decodes a page of `page_n` numbers batch by batch, as
  /// `PageLatentDecompressor::read_batch` does: each batch has
  /// `min(remaining, FULL_BATCH_N)` slots, the first batch's slots include the
  /// delta state, and each returned slice is appended whole.
  /// `window_page_n` is the page size used to size the window buffer.
  fn decode_page(
    config: DeltaLookbackConfig,
    page_n: usize,
    window_page_n: usize,
    state: &[u32],
    lookbacks: &[DeltaLookback],
    body: &[u32],
  ) -> PcoResult<Vec<u32>> {
    assert_eq!(body.len() + state.len(), page_n);
    // The delta latents sit at the front of the batch slots, followed by junk.
    let mut slots = body.to_vec();
    slots.resize(page_n, 1337);
    let (mut window_buffer, mut pos) = new_window_buffer_and_pos(config, state, window_page_n);
    let mut out = Vec::new();
    let mut lookbacks = lookbacks;
    let mut start = 0;
    while start < page_n {
      let batch_n = (page_n - start).min(FULL_BATCH_N);
      let batch = &slots[start..start + batch_n];
      let decoded = decode(
        config,
        &lookbacks[..lookbacks.len().min(batch_n)],
        &mut pos,
        &mut window_buffer,
        batch,
      )?;
      out.extend_from_slice(decoded);
      lookbacks = &lookbacks[lookbacks.len().min(batch_n)..];
      start += batch_n;
    }
    Ok(out)
  }

  /// A small page with a huge configured window gets a window buffer sized
  /// for the page, not for the window.
  #[test]
  fn test_small_page_window_buffer_is_bounded_by_page() {
    let config = DeltaLookbackConfig {
      window_n_log: 24,
      state_n_log: 0,
    };
    let (window_buffer, _) = new_window_buffer_and_pos(config, &[0_u64], 100);
    assert_eq!(window_buffer.len(), 2 * FULL_BATCH_N);
  }

  /// Decoding with the page-sized window matches decoding with the configured
  /// window, including lookbacks that reach before the page's state and
  /// across several batches.
  #[test]
  fn test_page_window_decodes_like_configured_window() {
    let config = DeltaLookbackConfig {
      window_n_log: 12,
      state_n_log: 2,
    };
    let state = [11_u32, 22, 33, 44];
    for page_n in [4, 5, 17, 300, 700, 3000] {
      let n_lookbacks = page_n - state.len();
      for max_lookback in [1, 4, 7, page_n as DeltaLookback, 4096] {
        let lookbacks: Vec<DeltaLookback> = (0..n_lookbacks)
          .map(|i| 1 + (i as DeltaLookback * 7919) % max_lookback)
          .collect();
        let latents: Vec<u32> = (0..n_lookbacks as u32).map(|i| i * 31 + 5).collect();
        let page = decode_page(
          config, page_n, page_n, &state, &lookbacks, &latents,
        )
        .unwrap();
        let full = decode_page(
          config,
          page_n,
          usize::MAX,
          &state,
          &lookbacks,
          &latents,
        )
        .unwrap();
        assert_eq!(page.len(), page_n);
        assert_eq!(&page[..state.len()], &state);
        assert_eq!(
          page, full,
          "page_n={} max_lookback={}",
          page_n, max_lookback
        );
      }
    }
  }
}

#[cfg(feature = "bench")]
mod micro {
  use divan::Bencher;

  use super::*;
  use crate::bench_utils::{uniform_latents, BENCH_N};
  use crate::metadata::DeltaLookbackConfig;

  // Interleaved subsequences: each latent's predecessor sits this far back, so
  // every lookback reaches the same distance into the window.
  const N_SUBSEQS: DeltaLookback = 16;

  #[divan::bench(types = [u8, u16, u32, u64], name = crate::bench_utils::arch_bench_name!("decode_in_place"))]
  fn decode<L: Latent>(bencher: Bencher) {
    bench_decode::<L>(bencher, vec![N_SUBSEQS; BENCH_N]);
  }

  /// Lookbacks that vary within each batch, so decoding can't treat them as a
  /// single lookback.
  #[divan::bench(types = [u8, u16, u32, u64], name = crate::bench_utils::arch_bench_name!("decode_varied"))]
  fn decode_varied<L: Latent>(bencher: Bencher) {
    let lookbacks = uniform_latents::<u32>(4)
      .into_iter()
      .map(|x| 1 + x as DeltaLookback)
      .collect();
    bench_decode::<L>(bencher, lookbacks);
  }

  fn bench_decode<L: Latent>(bencher: Bencher, lookbacks: Vec<DeltaLookback>) {
    let config = DeltaLookbackConfig {
      window_n_log: 8,
      state_n_log: 0,
    };
    let latents = uniform_latents::<L>(L::BITS);
    let (mut window_buffer, mut pos) = new_window_buffer_and_pos::<L>(config, &[], usize::MAX);

    bencher
      .counter(divan::counter::ItemsCount::new(BENCH_N))
      .bench_local(|| {
        for (batch_idx, batch) in latents.chunks(FULL_BATCH_N).enumerate() {
          let start = batch_idx * FULL_BATCH_N;
          super::decode(
            config,
            &lookbacks[start..start + batch.len()],
            &mut pos,
            &mut window_buffer,
            batch,
          )
          .unwrap();
        }
      });
  }
}
