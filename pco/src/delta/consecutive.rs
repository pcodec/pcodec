use crate::data_types::Latent;

fn first_order_encode_consecutive_in_place<L: Latent>(latents: &mut [L]) {
  // Process backward in fixed-size chunks, staging the shifted predecessors in
  // a stack array so the subtraction loop has no loop-carried dependency and
  // LLVM can auto-vectorize it with SIMD.
  const CHUNK: usize = 32;
  let mut rest = latents;
  while rest.len() > CHUNK {
    let split = rest.len() - CHUNK;
    let mut prev = [L::ZERO; CHUNK];
    prev.copy_from_slice(&rest[split - 1..rest.len() - 1]);
    let (head, tail) = rest.split_at_mut(split);
    for (cur, p) in tail.iter_mut().zip(prev) {
      *cur = cur.wrapping_sub(p);
    }
    rest = head;
  }
  for i in (1..rest.len()).rev() {
    rest[i] = rest[i].wrapping_sub(rest[i - 1]);
  }
}

// Used for a single page, so we return the delta moments.
// All encode in place functions leave junk data (`order`
// latents in this case) at the front of the latents.
// Using the front instead of the back is preferable because it makes the lookback
// encode function simpler and faster.
#[inline(never)]
pub fn encode_in_place<L: Latent>(order: usize, mut latents: &mut [L]) -> Vec<L> {
  // TODO this function could be made faster by doing all steps on mini batches
  // of ~512 at a time
  let mut page_moments = Vec::with_capacity(order);
  for _ in 0..order {
    page_moments.push(latents.first().copied().unwrap_or(L::ZERO));

    first_order_encode_consecutive_in_place(latents);
    let truncated_start = latents.len().min(1);
    latents = &mut latents[truncated_start..];
  }
  super::toggle_center_in_place(latents);

  page_moments
}

fn first_order_decode_consecutive_in_place<L: Latent>(moment: &mut L, latents: &mut [L]) {
  for delta in latents.iter_mut() {
    let tmp = *delta;
    *delta = *moment;
    *moment = moment.wrapping_add(tmp);
  }
}

// used for a single batch, so we mutate the delta moments
#[inline(never)]
pub fn decode_in_place<'a, L: Latent>(delta_moments: &mut [L], latents: &'a mut [L]) -> &'a [L] {
  super::toggle_center_in_place(latents);
  for moment in delta_moments.iter_mut().rev() {
    first_order_decode_consecutive_in_place(moment, latents);
  }
  latents
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn test_consecutive_encode_decode() {
    let orig_latents: Vec<u32> = vec![2, 2, 1, u32::MAX, 0];
    let mut deltas = orig_latents.clone();
    let order = 2;
    let mut moments = encode_in_place(order, &mut deltas);

    // Encoding left junk deltas at the front,
    // but for decoding we need junk deltas at the end.
    let mut deltas_to_decode = Vec::new();
    deltas_to_decode.extend(&deltas[order..]);
    for _ in 0..order {
      deltas_to_decode.push(1337);
    }
    let mut deltas = deltas_to_decode;

    // decode in two parts to show we keep state properly
    decode_in_place(&mut moments, &mut deltas[..3]);
    assert_eq!(&deltas[..3], &orig_latents[..3]);

    decode_in_place(&mut moments, &mut deltas[3..]);
    assert_eq!(&deltas[3..5], &orig_latents[3..5]);
  }

  fn check_round_trip<L: Latent>() {
    for order in 1..=3 {
      for &len in &[0_usize, 1, 2, 3, 31, 32, 33, 63, 64, 65, 100] {
        let orig: Vec<L> = (0..len)
          .map(|i| L::from_u64((i as u64).wrapping_mul(2654435761) ^ (i as u64)))
          .collect();
        let mut deltas = orig.clone();
        let mut moments = encode_in_place(order, &mut deltas);

        let keep = len.saturating_sub(order);
        let mut to_decode = Vec::with_capacity(len);
        to_decode.extend_from_slice(&deltas[len - keep..]);
        to_decode.resize(len, L::ZERO);
        decode_in_place(&mut moments, &mut to_decode);
        assert_eq!(to_decode, orig, "order={order}, len={len}");
      }
    }
  }

  #[test]
  fn test_consecutive_encode_decode_chunk_boundaries() {
    check_round_trip::<u8>();
    check_round_trip::<u16>();
    check_round_trip::<u32>();
    check_round_trip::<u64>();
  }
}

#[cfg(feature = "bench")]
mod micro {
  use divan::Bencher;

  use super::*;
  use crate::bench_utils::{uniform_latents, BENCH_N};
  use crate::constants::FULL_BATCH_N;

  #[divan::bench(types = [u8, u16, u32, u64], args = [1, 3], name = crate::bench_utils::arch_bench_name!("decode_in_place"))]
  fn decode_in_place<L: Latent>(bencher: Bencher, order: usize) {
    let mut latents = uniform_latents::<L>(L::BITS);
    let mut moments = vec![L::ZERO; order];
    bencher
      .counter(divan::counter::ItemsCount::new(BENCH_N))
      .bench_local(|| {
        for batch in latents.chunks_mut(FULL_BATCH_N) {
          super::decode_in_place(&mut moments, batch);
        }
      });
  }
}
