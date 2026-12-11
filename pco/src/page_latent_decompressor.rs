use std::fmt::Debug;
use std::mem::MaybeUninit;

use crate::ans::AnsState;
use crate::bit_reader::BitReader;
use crate::chunk_latent_decompressor::ChunkLatentDecompressor;
use crate::constants::{Bitlen, ANS_INTERLEAVING, FULL_BATCH_N};
use crate::data_types::Latent;
use crate::dyn_slices::DynLatentSlice;
use crate::errors::PcoResult;
use crate::macros::define_latent_enum;
use crate::metadata::delta_encoding::LatentVarDeltaEncoding;
use crate::scratch::{LatentDecompressorScratch, UniversalScratchArray};
use crate::{bit_reader, delta};

#[inline(never)]
unsafe fn read_offsets<L: Latent, const READ_BYTES: usize>(
  reader: &mut BitReader,
  offset_bits_csum: &[u32],
  offset_bits: &[u32],
  latents: &mut [L],
  n: usize,
) {
  debug_assert!(n >= 1, "read_offsets requires n >= 1");
  let base_bit_idx = reader.bit_idx();
  let src = reader.src;
  for i in 0..n {
    let offset_bits = offset_bits[i];
    let offset_bits_csum = offset_bits_csum[i];
    let bit_idx = base_bit_idx as Bitlen + offset_bits_csum;
    let byte_idx = bit_idx / 8;
    let bits_past_byte = bit_idx % 8;
    let offset = bit_reader::read_uint_at::<L, READ_BYTES>(
      src,
      byte_idx as usize,
      bits_past_byte,
      offset_bits,
    );

    latents[i] = latents[i].wrapping_add(offset);
  }

  let final_bit_idx = base_bit_idx + offset_bits_csum[n - 1] as usize + offset_bits[n - 1] as usize;
  reader.stale_byte_idx = final_bit_idx / 8;
  reader.bits_past_byte = final_bit_idx as Bitlen % 8;
}

// Here we do something very strange to ensure vectorization of
// decompress_offsets on aarch64: we force specializations to be exported by the
// pco compiled library, as opposed to downstream compilation units. I'm not
// sure why this changes vectorization rules, but it's a significant speedup.
macro_rules! force_export {
  ($name: ident, $l: ty, $rb: literal) => {
    #[used]
    static $name: unsafe fn(&mut BitReader, &[u32], &[u32], &mut [$l], usize) =
      read_offsets::<$l, $rb>;
  };
}
force_export!(_FORCE_EXPORT_U8_4, u8, 4);
force_export!(_FORCE_EXPORT_U16_4, u16, 4);
force_export!(_FORCE_EXPORT_U32_4, u32, 4);
force_export!(_FORCE_EXPORT_U32_8, u32, 8);
force_export!(_FORCE_EXPORT_U64_4, u64, 4);
force_export!(_FORCE_EXPORT_U64_8, u64, 8);

// this is entirely state - any precomputed information is in the ChunkLatentDecompressor
#[derive(Clone, Debug)]
pub struct PageLatentDecompressor<L: Latent> {
  ans_state_idxs: [AnsState; ANS_INTERLEAVING],
  delta_state: Vec<L>,
  delta_state_pos: usize,
}

impl<L: Latent> PageLatentDecompressor<L> {
  pub fn new(
    ans_final_state_idxs: [AnsState; ANS_INTERLEAVING],
    delta_encoding: &LatentVarDeltaEncoding,
    stored_delta_state: Vec<L>,
  ) -> Self {
    let (working_delta_state, delta_state_pos) =
      delta::new_buffer_and_pos(delta_encoding, stored_delta_state);

    Self {
      ans_state_idxs: ans_final_state_idxs,
      delta_state: working_delta_state,
      delta_state_pos,
    }
  }

  // This implementation handles only a full batch, but is faster.
  // Returns the total number of offset bits in the batch.
  #[inline(never)]
  unsafe fn read_full_ans_symbols(
    &mut self,
    reader: &mut BitReader,
    cld: &ChunkLatentDecompressor<L>,
    scratch: &mut LatentDecompressorScratch,
  ) -> Bitlen {
    // At each iteration, this loads a single u64 and has all ANS decoders
    // read a single symbol from it.
    // Therefore it requires that ANS_INTERLEAVING * MAX_BITS_PER_ANS <= 57.
    // Additionally, we're unpacking all ANS states using the fact that
    // ANS_INTERLEAVING == 4.
    let src = reader.src;
    let scratch_offset_bits_csum = &mut scratch.offset_bits_csum;
    let scratch_offset_bits = &mut scratch.offset_bits;
    let scratch_latents = scratch.latents.downcast_mut::<L>();
    let mut stale_byte_idx = reader.stale_byte_idx;
    let mut bits_past_byte = reader.bits_past_byte;
    let mut offset_bit_idx = 0;
    let [mut state_idx_0, mut state_idx_1, mut state_idx_2, mut state_idx_3] = self.ans_state_idxs;
    let ans_nodes = cld.decoder.nodes.as_slice();
    let lowers = cld.state_lowers.as_slice();
    for base_i in (0..FULL_BATCH_N).step_by(ANS_INTERLEAVING) {
      stale_byte_idx += bits_past_byte as usize / 8;
      bits_past_byte %= 8;
      let packed = bit_reader::u64_at(src, stale_byte_idx);
      // I hate that I have to do this with a macro, but it gives a serious
      // performance gain. If I use a [AnsState; 4] for the state_idxs instead
      // of separate identifiers, it tries to repeatedly load and write to
      // the array instead of keeping the states in registers.
      macro_rules! handle_single_symbol {
        ($j: expr, $state_idx: ident) => {
          let i = base_i + $j;
          let node = ans_nodes.get_unchecked($state_idx as usize);
          let bits_to_read = node.bits_to_read as Bitlen;
          let ans_val = (packed >> bits_past_byte) as AnsState & ((1 << bits_to_read) - 1);
          let lower = *lowers.get_unchecked($state_idx as usize);
          let offset_bits = node.offset_bits as Bitlen;
          *scratch_offset_bits_csum.get_unchecked_mut(i) = offset_bit_idx;
          *scratch_offset_bits.get_unchecked_mut(i) = offset_bits;
          scratch_latents.get_unchecked_mut(i).write(lower);
          bits_past_byte += bits_to_read;
          offset_bit_idx += offset_bits;
          $state_idx = node.next_state_idx_base as AnsState + ans_val;
        };
      }
      handle_single_symbol!(0, state_idx_0);
      handle_single_symbol!(1, state_idx_1);
      handle_single_symbol!(2, state_idx_2);
      handle_single_symbol!(3, state_idx_3);
    }

    reader.stale_byte_idx = stale_byte_idx;
    reader.bits_past_byte = bits_past_byte;
    self.ans_state_idxs = [state_idx_0, state_idx_1, state_idx_2, state_idx_3];
    offset_bit_idx
  }

  // This implementation handles arbitrary batch size and looks simpler, but is
  // slower, so we only use it at the end of the page.
  // Returns the total number of offset bits in the batch.
  #[inline(never)]
  unsafe fn read_ans_symbols(
    &mut self,
    reader: &mut BitReader,
    batch_n: usize,
    cld: &ChunkLatentDecompressor<L>,
    scratch: &mut LatentDecompressorScratch,
  ) -> Bitlen {
    let src = reader.src;
    let scratch_offset_bits_csum = &mut scratch.offset_bits_csum;
    let scratch_offset_bits = &mut scratch.offset_bits;
    let scratch_latents = scratch.latents.downcast_mut::<L>();
    let mut stale_byte_idx = reader.stale_byte_idx;
    let mut bits_past_byte = reader.bits_past_byte;
    let mut offset_bit_idx = 0;
    let mut state_idxs = self.ans_state_idxs;
    for i in 0..batch_n {
      let j = i % ANS_INTERLEAVING;
      let state_idx = state_idxs[j] as usize;
      stale_byte_idx += bits_past_byte as usize / 8;
      bits_past_byte %= 8;
      let packed = bit_reader::u64_at(src, stale_byte_idx);
      let node = cld.decoder.nodes.get_unchecked(state_idx);
      let bits_to_read = node.bits_to_read as Bitlen;
      let ans_val = (packed >> bits_past_byte) as AnsState & ((1 << bits_to_read) - 1);
      let lower = *cld.state_lowers.get_unchecked(state_idx);
      let offset_bits = node.offset_bits as Bitlen;
      *scratch_offset_bits_csum.get_unchecked_mut(i) = offset_bit_idx;
      *scratch_offset_bits.get_unchecked_mut(i) = offset_bits;
      scratch_latents.get_unchecked_mut(i).write(lower);
      bits_past_byte += bits_to_read;
      offset_bit_idx += offset_bits;
      state_idxs[j] = node.next_state_idx_base as AnsState + ans_val;
    }

    reader.stale_byte_idx = stale_byte_idx;
    reader.bits_past_byte = bits_past_byte;
    self.ans_state_idxs = state_idxs;
    offset_bit_idx
  }

  // If hits a corruption, it returns an error and leaves reader and self unchanged.
  // May contaminate dst.
  // By contract, always fills FULL_BATCH_N of the appropriate type in scratch.latents.
  pub unsafe fn read_batch_pre_delta(
    &mut self,
    reader: &mut BitReader,
    batch_n: usize,
    cld: &ChunkLatentDecompressor<L>,
    scratch: &mut LatentDecompressorScratch,
  ) {
    assert!(batch_n <= FULL_BATCH_N);
    let mut bytes_per_offset = cld.bytes_per_offset;
    if batch_n == 0 {
      scratch
        .latents
        .downcast_mut::<L>()
        .fill(MaybeUninit::new(L::ZERO));
      // exit early because there are no offsets and read_offsets can't deal
      return;
    } else if cld.n_bins > 1 {
      let total_offset_bits = if batch_n == FULL_BATCH_N {
        self.read_full_ans_symbols(reader, cld, scratch)
      } else {
        let total_offset_bits = self.read_ans_symbols(reader, batch_n, cld, scratch);
        scratch.latents.downcast_mut::<L>()[batch_n..].fill(MaybeUninit::new(cld.state_lowers[0]));
        total_offset_bits
      };

      if total_offset_bits == 0 {
        bytes_per_offset = 0;
      }
    } else {
      // We have already set offset bits to the only possible value in scratch
      // initialization, so we only need to fill the latents (lowers).
      scratch
        .latents
        .downcast_mut::<L>()
        .fill(MaybeUninit::new(cld.state_lowers[0]));
    }

    // We want to read the offsets for each latent type as fast as possible.
    // Depending on the number of bits per offset, we can read them in
    // different chunk sizes. We use the smallest chunk size that can hold
    // the maximum possible offset.
    // The matching is intentionally verbose to make it clear how different
    // latent types are handled.
    // Note: Providing a 2 byte read appears to degrade performance for 16-bit
    // latents.
    macro_rules! specialized_read_offsets {
      ($rb: literal) => {
        read_offsets::<L, $rb>(
          reader,
          &scratch.offset_bits_csum.0,
          &scratch.offset_bits.0,
          scratch.latents.downcast_init_mut::<L>(),
          batch_n,
        )
      };
    }
    match (bytes_per_offset, L::BITS) {
      (0, _) => (),
      (1..=4, 8) => specialized_read_offsets!(4),
      (1..=4, 16) => specialized_read_offsets!(4),
      (1..=4, 32) => specialized_read_offsets!(4),
      (5..=8, 32) => specialized_read_offsets!(8),
      (1..=4, 64) => specialized_read_offsets!(4),
      (5..=8, 64) => specialized_read_offsets!(8),
      (9..=15, 64) => specialized_read_offsets!(15),
      _ => panic!(
        "[PageLatentDecompressor] {} byte read not supported for {}-bit Latents",
        bytes_per_offset,
        L::BITS
      ),
    }
  }

  // Returns the decoded latents for this batch, which may live in either
  // scratch.latents or the delta state.
  pub unsafe fn read_batch<'a>(
    &'a mut self,
    reader: &mut BitReader,
    delta_latents: &UniversalScratchArray,
    n_remaining_in_page: usize,
    cld: &ChunkLatentDecompressor<L>,
    scratch: &'a mut LatentDecompressorScratch,
  ) -> PcoResult<DynLatentSlice<'a>> {
    let n_remaining_pre_delta =
      n_remaining_in_page.saturating_sub(cld.delta_encoding.n_latents_per_state());
    let pre_delta_len = FULL_BATCH_N.min(n_remaining_pre_delta);
    self.read_batch_pre_delta(reader, pre_delta_len, cld, scratch);
    let dst_len = n_remaining_in_page.min(FULL_BATCH_N);
    let dst = &mut scratch.latents.downcast_init_mut::<L>()[..dst_len];

    let latents = delta::decode(
      &cld.delta_encoding,
      delta_latents,
      &mut self.delta_state_pos,
      &mut self.delta_state,
      dst,
    )?;

    Ok(DynLatentSlice::new(latents))
  }
}

define_latent_enum!(
  #[derive()]
  pub DynPageLatentDecompressor(PageLatentDecompressor)
);

#[cfg(feature = "bench")]
mod micro {
  use divan::Bencher;
  use rand_xoshiro::rand_core::{RngCore, SeedableRng};
  use rand_xoshiro::Xoroshiro128PlusPlus;

  use super::*;
  use crate::bench_utils::{BENCH_BATCHES, BENCH_N};
  use crate::constants::{Weight, OVERSHOOT_PADDING};
  use crate::metadata::Bin;

  const ANS_SIZE_LOG: Bitlen = 10;
  const ANS_BINS: usize = 64;

  // All bitstreams are valid for ANS decoding.
  fn random_page_body(n_bits: usize) -> Vec<u8> {
    let mut rng = Xoroshiro128PlusPlus::seed_from_u64(0);
    (0..n_bits.div_ceil(8) + OVERSHOOT_PADDING)
      .map(|_| rng.next_u64() as u8)
      .collect()
  }

  fn reader(src: &[u8]) -> BitReader<'_> {
    BitReader::new(src, src.len() - OVERSHOOT_PADDING, 0)
  }

  fn pld<L: Latent>() -> PageLatentDecompressor<L> {
    PageLatentDecompressor::new(
      [0; ANS_INTERLEAVING],
      &LatentVarDeltaEncoding::NoOp,
      Vec::new(),
    )
  }

  /// Bins whose weights vary, so that the decode table's symbols cost
  /// different numbers of bits the way a real chunk's would.
  fn ans_cld<L: Latent>() -> ChunkLatentDecompressor<L> {
    let mut bins = (0..ANS_BINS)
      .map(|i| Bin {
        weight: 1 << (i % 4),
        lower: L::from_u64(i as u64),
        offset_bits: 0,
      })
      .collect::<Vec<_>>();
    let assigned = bins.iter().map(|bin| bin.weight).sum::<Weight>();
    bins[0].weight += (1 << ANS_SIZE_LOG) - assigned;
    ChunkLatentDecompressor::new(
      ANS_SIZE_LOG,
      &bins,
      LatentVarDeltaEncoding::NoOp,
    )
    .unwrap()
  }

  #[divan::bench(types = [u8, u16, u32, u64], name = crate::bench_utils::arch_bench_name!("read_full_ans_symbols"))]
  fn read_full_ans_symbols<L: Latent + 'static>(bencher: Bencher) {
    // Worst case is one symbol per table entry's widest read.
    let src = random_page_body(BENCH_N * ANS_SIZE_LOG as usize);
    bencher
      .counter(divan::counter::ItemsCount::new(BENCH_N))
      .with_inputs(|| {
        let cld = ans_cld::<L>();
        let scratch = LatentDecompressorScratch::default();
        (reader(&src), pld::<L>(), cld, scratch)
      })
      .bench_local_refs(|(reader, pld, cld, scratch)| unsafe {
        for _ in 0..BENCH_BATCHES {
          pld.read_full_ans_symbols(reader, cld, scratch);
        }
      });
  }

  /// A single bin means no ANS, so the page body is nothing but offsets and
  /// the decompressor's scratch is prefilled with this bin's widths.
  fn offset_cld<L: Latent>(n_bits: Bitlen) -> ChunkLatentDecompressor<L> {
    let bins = vec![Bin {
      weight: 1,
      lower: L::ZERO,
      offset_bits: n_bits,
    }];
    ChunkLatentDecompressor::new(0, &bins, LatentVarDeltaEncoding::NoOp).unwrap()
  }

  fn bench_read_offsets<L: Latent, const READ_BYTES: usize>(bencher: Bencher, n_bits: Bitlen) {
    let src = random_page_body(BENCH_N * n_bits as usize);
    bencher
      .counter(divan::counter::ItemsCount::new(BENCH_N))
      .with_inputs(|| {
        let cld = offset_cld::<L>(n_bits);
        let mut scratch = LatentDecompressorScratch::default();
        cld.adapt_scratch(&mut scratch);
        (reader(&src), scratch)
      })
      .bench_local_refs(|(reader, scratch)| unsafe {
        for _ in 0..BENCH_BATCHES {
          read_offsets::<L, READ_BYTES>(
            reader,
            &scratch.offset_bits_csum.0,
            &scratch.offset_bits.0,
            scratch.latents.downcast_init_mut::<L>(),
            FULL_BATCH_N,
          );
        }
      });
  }

  #[divan::bench(name = crate::bench_utils::arch_bench_name!("read_offsets_u8_4"))]
  fn read_offsets_u8_4(bencher: Bencher) {
    bench_read_offsets::<u8, 4>(bencher, 8);
  }

  #[divan::bench(name = crate::bench_utils::arch_bench_name!("read_offsets_u16_4"))]
  fn read_offsets_u16_4(bencher: Bencher) {
    bench_read_offsets::<u16, 4>(bencher, 16);
  }

  #[divan::bench(name = crate::bench_utils::arch_bench_name!("read_offsets_u32_4"))]
  fn read_offsets_u32_4(bencher: Bencher) {
    bench_read_offsets::<u32, 4>(bencher, 20);
  }

  #[divan::bench(name = crate::bench_utils::arch_bench_name!("read_offsets_u32_8"))]
  fn read_offsets_u32_8(bencher: Bencher) {
    bench_read_offsets::<u32, 8>(bencher, 32);
  }

  #[divan::bench(name = crate::bench_utils::arch_bench_name!("read_offsets_u64_4"))]
  fn read_offsets_u64_4(bencher: Bencher) {
    bench_read_offsets::<u64, 4>(bencher, 20);
  }

  #[divan::bench(name = crate::bench_utils::arch_bench_name!("read_offsets_u64_8"))]
  fn read_offsets_u64_8(bencher: Bencher) {
    bench_read_offsets::<u64, 8>(bencher, 40);
  }

  #[divan::bench(name = crate::bench_utils::arch_bench_name!("read_offsets_u64_15"))]
  fn read_offsets_u64_15(bencher: Bencher) {
    bench_read_offsets::<u64, 15>(bencher, 64);
  }
}
