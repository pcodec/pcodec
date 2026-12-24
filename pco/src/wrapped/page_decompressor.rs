use std::cmp::min;
use std::marker::PhantomData;
use std::mem::{self, MaybeUninit};
use std::ops::Range;

use better_io::BetterBufRead;

use crate::bit_reader::BitReaderBuilder;
use crate::chunk_latent_decompressor::DynChunkLatentDecompressor;
use crate::constants::{FULL_BATCH_N, MAX_BATCH_LATENT_VAR_SIZE, MAX_ENTRIES, OVERSHOOT_PADDING};
use crate::data_types::number_priv::NumberPriv;
use crate::data_types::Number;
use crate::dyn_slices::{DynLatentSlice, DynNumberDst};
use crate::errors::{PcoError, PcoResult};
use crate::macros::{match_latent_enum, match_number_enum};
use crate::metadata::page::PageMeta;
use crate::metadata::per_latent_var::PerLatentVar;
use crate::page_latent_decompressor::{DynPageLatentDecompressor, PageLatentDecompressor};
use crate::progress::Progress;
use crate::scratch::{DecompressorScratch, DecompressorScratchInner, LatentDecompressorScratch};
use crate::wrapped::chunk_decompressor::ChunkDecompressorInner;

pub(crate) struct PageDecompressorState<R: BetterBufRead> {
  reader_builder: BitReaderBuilder<R>,
  n_remaining: usize,
  latent_decompressors: PerLatentVar<DynPageLatentDecompressor>,
}

/// Holds metadata about a page and supports decompression.
pub struct PageDecompressor<'a, T: Number, R: BetterBufRead> {
  cd: &'a ChunkDecompressorInner,
  scratch: &'a mut DecompressorScratch,
  state: PageDecompressorState<R>,
  phantom: PhantomData<T>,
}

fn make_latent_decompressors(
  cd: &ChunkDecompressorInner,
  page_meta: &PageMeta,
  n: usize,
) -> PcoResult<PerLatentVar<DynPageLatentDecompressor>> {
  let n_in_body = n.saturating_sub(cd.n_latents_per_delta_state());
  cd.per_latent_var
    .as_ref()
    .zip_exact(page_meta.per_latent_var.as_ref())
    .map_result(|_key, (dyn_cld, page_latent_var_meta)| {
      let state = match_latent_enum!(
        &dyn_cld,
        DynChunkLatentDecompressor<L>(cld) => {
          let delta_state = page_latent_var_meta
            .delta_state
            .downcast_ref::<L>()
            .unwrap()
            .clone();

          if cld.n_bins == 0 && n_in_body > 0 {
            return Err(PcoError::corruption(format!(
              "unable to decompress chunk with no bins and {} latents",
              n_in_body
            )));
          }

          let pld = PageLatentDecompressor::new(
            page_latent_var_meta.ans_final_state_idxs,
            &cld.delta_encoding,
            delta_state,
            n,
          );
          DynPageLatentDecompressor::new(pld)
        }
      );
      Ok(state)
    })
}

impl<R: BetterBufRead> PageDecompressorState<R> {
  pub(crate) fn new(src: R, cd: &ChunkDecompressorInner, n: usize) -> PcoResult<Self> {
    if n > MAX_ENTRIES {
      return Err(PcoError::invalid_argument(format!(
        "page length {n} exceeds the chunk limit of {MAX_ENTRIES}",
      )));
    }
    let mut reader_builder = BitReaderBuilder::new(src);
    let page_meta = reader_builder.with_reader(
      cd.meta.exact_page_meta_size() + OVERSHOOT_PADDING,
      |reader| unsafe { PageMeta::read_from(reader, &cd.meta) },
    )?;

    let latent_decompressors = make_latent_decompressors(cd, &page_meta, n)?;

    // we don't store the whole ChunkMeta because it can get large due to bins
    Ok(Self {
      reader_builder,
      n_remaining: n,
      latent_decompressors,
    })
  }
}

// We keep this out of line so that it does not bloat the batch loop, which
// matters for datasets without delta latents.
#[inline(never)]
fn read_delta<R: BetterBufRead>(
  reader_builder: &mut BitReaderBuilder<R>,
  limit: usize,
  cd: &ChunkDecompressorInner,
  dyn_pld: &mut DynPageLatentDecompressor,
  scratch: &mut DecompressorScratchInner,
) -> PcoResult<()> {
  reader_builder.with_reader(MAX_BATCH_LATENT_VAR_SIZE, |reader| unsafe {
    match_latent_enum!(
      dyn_pld,
      DynPageLatentDecompressor<L>(pld) => {
        // Delta latents only line up with pre-delta length of the other
        // latents.
        // We never apply delta encoding to delta latents, so we just
        // skip straight to the pre-delta routine.
        pld.read_batch_pre_delta(
          reader,
          limit,
          cd.per_latent_var.delta.as_ref().unwrap().downcast_ref::<L>().unwrap(),
          &mut scratch.delta,
        );
      }
    );
    Ok(())
  })
}

// This runs once per page, so we keep it out of the batch loop.
#[inline(never)]
fn drain_page_end<R: BetterBufRead>(reader_builder: &mut BitReaderBuilder<R>) -> PcoResult<()> {
  reader_builder.with_reader(1, |reader| {
    reader.drain_empty_byte("expected trailing bits at end of page to be empty")
  })
}

// This runs once or twice per batch, so we inline it explicitly rather than
// leaving it to codegen unit placement, which varies between builds.
#[inline(always)]
fn read_primary_or_secondary<'a, R: BetterBufRead>(
  reader_builder: &mut BitReaderBuilder<R>,
  delta_scratch: &mut LatentDecompressorScratch,
  n_remaining: usize,
  dyn_cld: &'a DynChunkLatentDecompressor,
  dyn_pld: &'a mut DynPageLatentDecompressor,
  scratch: &'a mut LatentDecompressorScratch,
) -> PcoResult<DynLatentSlice<'a>> {
  reader_builder.with_reader(MAX_BATCH_LATENT_VAR_SIZE, |reader| unsafe {
    match_latent_enum!(
      dyn_pld,
      DynPageLatentDecompressor<L>(pld) => {
        let cld = dyn_cld.downcast_ref::<L>().unwrap();
        pld.read_batch(
          reader,
          &delta_scratch.latents,
          n_remaining,
          cld,
          scratch,
        )
      }
    )
  })
}

impl<R: BetterBufRead> PageDecompressorState<R> {
  fn read_batch(
    &mut self,
    cd: &ChunkDecompressorInner,
    range: Range<usize>,
    scratch: &mut DecompressorScratchInner,
    dst: &mut DynNumberDst,
  ) -> PcoResult<()> {
    let batch_n = range.len();
    let n_remaining = self.n_remaining;

    // DELTA LATENTS
    if let Some(dyn_pld) = self.latent_decompressors.delta.as_mut() {
      let limit = min(
        n_remaining.saturating_sub(cd.n_latents_per_delta_state()),
        batch_n,
      );
      read_delta(
        &mut self.reader_builder,
        limit,
        cd,
        dyn_pld,
        scratch,
      )?;
    }

    // PRIMARY AND SECONDARY LATENTS
    let primary = read_primary_or_secondary(
      &mut self.reader_builder,
      &mut scratch.delta,
      n_remaining,
      &cd.per_latent_var.primary,
      &mut self.latent_decompressors.primary,
      &mut scratch.primary,
    )?;

    let secondary = match self.latent_decompressors.secondary.as_mut() {
      Some(dyn_pld) => Some(read_primary_or_secondary(
        &mut self.reader_builder,
        &mut scratch.delta,
        n_remaining,
        cd.per_latent_var.secondary.as_ref().unwrap(),
        dyn_pld,
        &mut scratch.secondary,
      )?),
      None => None,
    };

    match_number_enum!(
      dst,
      DynNumberDst<T>(dst) => {
        T::join_latents(
          &cd.meta.mode,
          primary,
          secondary,
          &mut dst[range],
        )?;
      }
    );

    self.n_remaining -= batch_n;
    if self.n_remaining == 0 {
      drain_page_end(&mut self.reader_builder)?;
    }

    Ok(())
  }

  pub fn read(
    &mut self,
    cd: &ChunkDecompressorInner,
    scratch: &mut DecompressorScratch,
    mut dst: DynNumberDst,
  ) -> PcoResult<Progress> {
    let n_remaining = self.n_remaining;
    let dst_len = dst.len();
    if !dst_len.is_multiple_of(FULL_BATCH_N) && dst_len < n_remaining {
      return Err(PcoError::invalid_argument(format!(
        "num_dst's length must either be a multiple of {} or be \
         at least the count of numbers remaining ({} < {})",
        FULL_BATCH_N, dst_len, n_remaining,
      )));
    }

    let n_to_process = min(dst_len, self.n_remaining);

    let mut n_processed = 0;
    while n_processed < n_to_process {
      let dst_batch_end = min(n_processed + FULL_BATCH_N, n_to_process);
      self.read_batch(
        cd,
        n_processed..dst_batch_end,
        &mut scratch.0,
        &mut dst,
      )?;
      n_processed = dst_batch_end;
    }

    Ok(Progress {
      n_processed,
      finished: self.n_remaining == 0,
    })
  }

  pub fn into_src(self) -> R {
    self.reader_builder.into_inner()
  }
}

impl<'a, T: Number, R: BetterBufRead> PageDecompressor<'a, T, R> {
  #[inline(never)]
  pub(crate) fn new(
    src: R,
    cd: &'a ChunkDecompressorInner,
    n: usize,
    scratch: &'a mut DecompressorScratch,
  ) -> PcoResult<Self> {
    let state = PageDecompressorState::new(src, cd, n)?;
    Ok(Self {
      cd,
      scratch,
      state,
      phantom: PhantomData,
    })
  }

  /// Reads the next decompressed numbers into the destination, returning
  /// progress into the page and advancing along the compressed data.
  ///
  /// Will return an error if corruptions or insufficient data are found.
  ///
  /// `dst` must have length either a multiple of
  /// [`FULL_BATCH_N`][crate::FULL_BATCH_N] or be at least the count
  /// of numbers remaining in the page.
  #[inline]
  pub fn read(&mut self, dst: &mut [T]) -> PcoResult<Progress> {
    // safety: this only ever writes initialized values
    unsafe {
      self.read_uninit(mem::transmute::<
        &mut [T],
        &mut [MaybeUninit<T>],
      >(dst))
    }
  }

  /// Like [`read`][Self::read], but writes into a possibly uninitialized
  /// destination.
  ///
  /// Every element Pco reports as processed in the returned [`Progress`] has
  /// been initialized.
  pub fn read_uninit(&mut self, dst: &mut [MaybeUninit<T>]) -> PcoResult<Progress> {
    self
      .state
      .read(self.cd, self.scratch, DynNumberDst::new(dst))
  }

  /// Returns the rest of the compressed data source.
  pub fn into_src(self) -> R {
    self.state.into_src()
  }
}
