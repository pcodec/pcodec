#![allow(clippy::missing_safety_doc)]

use std::mem::MaybeUninit;
use std::panic::{catch_unwind, AssertUnwindSafe};

use libc::{c_uchar, c_uint, c_void, size_t};

use crate::PcoError::PcoInvalidType;
use pco::data_types::{Number, NumberType};
use pco::standalone::guarantee;
use pco::{match_number_enum, ChunkConfig, PagingSpec};

#[repr(C)]
pub enum PcoError {
  PcoSuccess,
  PcoInvalidType,
  // TODO split this into the actual error kinds
  PcoCompressionError,
  PcoDecompressionError,
}

/// Configuration for compression, passed by the caller.
///
/// Only `compression_level` and `paging_spec` are supported for now; other
/// fields can be added later without breaking the ABI.
#[repr(C)]
pub struct PcoChunkConfig {
  /// Compression level 0–12 (default 8).
  pub compression_level: c_uint,
  /// Maximum number of elements per page.
  /// Set to 0 to use the library default (2^18 = 262144).
  pub max_page_n: size_t,
}

impl Default for PcoChunkConfig {
  fn default() -> Self {
    Self {
      compression_level: 8,
      max_page_n: 0,
    }
  }
}

impl PcoChunkConfig {
  fn to_chunk_config(&self) -> ChunkConfig {
    let paging_spec = if self.max_page_n == 0 {
      PagingSpec::default()
    } else {
      PagingSpec::EqualPagesUpTo(self.max_page_n)
    };
    ChunkConfig::default()
      .with_compression_level(self.compression_level as usize)
      .with_paging_spec(paging_spec)
      .with_enable_8_bit(true)
  }
}

// ---------------------------------------------------------------------------
// Caller-allocates API (thread-safe, no Rust heap ownership)
//
// Pattern:
//   1. Call pco_standalone_guarantee_file_size(n, dtype) to learn the maximum
//      output size.
//   2. Allocate that many bytes yourself.
//   3. Call pco_standalone_simple_compress_into(...) to fill your buffer.
//   4. For decompression, allocate n * sizeof(dtype) bytes for the output,
//      then call pco_standalone_simple_decompress_into(...).
//
// These functions are safe to call concurrently from multiple threads without
// any locking because they hold no shared mutable state.
// ---------------------------------------------------------------------------

/// Runs `f`, returning `on_panic` if it panics. A panic that reached the C
/// caller would abort the whole process.
fn catch_panic<R>(on_panic: R, f: impl FnOnce() -> R) -> R {
  catch_unwind(AssertUnwindSafe(f)).unwrap_or(on_panic)
}

fn _guarantee_file_size<T: Number>(n: size_t, paging_spec: &PagingSpec) -> size_t {
  guarantee::file_size::<T::L>(n, paging_spec).unwrap_or(0)
}

fn _compress_into<T: Number>(
  nums: *const c_void,
  n: size_t,
  config: &ChunkConfig,
  dst: *mut c_void,
  dst_cap: size_t,
  n_written: *mut size_t,
) -> PcoError {
  let src = unsafe { std::slice::from_raw_parts(nums as *const T, n) };
  // &mut [u8] implements Write; simple_compress_into returns the remaining
  // (unwritten) portion of the slice so we can compute bytes written.
  let dst_bytes: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, dst_cap) };
  let original_len = dst_bytes.len();
  match pco::standalone::simple_compress_into::<T, _>(src, config, dst_bytes) {
    Err(_) => PcoError::PcoCompressionError,
    Ok(remaining) => {
      unsafe { *n_written = original_len - remaining.len() };
      PcoError::PcoSuccess
    }
  }
}

fn _decompress_into<T: Number>(
  compressed: *const c_void,
  compressed_len: size_t,
  dst: *mut c_void,
  dst_cap: size_t,
  n_written: *mut size_t,
) -> PcoError {
  let src = unsafe { std::slice::from_raw_parts(compressed as *const u8, compressed_len) };
  let dst: &mut [MaybeUninit<T>] = if dst_cap == 0 {
    // dst may be null in this case, which is not valid for a slice
    &mut []
  } else {
    unsafe { std::slice::from_raw_parts_mut(dst as *mut MaybeUninit<T>, dst_cap) }
  };
  match pco::standalone::simple_decompress_into_uninit::<T>(src, dst) {
    Ok(progress) if progress.finished => {
      unsafe { *n_written = progress.n_processed };
      PcoError::PcoSuccess
    }
    // either the data is corrupt or it has more than dst_cap numbers
    _ => PcoError::PcoDecompressionError,
  }
}

/// Return the maximum possible byte size of a standalone file for `n`
/// elements of `dtype`.  Returns 0 for an invalid `dtype` or invalid
/// paging spec.
///
/// This function is thread-safe and performs no heap allocation.
#[no_mangle]
pub extern "C" fn pco_standalone_guarantee_file_size(n: size_t, dtype: c_uchar) -> size_t {
  let Some(dtype_enum) = NumberType::from_discriminant(dtype) else {
    return 0;
  };
  let paging_spec = PagingSpec::default();
  catch_panic(0, || {
    match_number_enum!(
      dtype_enum,
      NumberType<T> => { _guarantee_file_size::<T>(n, &paging_spec) }
    )
  })
}

/// Compress `n` numbers of `dtype` from `nums` into the caller-owned buffer
/// `dst` (capacity `dst_cap` bytes).  On success `*n_written` is the number
/// of compressed bytes written.
///
/// Thread-safe: the function is stateless and operates entirely on the
/// caller-supplied buffers.
#[no_mangle]
pub unsafe extern "C" fn pco_standalone_simple_compress_into(
  nums: *const c_void,
  n: size_t,
  dtype: c_uchar,
  config: *const PcoChunkConfig,
  dst: *mut c_void,
  dst_cap: size_t,
  n_written: *mut size_t,
) -> PcoError {
  let Some(dtype_enum) = NumberType::from_discriminant(dtype) else {
    return PcoInvalidType;
  };
  let chunk_config = if config.is_null() {
    PcoChunkConfig::default().to_chunk_config()
  } else {
    unsafe { &*config }.to_chunk_config()
  };
  catch_panic(PcoError::PcoCompressionError, || {
    match_number_enum!(
      dtype_enum,
      NumberType<T> => {
        _compress_into::<T>(nums, n, &chunk_config, dst, dst_cap, n_written)
      }
    )
  })
}

/// Decompress `compressed_len` bytes from `compressed` into the caller-owned
/// buffer `dst` (capacity `dst_cap` *elements* of `dtype`).  On success
/// `*n_written` is the number of elements written.
///
/// Decompresses directly into `dst`, without allocating a separate output
/// buffer.  Returns `PcoDecompressionError` if the input is corrupt or has more
/// than `dst_cap` numbers; `dst` may then be partly overwritten.
///
/// Thread-safe: the function is stateless and operates entirely on the
/// caller-supplied buffers.
#[no_mangle]
pub extern "C" fn pco_standalone_simple_decompress_into(
  compressed: *const c_void,
  compressed_len: size_t,
  dtype: c_uchar,
  dst: *mut c_void,
  dst_cap: size_t,
  n_written: *mut size_t,
) -> PcoError {
  let Some(dtype_enum) = NumberType::from_discriminant(dtype) else {
    return PcoInvalidType;
  };
  catch_panic(PcoError::PcoDecompressionError, || {
    match_number_enum!(
      dtype_enum,
      NumberType<T> => {
        _decompress_into::<T>(compressed, compressed_len, dst, dst_cap, n_written)
      }
    )
  })
}

#[cfg(test)]
mod tests {
  use super::*;
  use std::ptr;

  const I32: c_uchar = 3;

  fn compress(nums: &[i32], max_page_n: usize) -> Vec<u8> {
    let config = PcoChunkConfig {
      compression_level: 8,
      max_page_n,
    };
    pco::standalone::simple_compress(nums, &config.to_chunk_config()).unwrap()
  }

  // Returns the error code, n_written, and a buffer with one sentinel value
  // beyond the capacity.
  fn decompress(src: &[u8], dst_cap: usize) -> (PcoError, usize, Vec<i32>) {
    let mut dst = vec![-1_i32; dst_cap + 1];
    let mut n_written = 0;
    let res = pco_standalone_simple_decompress_into(
      src.as_ptr() as *const c_void,
      src.len(),
      I32,
      dst.as_mut_ptr() as *mut c_void,
      dst_cap,
      &mut n_written,
    );
    (res, n_written, dst)
  }

  #[test]
  fn test_decompress_into_capacities() {
    let nums = (0..600).collect::<Vec<i32>>();
    for max_page_n in [0, 300] {
      let src = compress(&nums, max_page_n);
      for dst_cap in [600, 601, 1000] {
        let (res, n_written, dst) = decompress(&src, dst_cap);
        assert!(matches!(res, PcoError::PcoSuccess));
        assert_eq!(n_written, 600);
        assert_eq!(&dst[..600], &nums);
        assert!(dst[600..].iter().all(|&x| x == -1));
      }
      for dst_cap in [0, 1, 256, 299, 300, 301, 599] {
        let (res, n_written, dst) = decompress(&src, dst_cap);
        assert!(matches!(
          res,
          PcoError::PcoDecompressionError
        ));
        assert_eq!(n_written, 0);
        assert_eq!(dst[dst_cap], -1);
      }
    }
  }

  #[test]
  fn test_decompress_into_empty() {
    let src = compress(&[], 0);
    let mut n_written = 77;
    let res = pco_standalone_simple_decompress_into(
      src.as_ptr() as *const c_void,
      src.len(),
      I32,
      ptr::null_mut(),
      0,
      &mut n_written,
    );
    assert!(matches!(res, PcoError::PcoSuccess));
    assert_eq!(n_written, 0);
  }

  #[test]
  fn test_decompress_into_truncated() {
    let src = compress(&(0..600).collect::<Vec<i32>>(), 0);
    for len in 0..src.len() {
      let (res, _, _) = decompress(&src[..len], 600);
      assert!(matches!(
        res,
        PcoError::PcoDecompressionError
      ));
    }
  }

  #[test]
  fn test_catch_panic() {
    assert_eq!(catch_panic(1, || 2), 2);
    assert_eq!(catch_panic(1, || panic!("expected")), 1);
  }
}
