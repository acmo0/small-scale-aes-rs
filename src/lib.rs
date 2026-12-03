//! This crates implements a small scale variant of the AES
//! (c.f [Small Scale Variants of the AES (FSE 2005)](https://link.springer.com/chapter/10.1007/11502760_10)).
//! This implementation should match other C/C++ implementations found as an artifact of different papers
//! (at least there exists one test case per implementation which checks consistency).
//! This implementation heavily relies on unstable feature `portable_simd` and should give a quite good throughoutput:
//! - ~2.1 cycles/byte using SAESx8 and ~2.5 cycles/byte using SAESx2 on an `Intel(R) Core(TM) Ultra 5 325`,
//! - ~1.3 cycles/byte using SAESx8 and ~1.6 cycles/byte using SAESx2 on an `Intel(R) Core(TM) Ultra 7 265`,
//! -
//!
//! This implementation is done only with safe Rust (which does not means there is no bugs...). To actually
//! compile the crate to an optimized version, please re-build the Rust std lib (`-Zbuild-std` flag) and use `-Ctarget-cpu=native`
//! in RUSTFLAGS.
//!
//! This crate requires rust nightly with multiple nightly features:
//! - const_array
//! - const_trait_impl
//! - portable_simd
//! - generic_const_exprs
//! - loop_hints
//!
//! As these features may be unstable, testing the crate before
//! using it is strongly advised, PLEASE RUN `cargo +nightly test` on this crate
//! before actually using it. To select which implementation is the most efficient one,
//! we also recommend to running benchmarks on your computer:
//!
//! ```bash
//! RUSTFLAGS="-C target-cpu=native" cargo +nightly bench -Zbuild-std
//! ```
//!
//! There are two features for this crate:
//! - `parallel` which enables processing blocks 2-by-2, 4-by-4 and 8-by-8
//! (resp. `SAESx2`, `SAESx4` and `SAESx8` types),
//! - `sequential` which enables processing blocks one by one (with the `SAES` type).
//!
//! Here is a minimal working exemple to encrypt blocks 8 by 8
//! (compile with `RUSTFLAGS='-Ctarget-cpu=native' cargo +nightly build --release -Zbuild-std`):
//!
//! ```
//! #![feature(const_array)]
//! #![feature(const_trait_impl)]
//! #![feature(portable_simd)]
//! #![feature(generic_const_exprs)]
//! use std::simd::prelude::*;
//! use small_scale_aes_rs::{Cipher, SAESx8};
//!
//! let pt = Simd::splat(0xab);
//!
//! let mut cipher = SAESx8::default();
//! cipher.init_random_keys();
//!
//! let encrypted = cipher.encrypt(pt);
//! let decrypted = cipher.decrypt(encrypted);
//!
//! assert_eq!(decrypted, pt);
//! ```
//!
//! Here is a minimal working exemple to encrypt blocks one by one:
//!
//! ```rust
//! #![feature(const_array)]
//! #![feature(const_trait_impl)]
//! #![feature(portable_simd)]
//! #![feature(generic_const_exprs)]
//! use std::simd::prelude::*;
//! use small_scale_aes_rs::{Cipher, SAES};
//!
//! let pt: Simd<u8, 8> = Simd::from_array([0, 1, 2, 3, 4, 5, 6, 7]);
//!
//! let mut cipher = SAES::default();
//! cipher.init_random_keys();
//!
//! let encrypted = cipher.encrypt(pt);
//! let decrypted = cipher.decrypt(encrypted);
//!
//! assert_eq!(decrypted, pt);
//! ```
#![allow(long_running_const_eval)]
#![feature(const_array)]
#![feature(const_trait_impl)]
#![feature(portable_simd)]
#![feature(generic_const_exprs)]
#![feature(loop_hints)]
#[allow(incomplete_features)]
#[cfg(feature = "parallel")]
mod parallel;
#[cfg(feature = "sequential")]
mod sequential;
mod tables;
mod traits;

#[cfg(feature = "parallel")]
pub use parallel::SAESx2;

#[cfg(feature = "parallel")]
pub use parallel::SAESx4;

#[cfg(feature = "parallel")]
pub use parallel::SAESx8;

#[cfg(feature = "parallel")]
pub use parallel::ParSAES;

#[cfg(feature = "sequential")]
pub use sequential::SAES;

pub use traits::Cipher;
pub use traits::CipherState;
pub use traits::ParallelState;
