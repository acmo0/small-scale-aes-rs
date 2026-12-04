A crate which implements a small scale variant of the AES
(c.f [Small Scale Variants of the AES (FSE 2005)](https://link.springer.com/chapter/10.1007/11502760_10)).
This implementation should match other C/C++ implementations of small scale AES that can be found as an artifact of different papers
(at least there exists one test case per implementation which checks our implementation consistency).

Parallel backend heavily relies on unstable feature `portable_simd` and should give a quite good throughput:
- ~2.1 cycles/byte using SAESx8 and ~2.5 cycles/byte using SAESx2 on a `Intel(R) Core(TM) Ultra 5 325`,
- ~1.3 cycles/byte using SAESx8 and ~1.6 cycles/byte using SAESx2 on a `Intel(R) Core(TM) Ultra 7 265`,

This implementation is done only with safe Rust (which does not means there are no bugs...). To actually
compile the crate to an optimized version, **please re-build the Rust std lib (`-Zbuild-std` flag with cargo) and use `-Ctarget-cpu=native`
in RUSTFLAGS**. A short explanation of why you actually need to re-build the rust sdt lib is available [here](https://doc.rust-lang.org/std/simd/struct.Simd.html#method.swizzle_dyn).

This crate requires rust nightly with multiple nightly features:
- const_array
- const_trait_impl
- portable_simd
- generic_const_exprs
- loop_hints

As these features may be unstable, testing the crate before
using it is **strongly advised**, **PLEASE RUN `cargo +nightly test` on this crate**
before actually using it. To select which implementation is the most efficient one,
we also strongly recommend running benchmarks on your computer:

```bash
RUSTFLAGS="-C target-cpu=native" cargo +nightly bench -Zbuild-std
```

There are two features for this crate:
- `parallel` which enables processing blocks 2-by-2, 4-by-4 and 8-by-8
(resp. `SAESx2`, `SAESx4` and `SAESx8` types),
- `sequential` which enables processing blocks one by one (with the `SAES` type).

Here is a minimal working example to encrypt blocks 8 by 8
(compile with `RUSTFLAGS='-Ctarget-cpu=native' cargo +nightly build --release -Zbuild-std`):

```rust
#![feature(const_array)]
#![feature(const_trait_impl)]
#![feature(portable_simd)]
#![feature(generic_const_exprs)]
use std::simd::prelude::*;
use small_scale_aes_rs::{Cipher, SAESx8};

let pt = Simd::splat(0xab);

let mut cipher = SAESx8::default();
cipher.init_random_keys();

let encrypted = cipher.encrypt(pt);
let decrypted = cipher.decrypt(encrypted);

assert_eq!(decrypted, pt);
```

Here is a minimal working example to encrypt blocks one by one (keep in mind that the throughput should be smaller than any parallel backend):

```rust
#![feature(const_array)]
#![feature(const_trait_impl)]
#![feature(portable_simd)]
#![feature(generic_const_exprs)]
use std::simd::prelude::*;
use small_scale_aes_rs::{Cipher, SAES};

let pt: Simd<u8, 8> = Simd::from_array([0, 1, 2, 3, 4, 5, 6, 7]);

let mut cipher = SAES::default();
cipher.init_random_keys();

let encrypted = cipher.encrypt(pt);
let decrypted = cipher.decrypt(encrypted);

assert_eq!(decrypted, pt);
 ```
