use crate::tables::MC_INV;
use crate::traits::{CipherState, ParallelState};

use rand::{TryRng, rngs::SysRng};
use std::simd::Simd;

mod backend_x2;

/// Backend for parallel encryption/decryption of 2 states. This allows a non-negligible throughoutput
/// stepup compared to processing blocks one-by-one. This is particulary well-suited to encrypt or decrypt
/// pairs of blocks.
///
/// ```rust
/// #![feature(const_array)]
/// #![feature(const_trait_impl)]
/// #![feature(portable_simd)]
/// #![feature(generic_const_exprs)]
/// use small_scale_aes_rs::{SAESx2, Cipher};
/// use std::simd::prelude::*;
///
/// // Init the cipher with random keys
/// let mut cipher = SAESx2::default();
/// cipher.init_random_keys();
///
/// let p0 = Simd::from_array([0, 1, 2, 3, 4, 5, 6, 7]);
/// let p1 = Simd::from_array([1, 1, 2, 3, 4, 5, 6, 7]);
///
/// // Concat the two plaintexts
/// let to_encrypt = simd_swizzle!(p0, p1, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
/// let encrypted = cipher.encrypt(to_encrypt);
/// let decrypted = cipher.decrypt(encrypted);
///
/// assert_eq!(decrypted, to_encrypt);
/// ```
pub type SAESx2 = ParSAES<16>;

mod backend_x8;
/// Backend for parallel encryption/decryption of 8 states. Probably
/// the fastest way to encrypt lots of blocks (but benchmark on your computer
/// to be sure this is actually the case).
///
/// ```rust
/// #![feature(const_array)]
/// #![feature(const_trait_impl)]
/// #![feature(portable_simd)]
/// #![feature(generic_const_exprs)]
/// use small_scale_aes_rs::{SAESx8, Cipher};
/// use std::simd::prelude::*;
///
/// // Init the cipher with random keys
/// let mut cipher = SAESx8::default();
/// cipher.init_random_keys();
///
/// let plaintexts = Simd::splat(0xab);
///
/// let encrypted = cipher.encrypt(plaintexts);
/// let decrypted = cipher.decrypt(encrypted);
///
/// assert_eq!(decrypted, plaintexts);
/// ```
pub type SAESx8 = ParSAES<64>;

mod backend_x4;
/// Backend for parallel encryption/decryption of 4 states. Should be quite
/// close to the throughoutput of the 2 blocks parallel encryption backend.
///
/// ```rust
/// #![feature(const_array)]
/// #![feature(const_trait_impl)]
/// #![feature(portable_simd)]
/// #![feature(generic_const_exprs)]
/// use small_scale_aes_rs::{SAESx4, Cipher};
/// use std::simd::prelude::*;
///
/// // Init the cipher with random keys
/// let mut cipher = SAESx4::default();
/// cipher.init_random_keys();
///
/// let plaintexts = Simd::splat(0xab);
///
/// let encrypted = cipher.encrypt(plaintexts);
/// let decrypted = cipher.decrypt(encrypted);
///
/// assert_eq!(decrypted, plaintexts);
/// ```
pub type SAESx4 = ParSAES<32>;

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use std::arch::x86_64::__m128i;

#[derive(Debug, Default, Clone, Copy)]
pub struct ParSAES<const N: usize> {
    keys: [Simd<u8, N>; 7],
    keys_inv: [Simd<u8, N>; 7],
}

/*
 * Implement helpers functions
 */
impl<const N: usize> CipherState<N> for ParSAES<N> {
    fn get_key(&self, idx: usize) -> Simd<u8, N> {
        self.keys[idx]
    }
    fn get_inv_key(&self, idx: usize) -> Simd<u8, N> {
        self.keys_inv[idx]
    }
}

impl<const N: usize> ParSAES<N>
where
    [(); N / 2]:,
    [(); N / 8]:,
    ParSAES<N>: ParallelState<N>,
{
    // Utils to set keys
    pub fn init_random_keys(&mut self) {
        let mut key = [0u8; 8];
        for k in self.keys.iter_mut() {
            SysRng.try_fill_bytes(&mut key).unwrap();
            *k = Simd::from_slice(&key.repeat(N / 8));
        }
        self.compute_inv_key();
    }

    fn compute_inv_key(&mut self) {
        for (kinv, k) in self.keys_inv.iter_mut().zip(self.keys) {
            // Pack to u16
            let packed: __m128i = k.resize::<16>(0).into();
            let mut state_cols: Simd<u16, 8> = packed.into();

            // SB -> MC
            state_cols[0] = MC_INV[state_cols[0] as usize];
            state_cols[1] = MC_INV[state_cols[1] as usize];
            state_cols[2] = MC_INV[state_cols[2] as usize];
            state_cols[3] = MC_INV[state_cols[3] as usize];

            // Unpack to u8 simd
            let packed: __m128i = state_cols.into();
            let packed = <__m128i as Into<Simd<u8, 16>>>::into(packed).extract::<0, 8>();

            *kinv = Simd::from_slice(&packed.as_array().repeat(N / 8));
        }
    }

    pub fn set_key(&mut self, key_value: Simd<u8, 8>, key_idx: usize) {
        self.keys[key_idx] = Simd::from_slice(&key_value.as_array().repeat(N / 8));
        self.compute_inv_key();
    }
}
