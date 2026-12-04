use crate::Cipher;
use crate::tables::{
    MC_INV, SB, SB_INV, SB_MC, SB_MC_INV, SR_PERM_HI, SR_PERM_HI_INV, SR_PERM_LO, SR_PERM_LO_INV,
};
use core::array;
use rand::TryRng;
use rand::rngs::SysRng;

use std::simd::prelude::*;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::__m128i;

const HI_MASK: u8x8 = Simd::splat(0xf0);
const LO_MASK: u8x8 = Simd::splat(0x0f);

const fn add8_sr(i: usize) -> usize {
    if i < 8 {
        SR_PERM_HI[i]
    } else {
        SR_PERM_LO[i - 8] + 8
    }
}
const fn add8_sr_inv(i: usize) -> usize {
    if i < 8 {
        SR_PERM_HI_INV[i]
    } else {
        SR_PERM_LO_INV[i - 8] + 8
    }
}

pub(crate) const SR_INV_PERM_CONCAT: [usize; 16] = array::from_fn(add8_sr_inv);
pub(crate) const SR_PERM_CONCAT: [usize; 16] = array::from_fn(add8_sr);

#[derive(Debug, Default)]
pub struct SAES {
    keys: [Simd<u8, 8>; 7],
    keys_inv: [Simd<u8, 8>; 7],
}

#[inline]
pub fn expand_sr(hi: Simd<u8, 8>, lo: Simd<u8, 8>) -> (Simd<u8, 8>, Simd<u8, 8>) {
    let o = simd_swizzle!(hi, lo, SR_PERM_CONCAT);
    (o.extract::<0, 8>(), o.extract::<8, 8>())
}
#[inline]
pub fn expand_sr_inv(hi: Simd<u8, 8>, lo: Simd<u8, 8>) -> (Simd<u8, 8>, Simd<u8, 8>) {
    let o = simd_swizzle!(hi, lo, SR_INV_PERM_CONCAT);
    (o.extract::<0, 8>(), o.extract::<8, 8>())
}

pub fn unpack(s: &Simd<u8, 8>) -> (Simd<u8, 8>, Simd<u8, 8>) {
    (s & HI_MASK, s & LO_MASK)
}

impl SAES {
    // Utils to set keys
    pub fn init_random_keys(&mut self) {
        let mut key = [0u8; 8];
        for k in self.keys.iter_mut() {
            SysRng.try_fill_bytes(&mut key).unwrap();
            *k = Simd::from_array(key);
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
            *kinv = <__m128i as Into<Simd<u8, 16>>>::into(packed).extract::<0, 8>();
        }
    }

    pub fn set_key(&mut self, key_value: Simd<u8, 8>, key_idx: usize) {
        self.keys[key_idx] = key_value;
        self.compute_inv_key();
    }

    // Round functions/inverse round functions
    #[inline]
    pub fn round(&self, state: Simd<u8, 8>, idx: usize) -> Simd<u8, 8> {
        // SR
        let (mut state_hi, mut state_lo) = unpack(&state);
        (state_hi, state_lo) = expand_sr(state_hi, state_lo);

        // Pack to u16
        let packed: __m128i = (state_hi ^ state_lo).resize::<16>(0).into();
        let mut state_cols: Simd<u16, 8> = packed.into();

        // SB
        state_cols[0] = SB_MC[state_cols[0] as usize];
        state_cols[1] = SB_MC[state_cols[1] as usize];
        state_cols[2] = SB_MC[state_cols[2] as usize];
        state_cols[3] = SB_MC[state_cols[3] as usize];

        // Unpack to u8
        let packed: __m128i = state_cols.into();
        let packed: Simd<u8, 16> = packed.into();
        // AK
        packed.extract::<0, 8>() ^ self.keys[idx]
    }

    pub fn round_last(&self, state: Simd<u8, 8>) -> Simd<u8, 8> {
        // SR
        let mut state_hi = state & HI_MASK;
        let mut state_lo = state & LO_MASK;
        (state_hi, state_lo) = expand_sr(state_hi, state_lo);

        // Pack to u16
        let packed: __m128i = (state_hi ^ state_lo).resize::<16>(0).into();
        let mut state_cols: Simd<u16, 8> = packed.into();

        // SB
        state_cols[0] = SB[state_cols[0] as usize];
        state_cols[1] = SB[state_cols[1] as usize];
        state_cols[2] = SB[state_cols[2] as usize];
        state_cols[3] = SB[state_cols[3] as usize];

        // Unpack to u8
        let packed: __m128i = state_cols.into();
        let packed: Simd<u8, 16> = packed.into();

        // AK
        packed.extract::<0, 8>() ^ self.keys[6]
    }

    pub fn inv_round(&self, state: Simd<u8, 8>, idx: usize) -> Simd<u8, 8> {
        // SR inverse
        let mut state_hi = state & HI_MASK;
        let mut state_lo = state & LO_MASK;
        (state_hi, state_lo) = expand_sr_inv(state_hi, state_lo);

        // Pack to u16
        let packed: __m128i = (state_hi ^ state_lo).resize::<16>(0).into();
        let mut state_cols: Simd<u16, 8> = packed.into();

        // SB^-1 -> MC^-1
        state_cols[0] = SB_MC_INV[state_cols[0] as usize];
        state_cols[1] = SB_MC_INV[state_cols[1] as usize];
        state_cols[2] = SB_MC_INV[state_cols[2] as usize];
        state_cols[3] = SB_MC_INV[state_cols[3] as usize];

        // Unpack to u8
        let packed: __m128i = state_cols.into();
        let packed: Simd<u8, 16> = packed.into();

        // AK
        packed.extract::<0, 8>() ^ self.keys_inv[idx]
    }

    pub fn inv_round_last(&self, state: Simd<u8, 8>) -> Simd<u8, 8> {
        // SR inv
        let mut state_hi = state & HI_MASK;
        let mut state_lo = state & LO_MASK;
        (state_hi, state_lo) = expand_sr_inv(state_hi, state_lo);

        // Pack to u16
        let packed: __m128i = (state_hi ^ state_lo).resize::<16>(0).into();
        let mut state_cols: Simd<u16, 8> = packed.into();

        // SB
        state_cols[0] = SB_INV[state_cols[0] as usize];
        state_cols[1] = SB_INV[state_cols[1] as usize];
        state_cols[2] = SB_INV[state_cols[2] as usize];
        state_cols[3] = SB_INV[state_cols[3] as usize];

        // Unpack to u8
        let packed: __m128i = state_cols.into();
        let packed: Simd<u8, 16> = packed.into();

        // AK
        packed.extract::<0, 8>() ^ self.keys[0]
    }
}

impl Cipher<8> for SAES {
    fn encrypt(&self, pt: &Simd<u8, 8>) -> Simd<u8, 8> {
        let mut state = pt ^ self.keys[0];

        for idx in 1..(self.keys.len() - 1) {
            state = self.round(state, idx);
        }
        self.round_last(state)
    }

    fn decrypt(&self, ct: &Simd<u8, 8>) -> Simd<u8, 8> {
        let mut state = ct ^ self.keys[6];

        for idx in (1..(self.keys.len() - 1)).rev() {
            state = self.inv_round(state, idx);
        }
        self.inv_round_last(state)
    }
}

#[cfg(test)]
mod tests {
    use crate::sequential::SAES;
    use crate::traits::Cipher;
    use std::simd::prelude::*;
    #[test]
    fn test_encryption() {
        let state: [u8; 8] = [0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef];

        let mut c = SAES::default();
        for i in 0..7 {
            let mut key = [0u8; 8];
            for j in 0..4 {
                key[2 * j] = i as u8;
                key[2 * j + 1] = j as u8;
            }
            c.set_key(Simd::from_array(key), i);
        }
        let enc = c.encrypt(&Simd::from(state));
        assert_eq!(
            enc.as_array(),
            &[0x32, 0x81, 0x1d, 0x6e, 0xa9, 0xcc, 0x92, 0x1e]
        );
    }
}
