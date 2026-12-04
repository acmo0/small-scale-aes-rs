use crate::SAESx4;
use crate::tables::ID_64;
use crate::tables::SR_INV_PERM_CONCAT_32;
use crate::tables::SR_INV_PERM_CONCAT_64;
use crate::tables::SR_PERM_CONCAT_32;
use crate::tables::SR_PERM_CONCAT_64;
use crate::tables::{
    S, S_INV, TD0_0, TD0_1, TD1_0, TD1_1, TD2_0, TD2_1, TD3_0, TD3_1, TE0_0, TE0_1, TE1_0, TE1_1,
    TE2_0, TE2_1, TE3_0, TE3_1,
};
use crate::traits::{Cipher, CipherState, ParallelState};

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use std::arch::x86_64::__m256i;

use std::simd::{Simd, prelude::*};

/*
 * Implementation for a 32-bytes parallel encryption (i.e. 5 encryptions at the same time)
 * This may be quite efficient on AVX512, and a ~15% speedup on AVX2 compared to serial encryption
 */
impl ParallelState<32> for SAESx4 {
    fn to_u16(s: Simd<u8, 32>) -> Simd<u16, 16> {
        let packed: __m256i = s.into();
        packed.into()
    }

    fn to_u8(s: Simd<u16, 16>) -> Simd<u8, 32> {
        let packed: __m256i = s.into();
        packed.into()
    }

    fn expand_sr(hi: Simd<u8, 16>, lo: Simd<u8, 16>) -> (Simd<u8, 16>, Simd<u8, 16>) {
        let o = simd_swizzle!(hi, lo, SR_PERM_CONCAT_32);
        (o.extract::<0, 16>(), o.extract::<16, 16>())
    }

    fn expand_sr_inv(hi: Simd<u8, 16>, lo: Simd<u8, 16>) -> (Simd<u8, 16>, Simd<u8, 16>) {
        let o = simd_swizzle!(hi, lo, SR_INV_PERM_CONCAT_32);
        (o.extract::<0, 16>(), o.extract::<16, 16>())
    }
}

impl Cipher<32> for SAESx4
where
    SAESx4: ParallelState<32>,
{
    fn encrypt(&self, pt: &Simd<u8, 32>) -> Simd<u8, 32> {
        let pt = pt ^ self.get_key(0);
        let pt_hi = pt >> Simd::splat(4);
        let pt_lo = pt & Simd::splat(0x0f);
        let mut state = simd_swizzle!(pt_hi, pt_lo, ID_64);

        #[rustc_unroll(full)]
        for idx in 1..6 {
            // SR
            state = simd_swizzle!(state, SR_PERM_CONCAT_64);

            // SB MC
            let state_l1 = state.rotate_elements_left::<1>();
            let state_r1 = state.rotate_elements_right::<1>();

            let p00 = TE0_0.resize::<32>(0).swizzle_dyn(state.extract::<0, 32>());
            let p21 = TE2_1.resize::<32>(0).swizzle_dyn(state.extract::<0, 32>());

            let p10 = TE1_0.resize::<32>(0).swizzle_dyn(state.extract::<32, 32>());
            let p31 = TE3_1.resize::<32>(0).swizzle_dyn(state.extract::<32, 32>());

            let p01 = TE0_1
                .resize::<32>(0)
                .swizzle_dyn(state_l1.extract::<0, 32>());
            let p11 = TE1_1
                .resize::<32>(0)
                .swizzle_dyn(state_l1.extract::<32, 32>());
            let p20 = TE2_0
                .resize::<32>(0)
                .swizzle_dyn(state_r1.extract::<0, 32>());
            let p30 = TE3_0
                .resize::<32>(0)
                .swizzle_dyn(state_r1.extract::<32, 32>());

            let p0 = simd_swizzle!(
                p00,
                p01,
                [
                    32, 1, 34, 3, 36, 5, 38, 7, 40, 9, 42, 11, 44, 13, 46, 15, 48, 17, 50, 19, 52,
                    21, 54, 23, 56, 25, 58, 27, 60, 29, 62, 31
                ]
            );
            let p1 = simd_swizzle!(
                p10,
                p11,
                [
                    32, 1, 34, 3, 36, 5, 38, 7, 40, 9, 42, 11, 44, 13, 46, 15, 48, 17, 50, 19, 52,
                    21, 54, 23, 56, 25, 58, 27, 60, 29, 62, 31
                ]
            );
            let p2 = simd_swizzle!(
                p20,
                p21,
                [
                    32, 1, 34, 3, 36, 5, 38, 7, 40, 9, 42, 11, 44, 13, 46, 15, 48, 17, 50, 19, 52,
                    21, 54, 23, 56, 25, 58, 27, 60, 29, 62, 31
                ]
            );
            let p3 = simd_swizzle!(
                p30,
                p31,
                [
                    32, 1, 34, 3, 36, 5, 38, 7, 40, 9, 42, 11, 44, 13, 46, 15, 48, 17, 50, 19, 52,
                    21, 54, 23, 56, 25, 58, 27, 60, 29, 62, 31
                ]
            );

            // AK
            let pt = p0 ^ p1 ^ p2 ^ p3 ^ self.get_key(idx);

            let pt_hi = pt >> Simd::splat(4);
            let pt_lo = pt & Simd::splat(0x0f);
            state = simd_swizzle!(pt_hi, pt_lo, ID_64);
        }
        // SR
        state = simd_swizzle!(state, SR_PERM_CONCAT_64);

        // SB AK
        (Simd::from_array(S)
            .resize::<32>(0)
            .swizzle_dyn(state.extract::<0, 32>())
            << Simd::splat(4))
            ^ Simd::from_array(S)
                .resize::<32>(0)
                .swizzle_dyn(state.extract::<32, 32>())
            ^ self.get_key(6)
    }

    /// Decrypt a given (set of) block(s).
    fn decrypt(&self, ct: &Simd<u8, 32>) -> Simd<u8, 32> {
        let pt = ct ^ self.get_key(6);
        let pt_hi = pt >> Simd::splat(4);
        let pt_lo = pt & Simd::splat(0x0f);
        let mut state = simd_swizzle!(pt_hi, pt_lo, ID_64);

        #[rustc_unroll(full)]
        for idx in (1..6).rev() {
            // SR
            state = simd_swizzle!(state, SR_INV_PERM_CONCAT_64);

            // SB MC
            let state_l1 = state.rotate_elements_left::<1>();
            let state_r1 = state.rotate_elements_right::<1>();

            let p00 = TD0_0.resize::<32>(0).swizzle_dyn(state.extract::<0, 32>());
            let p21 = TD2_1.resize::<32>(0).swizzle_dyn(state.extract::<0, 32>());

            let p10 = TD1_0.resize::<32>(0).swizzle_dyn(state.extract::<32, 32>());
            let p31 = TD3_1.resize::<32>(0).swizzle_dyn(state.extract::<32, 32>());

            let p01 = TD0_1
                .resize::<32>(0)
                .swizzle_dyn(state_l1.extract::<0, 32>());
            let p11 = TD1_1
                .resize::<32>(0)
                .swizzle_dyn(state_l1.extract::<32, 32>());
            let p20 = TD2_0
                .resize::<32>(0)
                .swizzle_dyn(state_r1.extract::<0, 32>());
            let p30 = TD3_0
                .resize::<32>(0)
                .swizzle_dyn(state_r1.extract::<32, 32>());

            let p0 = simd_swizzle!(
                p00,
                p01,
                [
                    32, 1, 34, 3, 36, 5, 38, 7, 40, 9, 42, 11, 44, 13, 46, 15, 48, 17, 50, 19, 52,
                    21, 54, 23, 56, 25, 58, 27, 60, 29, 62, 31
                ]
            );
            let p1 = simd_swizzle!(
                p10,
                p11,
                [
                    32, 1, 34, 3, 36, 5, 38, 7, 40, 9, 42, 11, 44, 13, 46, 15, 48, 17, 50, 19, 52,
                    21, 54, 23, 56, 25, 58, 27, 60, 29, 62, 31
                ]
            );
            let p2 = simd_swizzle!(
                p20,
                p21,
                [
                    32, 1, 34, 3, 36, 5, 38, 7, 40, 9, 42, 11, 44, 13, 46, 15, 48, 17, 50, 19, 52,
                    21, 54, 23, 56, 25, 58, 27, 60, 29, 62, 31
                ]
            );
            let p3 = simd_swizzle!(
                p30,
                p31,
                [
                    32, 1, 34, 3, 36, 5, 38, 7, 40, 9, 42, 11, 44, 13, 46, 15, 48, 17, 50, 19, 52,
                    21, 54, 23, 56, 25, 58, 27, 60, 29, 62, 31
                ]
            );

            // AK
            let pt = p0 ^ p1 ^ p2 ^ p3 ^ self.get_inv_key(idx);

            let pt_hi = pt >> Simd::splat(4);
            let pt_lo = pt & Simd::splat(0x0f);
            state = simd_swizzle!(pt_hi, pt_lo, ID_64);
        }
        // SR
        state = simd_swizzle!(state, SR_INV_PERM_CONCAT_64);

        // SB AK
        (Simd::from_array(S_INV)
            .resize::<32>(0)
            .swizzle_dyn(state.extract::<0, 32>())
            << Simd::splat(4))
            ^ Simd::from_array(S_INV)
                .resize::<32>(0)
                .swizzle_dyn(state.extract::<32, 32>())
            ^ self.get_key(0)
    }
}

#[cfg(test)]
mod tests {
    use crate::parallel::SAESx4;
    use crate::traits::Cipher;
    use rand::{TryRng, rngs::SysRng};
    use std::simd::Simd;
    #[test]
    fn test_encryption_32() {
        let state: [u8; 8] = [0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef];
        let state_x4: Simd<u8, 32> = Simd::from_slice(&state.repeat(4));

        let mut c: SAESx4 = SAESx4::default();
        for i in 0..7 {
            let mut key = [0u8; 8];
            for j in 0..4 {
                key[2 * j] = i as u8;
                key[2 * j + 1] = j as u8;
            }
            c.set_key(Simd::from_array(key), i);
        }
        let enc = c.encrypt(&state_x4);
        for (i, cti) in enc.as_array().chunks_exact(8).enumerate() {
            println!("Check {}-th encryption", i);
            assert_eq!(cti, [0x32, 0x81, 0x1d, 0x6e, 0xa9, 0xcc, 0x92, 0x1e]);
        }
    }

    #[test]
    fn test_correctness_32() {
        for _ in 0..(1 << 16) {
            let mut state: [u8; 32] = [0; 32];
            SysRng.try_fill_bytes(&mut state).unwrap();
            let state_x4: Simd<u8, 32> = Simd::from_slice(&state);

            let mut c: SAESx4 = SAESx4::default();
            c.init_random_keys();
            let enc = c.encrypt(&state_x4);

            let dec = c.decrypt(&enc);
            assert_eq!(dec.as_array(), &state);
        }
    }
}
