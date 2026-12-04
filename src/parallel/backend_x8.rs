use crate::SAESx8;

use crate::tables::SR_INV_PERM_CONCAT_64;

use crate::tables::SR_PERM_CONCAT_64;
use crate::tables::{ID_32, ID_64};
use crate::tables::{
    S, S_INV, SR_PERM_HI_64, SR_PERM_HI_64_INV, SR_PERM_LO_64, SR_PERM_LO_64_INV, TD0_0, TD0_1,
    TD1_0, TD1_1, TD2_0, TD2_1, TD3_0, TD3_1, TE0_0, TE0_1, TE1_0, TE1_1, TE2_0, TE2_1, TE3_0,
    TE3_1,
};
use crate::traits::{Cipher, CipherState, ParallelState};

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use std::arch::x86_64::__m256i;

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
use std::arch::x86_64::__m512i;

use std::simd::{Simd, prelude::*};

/*
 * Implementation for a 64-bytes parallel encryption (i.e. 8 encryptions at the same time)
 * This may be quite efficient on AVX512, and a ~15% speedup on AVX2 compared to serial encryption
 */
impl ParallelState<64> for SAESx8 {
    #[inline]
    fn to_u16(s: Simd<u8, 64>) -> Simd<u16, 32> {
        cfg_select! {
            target_feature = "avx512f" => {
                let packed: __m512i = s.into();
                packed.into()
            }
            target_feature = "avx2" => {
                let packed_hi: __m256i = s.extract::<0, 32>().into();
                let packed_lo: __m256i = s.extract::<32, 32>().into();
                let state_cols_hi: u16x16 = packed_hi.into();
                let state_cols_lo: u16x16 = packed_lo.into();
                simd_swizzle!(state_cols_hi, state_cols_lo, ID_32)
            }
            _ => {
                let s: Simd<u16, 64> = s.cast();
                let (ct_hi, ct_lo) = s.extract::<0, 32>().deinterleave(s.extract::<32, 32>());
                (ct_hi << Simd::splat(8)) | ct_lo
            }
        }
    }
    #[inline]
    fn to_u8(s: Simd<u16, 32>) -> Simd<u8, 64> {
        cfg_select! {
            target_feature = "avx512f" => {
                let packed: __m512i = s.into();
                packed.into()
            }
            target_feature = "avx2" => {
                let packed_hi: __m256i = s.extract::<0, 16>().into();
                let packed_lo: __m256i = s.extract::<16, 16>().into();
                let state_cols_hi: u8x32 = packed_hi.into();
                let state_cols_lo: u8x32 = packed_lo.into();
                simd_swizzle!(state_cols_hi, state_cols_lo, ID_64)
            }
            _ => {
                let hi: Simd<u8, 32> = (s >> Simd::splat(8)).cast();
                let lo: Simd<u8, 32> = s.cast();
                let (part0, part1) = hi.interleave(lo);
                simd_swizzle!(state_cols_hi, state_cols_lo, ID_64);
            }
        }
    }

    fn expand_sr(hi: Simd<u8, 32>, lo: Simd<u8, 32>) -> (Simd<u8, 32>, Simd<u8, 32>) {
        let o = simd_swizzle!(hi, lo, SR_PERM_CONCAT_64);
        (o.extract::<0, 32>(), o.extract::<32, 32>())
    }

    fn expand_sr_inv(hi: Simd<u8, 32>, lo: Simd<u8, 32>) -> (Simd<u8, 32>, Simd<u8, 32>) {
        let o = simd_swizzle!(hi, lo, SR_INV_PERM_CONCAT_64);
        (o.extract::<0, 32>(), o.extract::<32, 32>())
    }
}

impl Cipher<64> for SAESx8
where
    SAESx8: ParallelState<64>,
{
    fn encrypt(&self, pt: &Simd<u8, 64>) -> Simd<u8, 64> {
        let pt = pt ^ self.get_key(0);
        let pt_hi = pt >> Simd::splat(4);
        let pt_lo = pt & Simd::splat(0x0f);
        let mut state_hi = pt_hi;
        let mut state_lo = pt_lo;

        #[rustc_unroll(full)]
        for idx in 1..6 {
            // SR
            state_hi = simd_swizzle!(state_hi, SR_PERM_HI_64);
            state_lo = simd_swizzle!(state_lo, SR_PERM_LO_64);
            let state_hi_l1 = state_hi.rotate_elements_left::<1>();
            let state_lo_l1 = state_lo.rotate_elements_left::<1>();
            let state_hi_r1 = state_hi.rotate_elements_right::<1>();
            let state_lo_r1 = state_lo.rotate_elements_right::<1>();

            let p00 = TE0_0.resize::<64>(0).swizzle_dyn(state_hi);
            let p21 = TE2_1.resize::<64>(0).swizzle_dyn(state_hi);

            let p10 = TE1_0.resize::<64>(0).swizzle_dyn(state_lo);
            let p31 = TE3_1.resize::<64>(0).swizzle_dyn(state_lo);

            let p01 = TE0_1.resize::<64>(0).swizzle_dyn(state_hi_l1);
            let p11 = TE1_1.resize::<64>(0).swizzle_dyn(state_lo_l1);
            let p20 = TE2_0.resize::<64>(0).swizzle_dyn(state_hi_r1);
            let p30 = TE3_0.resize::<64>(0).swizzle_dyn(state_lo_r1);

            let p0 = simd_swizzle!(
                p00,
                p01,
                [
                    64, 1, 66, 3, 68, 5, 70, 7, 72, 9, 74, 11, 76, 13, 78, 15, 80, 17, 82, 19, 84,
                    21, 86, 23, 88, 25, 90, 27, 92, 29, 94, 31, 96, 33, 98, 35, 100, 37, 102, 39,
                    104, 41, 106, 43, 108, 45, 110, 47, 112, 49, 114, 51, 116, 53, 118, 55, 120,
                    57, 122, 59, 124, 61, 126, 63
                ]
            );
            let p1 = simd_swizzle!(
                p10,
                p11,
                [
                    64, 1, 66, 3, 68, 5, 70, 7, 72, 9, 74, 11, 76, 13, 78, 15, 80, 17, 82, 19, 84,
                    21, 86, 23, 88, 25, 90, 27, 92, 29, 94, 31, 96, 33, 98, 35, 100, 37, 102, 39,
                    104, 41, 106, 43, 108, 45, 110, 47, 112, 49, 114, 51, 116, 53, 118, 55, 120,
                    57, 122, 59, 124, 61, 126, 63
                ]
            );
            let p2 = simd_swizzle!(
                p20,
                p21,
                [
                    64, 1, 66, 3, 68, 5, 70, 7, 72, 9, 74, 11, 76, 13, 78, 15, 80, 17, 82, 19, 84,
                    21, 86, 23, 88, 25, 90, 27, 92, 29, 94, 31, 96, 33, 98, 35, 100, 37, 102, 39,
                    104, 41, 106, 43, 108, 45, 110, 47, 112, 49, 114, 51, 116, 53, 118, 55, 120,
                    57, 122, 59, 124, 61, 126, 63
                ]
            );
            let p3 = simd_swizzle!(
                p30,
                p31,
                [
                    64, 1, 66, 3, 68, 5, 70, 7, 72, 9, 74, 11, 76, 13, 78, 15, 80, 17, 82, 19, 84,
                    21, 86, 23, 88, 25, 90, 27, 92, 29, 94, 31, 96, 33, 98, 35, 100, 37, 102, 39,
                    104, 41, 106, 43, 108, 45, 110, 47, 112, 49, 114, 51, 116, 53, 118, 55, 120,
                    57, 122, 59, 124, 61, 126, 63
                ]
            );

            // AK
            let pt = p0 ^ p1 ^ p2 ^ p3 ^ self.get_key(idx);

            state_hi = pt >> Simd::splat(4);
            state_lo = pt & Simd::splat(0x0f);
        }
        // SR
        state_hi = simd_swizzle!(state_hi, SR_PERM_HI_64);
        state_lo = simd_swizzle!(state_lo, SR_PERM_LO_64);
        // SB AK
        (Simd::from_array(S).resize::<64>(0).swizzle_dyn(state_hi) << Simd::splat(4))
            ^ Simd::from_array(S).resize::<64>(0).swizzle_dyn(state_lo)
            ^ self.get_key(6)
    }

    /// Decrypt a given (set of) block(s).
    fn decrypt(&self, ct: &Simd<u8, 64>) -> Simd<u8, 64> {
        let pt = ct ^ self.get_key(6);
        let pt_hi = pt >> Simd::splat(4);
        let pt_lo = pt & Simd::splat(0x0f);
        let mut state_hi = pt_hi;
        let mut state_lo = pt_lo;

        #[rustc_unroll(full)]
        for idx in (1..6).rev() {
            // SR
            state_hi = simd_swizzle!(state_hi, SR_PERM_HI_64_INV);
            state_lo = simd_swizzle!(state_lo, SR_PERM_LO_64_INV);
            let state_hi_l1 = state_hi.rotate_elements_left::<1>();
            let state_lo_l1 = state_lo.rotate_elements_left::<1>();
            let state_hi_r1 = state_hi.rotate_elements_right::<1>();
            let state_lo_r1 = state_lo.rotate_elements_right::<1>();

            let p00 = TD0_0.resize::<64>(0).swizzle_dyn(state_hi);
            let p21 = TD2_1.resize::<64>(0).swizzle_dyn(state_hi);

            let p10 = TD1_0.resize::<64>(0).swizzle_dyn(state_lo);
            let p31 = TD3_1.resize::<64>(0).swizzle_dyn(state_lo);

            let p01 = TD0_1.resize::<64>(0).swizzle_dyn(state_hi_l1);
            let p11 = TD1_1.resize::<64>(0).swizzle_dyn(state_lo_l1);
            let p20 = TD2_0.resize::<64>(0).swizzle_dyn(state_hi_r1);
            let p30 = TD3_0.resize::<64>(0).swizzle_dyn(state_lo_r1);

            let p0 = simd_swizzle!(
                p00,
                p01,
                [
                    64, 1, 66, 3, 68, 5, 70, 7, 72, 9, 74, 11, 76, 13, 78, 15, 80, 17, 82, 19, 84,
                    21, 86, 23, 88, 25, 90, 27, 92, 29, 94, 31, 96, 33, 98, 35, 100, 37, 102, 39,
                    104, 41, 106, 43, 108, 45, 110, 47, 112, 49, 114, 51, 116, 53, 118, 55, 120,
                    57, 122, 59, 124, 61, 126, 63
                ]
            );
            let p1 = simd_swizzle!(
                p10,
                p11,
                [
                    64, 1, 66, 3, 68, 5, 70, 7, 72, 9, 74, 11, 76, 13, 78, 15, 80, 17, 82, 19, 84,
                    21, 86, 23, 88, 25, 90, 27, 92, 29, 94, 31, 96, 33, 98, 35, 100, 37, 102, 39,
                    104, 41, 106, 43, 108, 45, 110, 47, 112, 49, 114, 51, 116, 53, 118, 55, 120,
                    57, 122, 59, 124, 61, 126, 63
                ]
            );
            let p2 = simd_swizzle!(
                p20,
                p21,
                [
                    64, 1, 66, 3, 68, 5, 70, 7, 72, 9, 74, 11, 76, 13, 78, 15, 80, 17, 82, 19, 84,
                    21, 86, 23, 88, 25, 90, 27, 92, 29, 94, 31, 96, 33, 98, 35, 100, 37, 102, 39,
                    104, 41, 106, 43, 108, 45, 110, 47, 112, 49, 114, 51, 116, 53, 118, 55, 120,
                    57, 122, 59, 124, 61, 126, 63
                ]
            );
            let p3 = simd_swizzle!(
                p30,
                p31,
                [
                    64, 1, 66, 3, 68, 5, 70, 7, 72, 9, 74, 11, 76, 13, 78, 15, 80, 17, 82, 19, 84,
                    21, 86, 23, 88, 25, 90, 27, 92, 29, 94, 31, 96, 33, 98, 35, 100, 37, 102, 39,
                    104, 41, 106, 43, 108, 45, 110, 47, 112, 49, 114, 51, 116, 53, 118, 55, 120,
                    57, 122, 59, 124, 61, 126, 63
                ]
            );

            // AK
            let pt = p0 ^ p1 ^ p2 ^ p3 ^ self.get_inv_key(idx);

            state_hi = pt >> Simd::splat(4);
            state_lo = pt & Simd::splat(0x0f);
        }
        // SR
        state_hi = simd_swizzle!(state_hi, SR_PERM_HI_64_INV);
        state_lo = simd_swizzle!(state_lo, SR_PERM_LO_64_INV);
        // SB AK
        (Simd::from_array(S_INV)
            .resize::<64>(0)
            .swizzle_dyn(state_hi)
            << Simd::splat(4))
            ^ Simd::from_array(S_INV)
                .resize::<64>(0)
                .swizzle_dyn(state_lo)
            ^ self.get_key(0)
    }
}

#[cfg(test)]
mod tests {
    use crate::CipherState;
    use crate::parallel::{SAESx2, SAESx8};
    use crate::traits::{Cipher, ParallelState};
    use rand::{TryRng, rngs::SysRng};
    use std::simd::Simd;
    #[test]
    fn test_encryption_64() {
        let state: [u8; 8] = [0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef];
        let state_x4: Simd<u8, 64> = Simd::from_slice(&state.repeat(8));

        let mut c: SAESx8 = SAESx8::default();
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
    fn test_correctness_64() {
        for _ in 0..(1 << 16) {
            let mut state: [u8; 64] = [0; 64];
            SysRng.try_fill_bytes(&mut state).unwrap();
            let state_x8: Simd<u8, 64> = Simd::from_slice(&state);

            let mut c: SAESx8 = SAESx8::default();
            c.init_random_keys();
            let enc = c.encrypt(&state_x8);

            let dec = c.decrypt(&enc);
            assert_eq!(dec.as_array(), &state);
        }
    }
    #[test]
    fn test_against_x2_implem() {
        let mut state: [u8; 64] = [0; 64];
        SysRng.try_fill_bytes(&mut state).unwrap();
        let statex8: Simd<u8, 64> = Simd::from_array(state);
        let mut c8: SAESx8 = SAESx8::default();
        c8.init_random_keys();
        let mut c2: SAESx2 = SAESx2::default();

        for key_idx in 0..7 {
            c2.set_key(c8.get_key(key_idx).extract::<0, 8>(), key_idx);
        }
        let ct8 = c8.encrypt(&statex8);
        let ct2p1 = c2.encrypt(&statex8.extract::<0, 16>());
        let ct2p2 = c2.encrypt(&statex8.extract::<16, 16>());
        let ct2p3 = c2.encrypt(&statex8.extract::<32, 16>());
        let ct2p4 = c2.encrypt(&statex8.extract::<48, 16>());
        assert_eq!(ct8.extract::<0, 16>(), ct2p1);
        assert_eq!(ct8.extract::<16, 16>(), ct2p2);
        assert_eq!(ct8.extract::<32, 16>(), ct2p3);
        assert_eq!(ct8.extract::<48, 16>(), ct2p4);
    }

    #[test]
    fn test_pack_unpack_64() {
        for _ in 0..256 {
            let mut state: [u8; 64] = [0; 64];
            SysRng.try_fill_bytes(&mut state).unwrap();
            let statex8: Simd<u8, 64> = Simd::from_array(state);
            let (p0, p1) = SAESx8::unpack(&statex8);

            assert_eq!(SAESx8::pack(&p0, &p1), statex8)
        }
    }

    #[test]
    fn test_u16u8_64() {
        for _ in 0..256 {
            let mut state: [u8; 64] = [0; 64];
            SysRng.try_fill_bytes(&mut state).unwrap();
            let statex8: Simd<u8, 64> = Simd::from_array(state);
            let stateu16 = SAESx8::to_u16(statex8);

            assert_eq!(SAESx8::to_u8(stateu16), statex8)
        }
    }
}
