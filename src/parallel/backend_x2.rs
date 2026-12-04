use crate::SAESx2;
use crate::tables::ID_32;
use crate::tables::SR_INV_PERM_CONCAT_16;
use crate::tables::SR_INV_PERM_CONCAT_32;
use crate::tables::SR_PERM_CONCAT_16;
use crate::tables::SR_PERM_CONCAT_32;
use crate::tables::{
    S, S_INV, TD0_0, TD0_1, TD1_0, TD1_1, TD2_0, TD2_1, TD3_0, TD3_1, TE0_0, TE0_1, TE1_0, TE1_1,
    TE2_0, TE2_1, TE3_0, TE3_1,
};
use crate::traits::{Cipher, CipherState, ParallelState};

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use std::arch::x86_64::__m128i;

use std::simd::{Simd, prelude::*};

impl ParallelState<16> for SAESx2 {
    fn to_u16(s: Simd<u8, 16>) -> Simd<u16, 8> {
        let packed: __m128i = s.into();
        packed.into()
    }

    fn to_u8(s: Simd<u16, 8>) -> Simd<u8, 16> {
        let packed: __m128i = s.into();
        packed.into()
    }

    fn expand_sr(hi: Simd<u8, 8>, lo: Simd<u8, 8>) -> (Simd<u8, 8>, Simd<u8, 8>) {
        let o = simd_swizzle!(hi, lo, SR_PERM_CONCAT_16);
        (o.extract::<0, 8>(), o.extract::<8, 8>())
    }

    fn expand_sr_inv(hi: Simd<u8, 8>, lo: Simd<u8, 8>) -> (Simd<u8, 8>, Simd<u8, 8>) {
        let o = simd_swizzle!(hi, lo, SR_INV_PERM_CONCAT_16);
        (o.extract::<0, 8>(), o.extract::<8, 8>())
    }
}

impl Cipher<16> for SAESx2
where
    SAESx2: ParallelState<16>,
{
    fn encrypt(&self, pt: &Simd<u8, 16>) -> Simd<u8, 16> {
        let pt = pt ^ self.get_key(0);
        let pt_hi = pt >> Simd::splat(4);
        let pt_lo = pt & Simd::splat(0x0f);
        let mut state = simd_swizzle!(pt_hi, pt_lo, ID_32);

        #[rustc_unroll(full)]
        for idx in 1..6 {
            // SR
            state = simd_swizzle!(state, SR_PERM_CONCAT_32);

            // SB MC
            let state_l1 = state.rotate_elements_left::<1>();
            let state_r1 = state.rotate_elements_right::<1>();

            let p00 = TE0_0.swizzle_dyn(state.extract::<0, 16>());
            let p21 = TE2_1.swizzle_dyn(state.extract::<0, 16>());

            let p10 = TE1_0.swizzle_dyn(state.extract::<16, 16>());
            let p31 = TE3_1.swizzle_dyn(state.extract::<16, 16>());

            let p01 = TE0_1.swizzle_dyn(state_l1.extract::<0, 16>());
            let p11 = TE1_1.swizzle_dyn(state_l1.extract::<16, 16>());
            let p20 = TE2_0.swizzle_dyn(state_r1.extract::<0, 16>());
            let p30 = TE3_0.swizzle_dyn(state_r1.extract::<16, 16>());

            let p0 = simd_swizzle!(
                p00,
                p01,
                [16, 1, 18, 3, 20, 5, 22, 7, 24, 9, 26, 11, 28, 13, 30, 15]
            );
            let p1 = simd_swizzle!(
                p10,
                p11,
                [16, 1, 18, 3, 20, 5, 22, 7, 24, 9, 26, 11, 28, 13, 30, 15]
            );
            let p2 = simd_swizzle!(
                p20,
                p21,
                [16, 1, 18, 3, 20, 5, 22, 7, 24, 9, 26, 11, 28, 13, 30, 15]
            );
            let p3 = simd_swizzle!(
                p30,
                p31,
                [16, 1, 18, 3, 20, 5, 22, 7, 24, 9, 26, 11, 28, 13, 30, 15]
            );

            // AK
            let pt = p0 ^ p1 ^ p2 ^ p3 ^ self.get_key(idx);

            let pt_hi = pt >> Simd::splat(4);
            let pt_lo = pt & Simd::splat(0x0f);
            state = simd_swizzle!(pt_hi, pt_lo, ID_32);
        }
        // SR
        state = simd_swizzle!(state, SR_PERM_CONCAT_32);

        // SB AK
        (Simd::from_array(S).swizzle_dyn(state.extract::<0, 16>()) << Simd::splat(4))
            ^ Simd::from_array(S).swizzle_dyn(state.extract::<16, 16>())
            ^ self.get_key(6)
    }

    fn decrypt(&self, ct: &Simd<u8, 16>) -> Simd<u8, 16> {
        let pt = ct ^ self.get_key(6);
        let pt_hi = pt >> Simd::splat(4);
        let pt_lo = pt & Simd::splat(0x0f);
        let mut state = simd_swizzle!(pt_hi, pt_lo, ID_32);

        #[rustc_unroll(full)]
        for idx in (1..6).rev() {
            // SR
            state = simd_swizzle!(state, SR_INV_PERM_CONCAT_32);

            // SB MC
            let state_l1 = state.rotate_elements_left::<1>();
            let state_r1 = state.rotate_elements_right::<1>();

            let p00 = TD0_0.swizzle_dyn(state.extract::<0, 16>());
            let p21 = TD2_1.swizzle_dyn(state.extract::<0, 16>());

            let p10 = TD1_0.swizzle_dyn(state.extract::<16, 16>());
            let p31 = TD3_1.swizzle_dyn(state.extract::<16, 16>());

            let p01 = TD0_1.swizzle_dyn(state_l1.extract::<0, 16>());
            let p11 = TD1_1.swizzle_dyn(state_l1.extract::<16, 16>());
            let p20 = TD2_0.swizzle_dyn(state_r1.extract::<0, 16>());
            let p30 = TD3_0.swizzle_dyn(state_r1.extract::<16, 16>());

            let p0 = simd_swizzle!(
                p00,
                p01,
                [16, 1, 18, 3, 20, 5, 22, 7, 24, 9, 26, 11, 28, 13, 30, 15]
            );
            let p1 = simd_swizzle!(
                p10,
                p11,
                [16, 1, 18, 3, 20, 5, 22, 7, 24, 9, 26, 11, 28, 13, 30, 15]
            );
            let p2 = simd_swizzle!(
                p20,
                p21,
                [16, 1, 18, 3, 20, 5, 22, 7, 24, 9, 26, 11, 28, 13, 30, 15]
            );
            let p3 = simd_swizzle!(
                p30,
                p31,
                [16, 1, 18, 3, 20, 5, 22, 7, 24, 9, 26, 11, 28, 13, 30, 15]
            );

            // AK
            let pt = p0 ^ p1 ^ p2 ^ p3 ^ self.get_inv_key(idx);

            let pt_hi = pt >> Simd::splat(4);
            let pt_lo = pt & Simd::splat(0x0f);
            state = simd_swizzle!(pt_hi, pt_lo, ID_32);
        }
        // SR
        state = simd_swizzle!(state, SR_INV_PERM_CONCAT_32);

        // SB AK
        (Simd::from_array(S_INV).swizzle_dyn(state.extract::<0, 16>()) << Simd::splat(4))
            ^ Simd::from_array(S_INV).swizzle_dyn(state.extract::<16, 16>())
            ^ self.get_key(0)
    }
}

#[cfg(test)]
mod tests {
    use crate::parallel::SAESx2;
    use crate::traits::{Cipher, ParallelState};
    use rand::{TryRng, rngs::SysRng};
    use std::simd::Simd;
    #[test]
    fn test_encryption_16() {
        let state: [u8; 8] = [0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef];
        let state_x4: Simd<u8, 16> = Simd::from_slice(&state.repeat(2));

        let mut c: SAESx2 = SAESx2::default();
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
    fn test_correctness_16() {
        for _ in 0..(1 << 16) {
            let mut state: [u8; 16] = [0; 16];
            SysRng.try_fill_bytes(&mut state).unwrap();
            let state_x2: Simd<u8, 16> = Simd::from_slice(&state);

            let mut c: SAESx2 = SAESx2::default();
            c.init_random_keys();
            let enc = c.encrypt(&state_x2);

            let dec = c.decrypt(&enc);
            assert_eq!(dec.as_array(), &state);
        }
    }

    #[test]
    fn test_pack_unpack_16() {
        for _ in 0..256 {
            let mut state: [u8; 16] = [0; 16];
            SysRng.try_fill_bytes(&mut state).unwrap();
            let statex8: Simd<u8, 16> = Simd::from_array(state);
            let (p0, p1) = SAESx2::unpack(&statex8);

            assert_eq!(SAESx2::pack(&p0, &p1), statex8)
        }
    }

    #[test]
    fn test_u16u8_64() {
        for _ in 0..256 {
            let mut state: [u8; 16] = [0; 16];
            SysRng.try_fill_bytes(&mut state).unwrap();
            let statex8: Simd<u8, 16> = Simd::from_array(state);
            let stateu16 = SAESx2::to_u16(statex8);

            assert_eq!(SAESx2::to_u8(stateu16), statex8)
        }
    }
}
