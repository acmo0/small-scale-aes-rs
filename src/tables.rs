//! Pre-computed tables for 4-bit AES. Tables MC and MC_INV are for MixColumns
//! while TE* tables are performing both MixColumns and SubBytes. Finally tables S and S_INV are SubBytes alone.
//! From these tables, multiples tables are derived. Most of them just split into two different
//! new tables the high byte and low byte of 16-bit LUT.
use core::array;
use pastey::paste;
use std::{convert::identity, simd::Simd};
extern crate proc_macro;

/*
 * MC only related LUT
 */
pub(crate) const MC_INV0: [u16; 16] = [
    0x0000, 0xe9db, 0xf195, 0x184e, 0xd21a, 0x3bc1, 0x238f, 0xca54, 0x9427, 0x7dfc, 0x65b2, 0x8c69,
    0x463d, 0xafe6, 0xb7a8, 0x5e73,
];
pub(crate) const MC_INV1: [u16; 16] = [
    0x0000, 0xbe9d, 0x5f19, 0xe184, 0xad21, 0x13bc, 0xf238, 0x4ca5, 0x7942, 0xc7df, 0x265b, 0x98c6,
    0xd463, 0x6afe, 0x8b7a, 0x35e7,
];
pub(crate) const MC_INV2: [u16; 16] = [
    0x0000, 0xdbe9, 0x95f1, 0x4e18, 0x1ad2, 0xc13b, 0x8f23, 0x54ca, 0x2794, 0xfc7d, 0xb265, 0x698c,
    0x3d46, 0xe6af, 0xa8b7, 0x735e,
];
pub(crate) const MC_INV3: [u16; 16] = [
    0x0000, 0x9dbe, 0x195f, 0x84e1, 0x21ad, 0xbc13, 0x38f2, 0xa54c, 0x4279, 0xdfc7, 0x5b26, 0xc698,
    0x63d4, 0xfe6a, 0x7a8b, 0xe735,
];

/*
 * Composition of MC and SB (and inverse for decryption).
 */
pub(crate) const TE0: [u16; 16] = [
    0xc66a, 0x5bbe, 0xa55f, 0x844c, 0x4226, 0xfee1, 0xe779, 0x7aad, 0x1998, 0x9dd4, 0xdff2, 0xbcc7,
    0x6335, 0x2113, 0x0000, 0x388b,
];
pub(crate) const TE1: [u16; 16] = [
    0xac66, 0xe5bb, 0xfa55, 0xc844, 0x6422, 0x1fee, 0x9e77, 0xd7aa, 0x8199, 0x49dd, 0x2dff, 0x7bcc,
    0x5633, 0x3211, 0x0000, 0xb388,
];
pub(crate) const TE2: [u16; 16] = [
    0x6ac6, 0xbe5b, 0x5fa5, 0x4c84, 0x2642, 0xe1fe, 0x79e7, 0xad7a, 0x9819, 0xd49d, 0xf2df, 0xc7bc,
    0x3563, 0x1321, 0x0000, 0x8b38,
];
pub(crate) const TE3: [u16; 16] = [
    0x66ac, 0xbbe5, 0x55fa, 0x44c8, 0x2264, 0xee1f, 0x779e, 0xaad7, 0x9981, 0xdd49, 0xff2d, 0xcc7b,
    0x3356, 0x1132, 0x0000, 0x88b3,
];
pub(crate) const TD0: [u16; 16] = [
    0xb7a8, 0xafe6, 0xd21a, 0x463d, 0x184e, 0xf195, 0x0000, 0x238f, 0x5e73, 0x9427, 0xca54, 0xe9db,
    0x8c69, 0x7dfc, 0x3bc1, 0x65b2,
];
pub(crate) const TD1: [u16; 16] = [
    0x8b7a, 0x6afe, 0xad21, 0xd463, 0xe184, 0x5f19, 0x0000, 0xf238, 0x35e7, 0x7942, 0x4ca5, 0xbe9d,
    0x98c6, 0xc7df, 0x13bc, 0x265b,
];
pub(crate) const TD2: [u16; 16] = [
    0xa8b7, 0xe6af, 0x1ad2, 0x3d46, 0x4e18, 0x95f1, 0x0000, 0x8f23, 0x735e, 0x2794, 0x54ca, 0xdbe9,
    0x698c, 0xfc7d, 0xc13b, 0xb265,
];
pub(crate) const TD3: [u16; 16] = [
    0x7a8b, 0xfe6a, 0x21ad, 0x63d4, 0x84e1, 0x195f, 0x0000, 0x38f2, 0xe735, 0x4279, 0xa54c, 0x9dbe,
    0xc698, 0xdfc7, 0xbc13, 0x5b26,
];
pub(crate) const TE4: [u16; 16] = [
    0x6666, 0xbbbb, 0x5555, 0x4444, 0x2222, 0xeeee, 0x7777, 0xaaaa, 0x9999, 0xdddd, 0xffff, 0xcccc,
    0x3333, 0x1111, 0x0000, 0x8888,
];
pub(crate) const TD4: [u16; 16] = [
    0xeeee, 0xdddd, 0x4444, 0xcccc, 0x3333, 0x2222, 0x0000, 0x6666, 0xffff, 0x8888, 0x7777, 0x1111,
    0xbbbb, 0x9999, 0x5555, 0xaaaa,
];
/*
 * SubBytes only related LUT.
 */
pub(crate) const S: [u8; 16] = [6, 11, 5, 4, 2, 14, 7, 10, 9, 13, 15, 12, 3, 1, 0, 8];
pub(crate) const S_INV: [u8; 16] = [14, 13, 4, 12, 3, 2, 0, 6, 15, 8, 7, 1, 11, 9, 5, 10];

const M0: u16 = 0xf000;
const M1: u16 = 0xf00;
const M2: u16 = 0xf0;
const M3: u16 = 0xf;

/*
 * Split tables for encryption and decryption in two sub-tables of 8-bit elements
 */
macro_rules! split_table {
    ($name: ident, $table:expr) => {
        paste! {
            const fn [<extract_hi_$name>](i: usize) -> u8 {
                ($table[i] >> 8) as u8
            }
            const fn [<extract_lo_$name>](i: usize) -> u8 {
                ($table[i] & 0xff) as u8
            }
            pub(crate) const [<$table _0>]: Simd<u8, 16> = Simd::from_array(array::from_fn([<extract_hi_$name>]));
            pub(crate) const [<$table _1>]: Simd<u8, 16> = Simd::from_array(array::from_fn([<extract_lo_$name>]));
        }
    };
}

split_table!(te0, TE0);
split_table!(te1, TE1);
split_table!(te2, TE2);
split_table!(te3, TE3);
split_table!(td0, TD0);
split_table!(td1, TD1);
split_table!(td2, TD2);
split_table!(td3, TD3);

/*
 * Generate tables for ShiftRows
 */
const fn add8_sr<const N: usize>(i: usize) -> usize {
    if i < N / 2 {
        SR_PERM_HI[i % 8] + (i & 0xf8)
    } else {
        SR_PERM_LO[i % 8] + (i & 0xf8)
    }
}
const fn add8_sr_inv<const N: usize>(i: usize) -> usize {
    if i < N / 2 {
        SR_PERM_HI_INV[i % 8] + (i & 0xf8)
    } else {
        SR_PERM_LO_INV[i % 8] + (i & 0xf8)
    }
}

const fn sr_hi_concat<const N: usize>(i: usize) -> usize {
    SR_PERM_HI[i % 8] + (i / 8) * 8
}
const fn sr_lo_concat<const N: usize>(i: usize) -> usize {
    SR_PERM_LO[i % 8] + (i / 8) * 8
}
const fn sr_inv_hi_concat<const N: usize>(i: usize) -> usize {
    SR_PERM_HI_INV[i % 8] + (i / 8) * 8
}
const fn sr_inv_lo_concat<const N: usize>(i: usize) -> usize {
    SR_PERM_LO_INV[i % 8] + (i / 8) * 8
}

/*
 * Shiftrows and inverse-shiftrows
 */
pub(crate) const SR_PERM_HI: [usize; 8] = [0, 5, 2, 7, 4, 1, 6, 3];
pub(crate) const SR_PERM_LO: [usize; 8] = [2, 7, 4, 1, 6, 3, 0, 5];
pub(crate) const SR_PERM_HI_INV: [usize; 8] = [0, 5, 2, 7, 4, 1, 6, 3];
pub(crate) const SR_PERM_LO_INV: [usize; 8] = [6, 3, 0, 5, 2, 7, 4, 1];

/*
 * 64 elements shiftrows
 */
pub(crate) const SR_PERM_HI_64: [usize; 64] = array::from_fn(sr_hi_concat::<64>);
pub(crate) const SR_PERM_LO_64: [usize; 64] = array::from_fn(sr_lo_concat::<64>);

pub(crate) const SR_PERM_HI_64_INV: [usize; 64] = array::from_fn(sr_inv_hi_concat::<64>);
pub(crate) const SR_PERM_LO_64_INV: [usize; 64] = array::from_fn(sr_inv_lo_concat::<64>);

pub(crate) const SR_PERM_CONCAT_64: [usize; 64] = array::from_fn(add8_sr::<64>);
pub(crate) const SR_INV_PERM_CONCAT_64: [usize; 64] = array::from_fn(add8_sr_inv::<64>);

/*
 * 32 elements shiftrows
 */
pub(crate) const SR_INV_PERM_CONCAT_32: [usize; 32] = array::from_fn(add8_sr_inv::<32>);
pub(crate) const SR_PERM_CONCAT_32: [usize; 32] = array::from_fn(add8_sr::<32>);

/*
 * 16 elements
 */
pub(crate) const SR_INV_PERM_CONCAT_16: [usize; 16] = array::from_fn(add8_sr_inv::<16>);
pub(crate) const SR_PERM_CONCAT_16: [usize; 16] = array::from_fn(add8_sr::<16>);

pub(crate) const ID_32: [usize; 32] = array::from_fn(identity);
pub(crate) const ID_64: [usize; 64] = array::from_fn(identity);

/*
 * Misc usefull tables
 */
const fn init_table_sb_mc(k: usize) -> u16 {
    let k0: usize = (k >> 12) & 0xf;
    let k1: usize = (k >> 8) & 0xf;
    let k2: usize = (k >> 4) & 0xf;
    let k3: usize = k & 0xf;

    TE0[k0] ^ TE1[k1] ^ TE2[k2] ^ TE3[k3]
}

const fn init_table_sb_mc_inv(k: usize) -> u16 {
    let k0: usize = (k >> 12) & 0xf;
    let k1: usize = (k >> 8) & 0xf;
    let k2: usize = (k >> 4) & 0xf;
    let k3: usize = k & 0xf;

    TD0[k0] ^ TD1[k1] ^ TD2[k2] ^ TD3[k3]
}

const fn init_table_sb(k: usize) -> u16 {
    let k0: usize = (k >> 12) & 0xf;
    let k1: usize = (k >> 8) & 0xf;
    let k2: usize = (k >> 4) & 0xf;
    let k3: usize = k & 0xf;

    (TE4[k0] & M0) ^ (TE4[k1] & M1) ^ (TE4[k2] & M2) ^ (TE4[k3] & M3)
}

const fn init_table_sb_inv(k: usize) -> u16 {
    let k0: usize = (k >> 12) & 0xf;
    let k1: usize = (k >> 8) & 0xf;
    let k2: usize = (k >> 4) & 0xf;
    let k3: usize = k & 0xf;

    (TD4[k0] & M0) ^ (TD4[k1] & M1) ^ (TD4[k2] & M2) ^ (TD4[k3] & M3)
}

const fn init_table_mc_inv(k: usize) -> u16 {
    let k0: usize = (k >> 12) & 0xf;
    let k1: usize = (k >> 8) & 0xf;
    let k2: usize = (k >> 4) & 0xf;
    let k3: usize = k & 0xf;

    MC_INV0[k0] ^ MC_INV1[k1] ^ MC_INV2[k2] ^ MC_INV3[k3]
}

pub(crate) static SB_MC: [u16; 65536] = array::from_fn(init_table_sb_mc);
pub(crate) static SB_MC_INV: [u16; 65536] = array::from_fn(init_table_sb_mc_inv);
pub(crate) static SB: [u16; 65536] = array::from_fn(init_table_sb);
pub(crate) static SB_INV: [u16; 65536] = array::from_fn(init_table_sb_inv);
pub(crate) static MC_INV: [u16; 65536] = array::from_fn(init_table_mc_inv);
