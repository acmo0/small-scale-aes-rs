use std::simd::Simd;

/// Provide usefull methods to work with Simd vectors related to cipher's state.
pub trait ParallelState<const N: usize> {
    const HI_MASK: Simd<u8, N> = Simd::splat(0xf0);
    const LO_MASK: Simd<u8, N> = Simd::splat(0x0f);

    /// Unpack the state such that high nibbles are interleaved and outputed in the first
    /// return value. The same applies for the low nibbles which are returned to the second value.
    /// Exemple:
    /// Say s is made of nibbles
    /// `|a|b|c|d|e|f|g|h |i|j|k|l|m|n|o|p|`
    /// then the output will be
    /// `|a|i|c|k|e|m|g|o|b|j|d|l|f|n|h|p|`
    fn unpack(s: &Simd<u8, N>) -> (Simd<u8, { N / 2 }>, Simd<u8, { N / 2 }>) {
        let shi = s >> Simd::splat(4);
        let slo = s & Simd::splat(0x0f);

        let shi0 = shi.extract::<0, { N / 2 }>();
        let shi1 = shi.extract::<{ N / 2 }, { N / 2 }>();

        let slo0 = slo.extract::<0, { N / 2 }>();
        let slo1 = slo.extract::<{ N / 2 }, { N / 2 }>();

        (
            shi1 ^ (shi0 << Simd::splat(4)),
            slo1 ^ (slo0 << Simd::splat(4)),
        )
    }
    /// Inverse the [unpack](ParallelState::unpack) operation.
    fn pack(hi: &Simd<u8, { N / 2 }>, lo: &Simd<u8, { N / 2 }>) -> Simd<u8, N> {
        let hi0 = hi & Simd::splat(0xf0);
        let hi1 = hi << Simd::splat(4);

        let lo0 = lo >> Simd::splat(4);
        let lo1 = lo & Simd::splat(0x0f);

        let output_hi = (hi0 ^ lo0).resize::<N>(0);
        let output_lo = (hi1 ^ lo1).resize::<N>(0);
        output_hi ^ output_lo.rotate_elements_right::<{ N / 2 }>()
    }

    /// Cast a Simd of N elements on 8 bits to N/2 elements on 16 bits.
    fn to_u16(s: Simd<u8, N>) -> Simd<u16, { N / 2 }>;

    /// Cast a Simd of N/2 elements on 16 bits to N/2 elements on 8 bits.
    fn to_u8(s: Simd<u16, { N / 2 }>) -> Simd<u8, N>;

    /// Perform shiftrows on high and low nibbles of a state.
    fn expand_sr(
        hi: Simd<u8, { N / 2 }>,
        lo: Simd<u8, { N / 2 }>,
    ) -> (Simd<u8, { N / 2 }>, Simd<u8, { N / 2 }>);

    /// Perform the inverse of shiftrows on high and low nibbles of a state.
    fn expand_sr_inv(
        hi: Simd<u8, { N / 2 }>,
        lo: Simd<u8, { N / 2 }>,
    ) -> (Simd<u8, { N / 2 }>, Simd<u8, { N / 2 }>);
}

/// Helper functions to access keys.
pub trait CipherState<const N: usize> {
    /// Returns the key at index `idx`.
    fn get_key(&self, idx: usize) -> Simd<u8, N>;

    /// Returns the inverse key at index `idx`
    /// (i.e. the value of the key after an inverse-mixcolumns).
    fn get_inv_key(&self, idx: usize) -> Simd<u8, N>;
}

/// Provide encryption and decryption.
pub trait Cipher<const N: usize> {
    /// Encrypt a given (set of) block(s).
    fn encrypt(&self, pt: &Simd<u8, N>) -> Simd<u8, N>;

    /// Decrypt a given (set of) block(s).
    fn decrypt(&self, ct: &Simd<u8, N>) -> Simd<u8, N>;
}
