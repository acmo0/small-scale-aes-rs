#![feature(portable_simd)]
#![feature(const_trait_impl)]
#![feature(generic_const_exprs)]

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use criterion_cycles_per_byte::CyclesPerByte;

use std::hint::black_box;
use std::simd::Simd;

#[cfg(feature = "parallel")]
use rand::TryRng;
#[cfg(feature = "parallel")]
use rand::rngs::SysRng;
#[cfg(feature = "parallel")]
use small_scale_aes_rs::Cipher;
#[cfg(feature = "sequential")]
use small_scale_aes_rs::SAES;
#[cfg(feature = "parallel")]
use small_scale_aes_rs::{SAESx2, SAESx4, SAESx8};

fn criterion_benchmark(c: &mut Criterion<CyclesPerByte>) {
    #[cfg(feature = "sequential")]
    {
        let mut group = c.benchmark_group("Sequential processing");

        group.throughput(Throughput::Bytes(8));
        let mut cipher = SAES::default();
        let pt = [12, 12, 42, 87, 32, 5, 243, 55];
        cipher.init_random_keys();
        group.bench_function("saes-encrypt", |b| {
            b.iter(|| cipher.encrypt(black_box(&Simd::from_array(pt))))
        });

        cipher.init_random_keys();
        group.bench_function("saes-decrypt", |b| {
            b.iter(|| cipher.decrypt(black_box(&Simd::from_array(pt))));
        });
    }
    #[cfg(feature = "parallel")]
    {
        let mut group64 = c.benchmark_group("8 states processing");
        group64.throughput(Throughput::Bytes(64));

        let mut cipher64: SAESx8 = SAESx8::default();
        let mut pt = [0u8; 64];
        SysRng.try_fill_bytes(&mut pt).unwrap();
        let pt = Simd::from_array(pt);
        cipher64.init_random_keys();
        let pt: Simd<u8, 64> = cipher64.encrypt(&pt).into();
        group64.bench_function("saes-encrypt-8", |b| {
            b.iter(|| cipher64.encrypt(black_box(&pt)))
        });

        cipher64.init_random_keys();
        group64.bench_function("saes-decrypt-8", |b| {
            b.iter(|| cipher64.decrypt(black_box(&pt)))
        });
    }
    #[cfg(feature = "parallel")]
    {
        let mut group32 = c.benchmark_group("4 states processing");
        group32.throughput(Throughput::Bytes(32));
        let mut cipher32: SAESx4 = SAESx4::default();
        let mut pt = [0u8; 32];
        SysRng.try_fill_bytes(&mut pt).unwrap();
        let pt = Simd::from_array(pt);
        cipher32.init_random_keys();

        let pt: Simd<u8, 32> = cipher32.encrypt(&pt).into();

        group32.bench_function("saes-encrypt-4", |b| {
            b.iter(|| cipher32.encrypt(black_box(&pt)))
        });

        cipher32.init_random_keys();
        group32.bench_function("saes-decrypt-4", |b| {
            b.iter(|| cipher32.decrypt(black_box(&pt)))
        });
    }
    #[cfg(feature = "parallel")]
    {
        let mut group16 = c.benchmark_group("2 states processing");
        group16.throughput(Throughput::Bytes(16));
        let mut cipher16: SAESx2 = SAESx2::default();
        let mut pt = [0u8; 16];
        SysRng.try_fill_bytes(&mut pt).unwrap();
        let pt = Simd::from_array(pt);
        cipher16.init_random_keys();

        let pt: Simd<u8, 16> = cipher16.encrypt(&pt).into();

        group16.bench_function("saes-encrypt-2", |b| {
            b.iter(|| cipher16.encrypt(black_box(&pt)))
        });

        cipher16.init_random_keys();
        group16.bench_function("saes-decrypt-2", |b| {
            b.iter(|| cipher16.decrypt(black_box(&pt)))
        });
    }
}

criterion_group!(
    name = benches;
    config = Criterion::default().with_measurement(CyclesPerByte);
    targets = criterion_benchmark);
criterion_main!(benches);
