use crate::bench_naive::bench_naive_cpu;
use criterion::{criterion_group, criterion_main};

pub mod bench_naive;

criterion_group!(benches, bench_naive_cpu);
criterion_main!(benches);
