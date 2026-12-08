#![feature(test)] // no tests yet, will need later
#![feature(complex_numbers)]
#![feature(tuple_trait)]
// #![feature(fn_traits)] // Passing trait instead of fn

// #![feature(mpmc_channel)]
// #![feature(core_float_math)]
// #![feature(core_intrinsics)]

use crate::all_sky::naive_cpu::AllSkyNaiveCpu;
use crate::input::Input;
use crate::render::gui::render;
use clap::Parser;

pub mod all_sky;
mod cli;
mod constants;
mod input;
mod render;
mod types;

extern crate core;

fn main() {
    let cli = cli::Cli::parse();

    let input = Input::from_cli(&cli).expect("Failed parsing CLI input");
    // print!("{:?}", input.unwrap().baselines.iter())

    render(input, AllSkyNaiveCpu);

    // input.print_parameters();
}
