#![feature(test)]
#![feature(complex_numbers)]
// #![feature(mpmc_channel)]
// #![feature(core_float_math)]
// #![feature(fn_traits)]
// #![feature(core_intrinsics)]

use crate::input::Input;
use clap::Parser;

mod cli;
mod constants;
mod input;
mod types;

extern crate core;

fn main() {
    let cli = cli::Cli::parse();

    let input = Input::from_cli(&cli);
    print!("{:?}", input.unwrap().baselines.iter())

    // input.print_parameters();
}
