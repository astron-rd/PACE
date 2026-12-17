use std::path::PathBuf;

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(version, about, long_about = Some("all-sky is the process of mapping an image plane on a celestial sphere using correlated visibilities and baselines"))]
pub struct Cli {
    #[arg(long, short = 's', default_value = "256")]
    pub image_size: usize,

    /// Input file, HDF5 should contain baselines and visibilities
    #[arg(short = 'i', long, value_name = "INPUT_PATH", required = true)]
    pub input_file: Option<PathBuf>,

    /// Output file path
    #[arg(short = 'o', long, value_name = "OUTPUT_PATH")]
    pub output_file: Option<PathBuf>,

    /// Output timing data
    #[arg(long, short = 't', default_value=None, value_name = "OUTPUT_PATH")]
    pub timing_output: Option<PathBuf>,
}
