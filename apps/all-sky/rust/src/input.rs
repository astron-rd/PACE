use crate::cli::Cli;
use crate::types::{Baselines, BaselinesExtensions, Visibilities, VisibilitiesExtensions};
use anyhow::Result;

pub struct Input {
    pub visibilities: Visibilities,
    pub baselines: Baselines,
    pub image_size: u16,
}

impl Input {
    pub fn from_cli(cli: &Cli) -> Result<Self> {
        let file = hdf5_metno::File::open(
            std::env::current_dir()?.join(cli.input_file.as_ref().expect("Not optional")),
        )?;
        let visibilities = Visibilities::from_file(&file)?;
        let baselines = Baselines::from_file(&file)?;
        let image_size = cli.image_size;
        Ok(Self {
            visibilities,
            baselines,
            image_size,
        })
    }
}
