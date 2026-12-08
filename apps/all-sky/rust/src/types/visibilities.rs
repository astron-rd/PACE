use hdf5_metno::{Error, File};
use ndarray::Array3;

use crate::constants::Complex;

pub type Visibility = Complex;

/// Shape (timestep, correlations, correlations)
/// Cross-correlation per timestep: [0][i][j] = -[-][j][i]
pub type Visibilities = Array3<Visibility>;

pub trait VisibilitiesExtensions {
    fn from_file(file: &hdf5_metno::File) -> Result<Self, hdf5_metno::Error>
    where
        Self: Sized;
}

impl VisibilitiesExtensions for Visibilities {
    fn from_file(file: &File) -> Result<Self, Error>
    where
        Self: Sized,
    {
        file.dataset("visibilities")?.read()
    }
}
