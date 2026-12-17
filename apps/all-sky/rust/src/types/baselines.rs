use crate::constants::Float;
use hdf5_metno::{Error, File};
use ndarray::Array3;

/// Shape (antenna, antenna, [u,v,w])
/// Innermost type stored as 3 element array not CompoundType
/// Relative distance in Uvw: [i][j][..] = -[j][i][..]
pub type Baselines = Array3<Float>;

pub trait BaselinesExtensions {
    fn from_file(file: &hdf5_metno::File) -> Result<Self, hdf5_metno::Error>
    where
        Self: Sized;
}

impl BaselinesExtensions for Baselines {
    fn from_file(file: &File) -> Result<Self, Error>
    where
        Self: Sized,
    {
        file.dataset("baselines")?.read()
    }
}
