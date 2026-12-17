use crate::constants::Float;
use crate::types::{Baselines, Visibilities};

/// Dyn compatible trait to pass different implementations off all sky imagers to underlying
/// benchmark & render methods
pub trait AllSkyImager {
    /// Generate an all sky image for the given image_size, frequency, baselines and correlated
    /// visibilities. Put the result in pixels. The implementation should assume a W term of 0.
    ///
    /// For more information about all sky imaging refer to equation 3.9 in
    /// 'Analysis of the Interferometer Response' 10.1007/978-3-319-44431-4_3.
    /// by Thompson, Anthony & Moran, James & Swenson, George. (2017).
    ///
    /// Pixels are expected to be of size image_size * image_size. This should not be checked in
    /// performance evaluations but is allowed to be checked in debug builds / tests.
    ///
    /// Similarly, Baselines[x*2][y*2] = visibilities[x][y] should hold and is allowed to be asserted
    /// in debug builds / tests.
    fn all_sky(
        &self,
        pixels: &mut [Float],
        image_size: usize,
        frequency_hz: f64,
        baselines: &Baselines,
        visibilities: &Visibilities,
    ); //where Self: Sized;

    /// The expected number of concurrently executing processing units:
    ///     Not instructions in flight, not number of active ALUs, not SIMD
    ///     For CPU, active logical or physical cores
    ///     For GPU, active CUDA + Tensor cores
    fn get_parallelism() -> usize
    where
        Self: Sized;
}
