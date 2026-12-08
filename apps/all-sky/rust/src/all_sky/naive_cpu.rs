use crate::all_sky::interface::AllSkyImager;
use crate::constants::Float;
use crate::types::{Baselines, Visibilities};

// #[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllSkyNaiveCpu;

impl AllSkyImager for AllSkyNaiveCpu {
    fn all_sky(
        &self,
        pixels: &mut [Float],
        image_size: usize,
        frequency_hz: f64,
        baselines: &Baselines,
        visibilities: &Visibilities,
    ) {
        let bands: Vec<&mut [Float]> = pixels.chunks_mut(image_size as usize).collect();

        for (x, band) in bands.into_iter().enumerate() {
            for (y, pixel) in band.into_iter().enumerate() {
                *pixel = (u32::MAX - ((x as u32 + (x as u32 * y as u32)) * 1e3 as u32)) as Float;
            }
        }
    }

    // Single Threaded
    fn get_parallelism() -> usize {
        1
    }
}
