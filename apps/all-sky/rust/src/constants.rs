use hdf5_metno::H5Type;
use hdf5_metno::types::{CompoundField, CompoundType, TypeDescriptor};

#[cfg(not(feature = "f64"))]
pub use f32::*;
#[cfg(not(feature = "f64"))]
mod f32 {
    pub type Float = f32;

    pub struct ExtendedComplex(std::num::Complex<f32>);
    pub type Complex = ExtendedComplex;

    pub const PI: f32 = std::f32::consts::PI;
    pub const SPEED_OF_LIGHT: f32 = 299_792_458.0;
}

#[cfg(feature = "f64")]
pub use f64::*;
#[cfg(feature = "f64")]
mod f64 {
    use fftw::plan::C2CPlan64;
    use num_complex::Complex64;

    pub type Float = f64;
    pub struct ExtendedComplex(std::num::Complex<f64>);
    pub type Complex = ExtendedComplex;

    pub const PI: f64 = std::f64::consts::PI;
    pub const SPEED_OF_LIGHT: f64 = 299_792_458.0;
}

/// This conversion seems robust despite size mismatch (f64 in .h5, f32 as type).
/// The reason for this is not understood and not investigated further.
unsafe impl H5Type for ExtendedComplex {
    fn type_descriptor() -> TypeDescriptor {
        TypeDescriptor::Compound(CompoundType {
            fields: vec![
                // Compatible with h5py definition of complex
                CompoundField::typed::<Float>("r", 0, 0),
                CompoundField::typed::<Float>("i", size_of::<Float>(), 1),
            ],
            size: size_of::<Float>() * 2,
        })
    }
}
