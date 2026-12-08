use std::ops::Add;

use hdf5_metno::H5Type;
use num_traits::Zero;

use crate::constants::Float;

/// 3-dimensional array with UVW parameters
#[derive(Clone, Copy, Debug, PartialEq, H5Type)]
#[repr(C)]
pub struct Uvw {
    pub u: Float,
    pub v: Float,
    pub w: Float,
}

impl Uvw {
    pub fn new(u: Float, v: Float, w: Float) -> Self {
        Uvw { u, v, w }
    }
}

impl Add for Uvw {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Uvw {
            u: self.u + rhs.u,
            v: self.v + rhs.v,
            w: self.w + rhs.w,
        }
    }
}

impl Zero for Uvw {
    fn zero() -> Self {
        Self {
            u: 0.0,
            v: 0.0,
            w: 0.0,
        }
    }

    fn is_zero(&self) -> bool {
        self.u == 0.0 && self.v == 0.0 && self.w == 0.0
    }
}
