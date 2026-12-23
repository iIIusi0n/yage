//! What the examples share: setup, dump reading, error measures and tensor binding.
#![allow(dead_code, reason = "each example uses some of these")]

use std::collections::HashMap;
use std::error::Error;
use std::path::PathBuf;

use checkpoint::{Checkpoint, Dtype};
use half::bf16;
use hpu::{Binding, Device, DeviceBuffer, Recipe, Transfer};
use nemochonk::Resident;

/// The checkpoint directory `YAGE_MODEL` names.
pub fn model_dir() -> Result<PathBuf, Box<dyn Error>> {
    Ok(PathBuf::from(std::env::var_os("YAGE_MODEL").ok_or("set YAGE_MODEL to the checkpoint directory")?))
}

pub fn transfer(device: &Device) -> hpu::Result<Transfer> {
    Transfer::new(device, 64 << 20)
}

/// A dump's BF16 or F32 tensor as f32.
pub fn golden(dump: &Checkpoint, name: &str) -> Option<Vec<f32>> {
    match dump.info(name).ok()?.dtype {
        Dtype::BF16 => Some(dump.read::<bf16>(name, Dtype::BF16).ok()?.iter().map(|v| v.to_f32()).collect()),
        Dtype::F32 => dump.read::<f32>(name, Dtype::F32).ok(),
        _ => None,
    }
}

/// Relative RMS error of `got` against `want`, summed in f64 in order.
pub fn rel_rms(got: impl IntoIterator<Item = f32>, want: impl IntoIterator<Item = f32>) -> f64 {
    let (mut err, mut norm) = (0f64, 0f64);
    for (a, b) in got.into_iter().zip(want) {
        err += f64::from(a - b).powi(2);
        norm += f64::from(b).powi(2);
    }
    (err / norm.max(f64::MIN_POSITIVE)).sqrt()
}

/// A device buffer for each tensor of `recipe` that is not resident, by name.
pub fn scratch(device: &Device, recipe: &Recipe, resident: &Resident) -> hpu::Result<HashMap<String, DeviceBuffer>> {
    let mut scratch = HashMap::new();
    for spec in recipe.tensors() {
        if resident.get(&spec.name).is_none() {
            scratch.insert(spec.name.clone(), DeviceBuffer::new(device, spec.bytes())?);
        }
    }
    Ok(scratch)
}

/// The buffer of the tensor `name`: resident, else from [`scratch`].
pub fn buffer<'a>(
    name: &str,
    resident: &'a Resident,
    scratch: &'a HashMap<String, DeviceBuffer>,
) -> Option<&'a DeviceBuffer> {
    resident.get(name).or_else(|| scratch.get(name))
}

/// The tensors of `recipe` bound to their [`buffer`]s.
pub fn bindings<'a>(
    recipe: &Recipe,
    resident: &'a Resident,
    scratch: &'a HashMap<String, DeviceBuffer>,
) -> Vec<Binding<'a>> {
    let bind = |name: &str| Binding::from(buffer(name, resident, scratch).expect("a resident or scratch buffer"));
    recipe.tensors().iter().map(|spec| bind(&spec.name)).collect()
}
