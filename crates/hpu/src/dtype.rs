use synapse_sys as sys;

/// Element types Yage moves between host and device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    BF16,
    F16,
    /// FP8 E4M3 as Synapse defines it (`syn_type_fp8_143`).
    F8E4M3,
    /// FP8 E5M2 (`syn_type_fp8_152`).
    F8E5M2,
    I64,
    I32,
    I16,
    I8,
    U8,
}

impl DType {
    pub const fn size_bytes(self) -> u64 {
        match self {
            DType::I64 => 8,
            DType::F32 | DType::I32 => 4,
            DType::BF16 | DType::F16 | DType::I16 => 2,
            DType::F8E4M3 | DType::F8E5M2 | DType::I8 | DType::U8 => 1,
        }
    }

    pub(crate) fn to_synapse(self) -> sys::synDataType {
        match self {
            DType::F32 => sys::synDataType::syn_type_single,
            DType::BF16 => sys::synDataType::syn_type_bf16,
            DType::F16 => sys::synDataType::syn_type_fp16,
            DType::F8E4M3 => sys::synDataType::syn_type_fp8_143,
            DType::F8E5M2 => sys::synDataType::syn_type_fp8_152,
            DType::I64 => sys::synDataType::syn_type_int64,
            DType::I32 => sys::synDataType::syn_type_int32,
            DType::I16 => sys::synDataType::syn_type_int16,
            DType::I8 => sys::synDataType::syn_type_int8,
            DType::U8 => sys::synDataType::syn_type_uint8,
        }
    }
}
