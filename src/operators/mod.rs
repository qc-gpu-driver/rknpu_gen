pub mod matmul;

use anyhow::{Result, bail};

use crate::front_end::BoundAstRegion;
use crate::types::MatmulOp;

pub fn analyze_region(region: &BoundAstRegion) -> Result<MatmulOp> {
    match region.region.pragma.operator.as_str() {
        "matmul" => {
            let extracted = matmul::frontend::extract(region)?;
            matmul::validator::validate(region, extracted)
        }
        unsupported => bail!("unsupported operator '{unsupported}'"),
    }
}
