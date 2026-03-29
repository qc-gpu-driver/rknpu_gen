use anyhow::{Result, bail};

use crate::front_end::BoundAstRegion;
use crate::types::MatmulOp;

use super::frontend::ExtractedMatmul;

pub fn validate(region: &BoundAstRegion, extracted: ExtractedMatmul) -> Result<MatmulOp> {
    let pragma = &region.region.pragma;
    if extracted.outer.bound != pragma.m {
        bail!(
            "outer loop bound {} does not match pragma M={}",
            extracted.outer.bound,
            pragma.m
        );
    }
    if extracted.middle.bound != pragma.n {
        bail!(
            "middle loop bound {} does not match pragma N={}",
            extracted.middle.bound,
            pragma.n
        );
    }
    if extracted.inner.bound != pragma.k {
        bail!(
            "inner loop bound {} does not match pragma K={}",
            extracted.inner.bound,
            pragma.k
        );
    }

    validate_fp16_pointer(
        extracted.param_types.get(&extracted.input_a.base),
        &extracted.input_a.base,
    )?;
    validate_fp16_pointer(
        extracted.param_types.get(&extracted.input_b.base),
        &extracted.input_b.base,
    )?;
    let output_type = extracted
        .param_types
        .get(&extracted.output.base)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "output symbol '{}' is not a function parameter",
                extracted.output.base
            )
        })?;
    if output_type != "float *" {
        bail!(
            "output pointer '{}' must have type float *, got {}",
            extracted.output.base,
            output_type
        );
    }
    if extracted.accumulator_type != "float" {
        bail!(
            "accumulator '{}' must have type float, got {}",
            extracted.accumulator_name,
            extracted.accumulator_type
        );
    }

    if extracted.input_a.outer_var != extracted.outer.var
        || extracted.input_a.outer_multiplier != pragma.k
        || extracted.input_a.inner_var != extracted.inner.var
    {
        bail!("A access must be exactly A[i * K + k]");
    }
    if extracted.input_b.outer_var != extracted.inner.var
        || extracted.input_b.outer_multiplier != pragma.n
        || extracted.input_b.inner_var != extracted.middle.var
    {
        bail!("B access must be exactly B[k * N + j]");
    }
    if extracted.output.outer_var != extracted.outer.var
        || extracted.output.outer_multiplier != pragma.n
        || extracted.output.inner_var != extracted.middle.var
    {
        bail!("output store must be exactly C[i * N + j]");
    }

    Ok(MatmulOp {
        source: region.region.clone(),
        m: pragma.m,
        n: pragma.n,
        k: pragma.k,
        a_symbol: extracted.input_a.base,
        b_symbol: extracted.input_b.base,
        c_symbol: extracted.output.base,
        a_element_type: "_Float16".to_string(),
        b_element_type: "_Float16".to_string(),
        c_element_type: "float".to_string(),
        accumulator_symbol: extracted.accumulator_name,
        loop_variables: [
            extracted.outer.var,
            extracted.middle.var,
            extracted.inner.var,
        ],
    })
}

fn validate_fp16_pointer(param_type: Option<&String>, symbol: &str) -> Result<()> {
    let param_type = param_type
        .ok_or_else(|| anyhow::anyhow!("symbol '{symbol}' is not a function parameter"))?;
    match param_type.as_str() {
        "_Float16 *" | "const _Float16 *" => Ok(()),
        other => {
            bail!("symbol '{symbol}' must have type _Float16 * or const _Float16 *, got {other}")
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use tempfile::tempdir;

    use crate::front_end::{bind_pragma, dump_ast_json, scan_pragmas};
    use crate::operators::matmul::{frontend, validator};

    fn validate_source(source: &str) -> Result<(), String> {
        let dir = tempdir().expect("tempdir");
        let input = dir.path().join("validate.c");
        fs::write(&input, source).expect("write source");
        let ast = dump_ast_json(&input).expect("clang AST");
        let pragma = scan_pragmas(source).expect("scan pragma").remove(0);
        let bound = bind_pragma(&input, &ast, pragma).expect("bind pragma");
        let extracted = frontend::extract(&bound).map_err(|err| err.to_string())?;
        validator::validate(&bound, extracted)
            .map(|_| ())
            .map_err(|err| err.to_string())
    }

    #[test]
    fn accepts_strict_fp16_matmul() {
        let source = r#"
void example(const _Float16 *A, const _Float16 *B, float *C) {
#pragma npu matmul M=4 N=16 K=32
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 16; j++) {
      float acc = 0;
      for (int k = 0; k < 32; k++)
        acc += A[i * 32 + k] * B[k * 16 + j];
      C[i * 16 + j] = acc;
    }
}
"#;
        validate_source(source).expect("strict matmul should validate");
    }

    #[test]
    fn rejects_wrong_loop_order() {
        let source = r#"
void example(const _Float16 *A, const _Float16 *B, float *C) {
#pragma npu matmul M=4 N=16 K=32
  for (int j = 0; j < 16; j++)
    for (int i = 0; i < 4; i++) {
      float acc = 0;
      for (int k = 0; k < 32; k++)
        acc += A[i * 32 + k] * B[k * 16 + j];
      C[i * 16 + j] = acc;
    }
}
"#;
        let error = validate_source(source).expect_err("wrong loop order should fail");
        assert!(error.contains("outer loop bound") || error.contains("A access"));
    }

    #[test]
    fn rejects_missing_zero_accumulator() {
        let source = r#"
void example(const _Float16 *A, const _Float16 *B, float *C) {
#pragma npu matmul M=4 N=16 K=32
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 16; j++) {
      float acc = 1;
      for (int k = 0; k < 32; k++)
        acc += A[i * 32 + k] * B[k * 16 + j];
      C[i * 16 + j] = acc;
    }
}
"#;
        let error = validate_source(source).expect_err("non-zero accumulator must fail");
        assert!(error.contains("initialize to 0"));
    }

    #[test]
    fn rejects_wrong_store_shape() {
        let source = r#"
void example(const _Float16 *A, const _Float16 *B, float *C) {
#pragma npu matmul M=4 N=16 K=32
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 16; j++) {
      float acc = 0;
      for (int k = 0; k < 32; k++)
        acc += A[i * 32 + k] * B[k * 16 + j];
      C[j * 4 + i] = acc;
    }
}
"#;
        let error = validate_source(source).expect_err("wrong output shape must fail");
        assert!(error.contains("C[i * N + j]"));
    }

    #[test]
    fn rejects_wrong_b_index_shape() {
        let source = r#"
void example(const _Float16 *A, const _Float16 *B, float *C) {
#pragma npu matmul M=4 N=16 K=32
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 16; j++) {
      float acc = 0;
      for (int k = 0; k < 32; k++)
        acc += A[i * 32 + k] * B[j * 32 + k];
      C[i * 16 + j] = acc;
    }
}
"#;
        let error = validate_source(source).expect_err("wrong B index must fail");
        assert!(error.contains("B[k * N + j]"));
    }

    #[test]
    fn rejects_wrong_pointer_type() {
        let source = r#"
void example(const float *A, const _Float16 *B, float *C) {
#pragma npu matmul M=4 N=16 K=32
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 16; j++) {
      float acc = 0;
      for (int k = 0; k < 32; k++)
        acc += A[i * 32 + k] * B[k * 16 + j];
      C[i * 16 + j] = acc;
    }
}
"#;
        let error = validate_source(source).expect_err("wrong pointer type must fail");
        assert!(error.contains("must have type _Float16 *"));
    }

    #[test]
    fn rejects_pragma_loop_mismatch() {
        let source = r#"
void example(const _Float16 *A, const _Float16 *B, float *C) {
#pragma npu matmul M=8 N=16 K=32
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 16; j++) {
      float acc = 0;
      for (int k = 0; k < 32; k++)
        acc += A[i * 32 + k] * B[k * 16 + j];
      C[i * 16 + j] = acc;
    }
}
"#;
        let error = validate_source(source).expect_err("M mismatch must fail");
        assert!(error.contains("does not match pragma M=8"));
    }
}
