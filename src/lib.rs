pub mod front_end;
pub mod operators;
mod rewrite;
pub mod types;

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};

use crate::types::{GeneratedArtifact, IrDocument, RegionDocument};

pub fn generate(input: &Path, out_dir: &Path) -> Result<GeneratedArtifact> {
    emit_artifacts(input, out_dir, false)
}

pub fn rewrite(input: &Path, out_dir: &Path) -> Result<GeneratedArtifact> {
    emit_artifacts(input, out_dir, true)
}

fn emit_artifacts(input: &Path, out_dir: &Path, emit_rewritten: bool) -> Result<GeneratedArtifact> {
    let source = fs::read_to_string(input)
        .with_context(|| format!("failed to read source file {}", input.display()))?;
    let document = build_ir_document(input, &source)?;
    let generated_c = operators::matmul::codegen::generate_c(&document.regions)?;

    fs::create_dir_all(out_dir)
        .with_context(|| format!("failed to create output dir {}", out_dir.display()))?;
    let stem = input
        .file_stem()
        .and_then(|stem| stem.to_str())
        .ok_or_else(|| anyhow::anyhow!("input file {} has no usable stem", input.display()))?;

    let ir_path = out_dir.join(format!("{stem}.ir.json"));
    let c_path = out_dir.join(format!("{stem}.rknpu.c"));
    let rewritten_path = emit_rewritten.then(|| out_dir.join(format!("{stem}.rewritten.c")));
    let rewritten_c = if emit_rewritten {
        Some(rewrite::generate_rewritten_source(
            &source,
            &document.regions,
        )?)
    } else {
        None
    };

    fs::write(
        &ir_path,
        serde_json::to_string_pretty(&document).context("failed to serialize IR document")?,
    )
    .with_context(|| format!("failed to write {}", ir_path.display()))?;
    fs::write(&c_path, &generated_c)
        .with_context(|| format!("failed to write {}", c_path.display()))?;
    if let (Some(path), Some(text)) = (&rewritten_path, &rewritten_c) {
        fs::write(path, text).with_context(|| format!("failed to write {}", path.display()))?;
    }

    let generated_entries = document
        .regions
        .iter()
        .map(|region| region.generated_entry.clone())
        .collect();

    Ok(GeneratedArtifact {
        ir_path,
        c_path,
        rewritten_path,
        document,
        generated_c,
        rewritten_c,
        generated_entries,
    })
}

fn build_ir_document(input: &Path, source: &str) -> Result<IrDocument> {
    let ast = front_end::dump_ast_json(input)?;
    let pragmas = front_end::scan_pragmas(source)?;
    if pragmas.is_empty() {
        bail!(
            "no supported #pragma npu matmul directive found in {}",
            input.display()
        );
    }

    let bound_regions = front_end::bind_pragmas(input, &ast, pragmas)?;
    let mut regions = Vec::with_capacity(bound_regions.len());
    for (index, bound) in bound_regions.iter().enumerate() {
        let matmul = operators::analyze_region(bound)?;
        let task_ir = operators::matmul::lower::lower_matmul(&matmul)?;
        regions.push(RegionDocument {
            pragma_spec: bound.region.pragma.clone(),
            annotated_region: bound.region.clone(),
            matmul_op: matmul,
            task_ir,
            generated_entry: generated_entry_name(&bound.region.function_name, index),
        });
    }

    let input_file = input
        .canonicalize()
        .unwrap_or_else(|_| input.to_path_buf())
        .display()
        .to_string();

    Ok(IrDocument {
        input_file,
        regions,
    })
}

fn generated_entry_name(function_name: &str, index: usize) -> String {
    format!("{function_name}_npu_{index}_run")
}
