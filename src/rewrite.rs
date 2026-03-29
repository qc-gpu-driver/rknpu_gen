use std::fmt::Write;

use anyhow::{Result, bail};

use crate::types::RegionDocument;

pub fn generate_rewritten_source(source: &str, regions: &[RegionDocument]) -> Result<String> {
    let mut rewritten = source.to_string();
    let mut ordered_regions = regions.iter().collect::<Vec<_>>();
    ordered_regions.sort_by_key(|region| region.annotated_region.pragma_begin_offset);

    for region in ordered_regions.iter().rev() {
        let start = region.annotated_region.pragma_begin_offset;
        let end = region.annotated_region.end_offset;
        if start >= end || end > rewritten.len() {
            bail!(
                "invalid rewrite range for generated entry '{}': {}..{}",
                region.generated_entry,
                start,
                end
            );
        }

        let replacement = format!(
            "(void){}({}, {}, {});",
            region.generated_entry,
            region.matmul_op.a_symbol,
            region.matmul_op.b_symbol,
            region.matmul_op.c_symbol
        );
        rewritten.replace_range(start..end, &replacement);
    }

    let mut declarations = String::new();
    for region in regions {
        writeln!(
            &mut declarations,
            "int {}(const _Float16 *A, const _Float16 *B, float *C);",
            region.generated_entry
        )
        .unwrap();
    }
    writeln!(&mut declarations).unwrap();
    declarations.push_str(&rewritten);
    Ok(declarations)
}
