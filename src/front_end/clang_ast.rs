use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result, bail};
use serde_json::Value;

use crate::types::{AnnotatedRegion, PragmaSpec};

#[derive(Debug, Clone)]
pub struct BoundAstRegion {
    pub region: AnnotatedRegion,
    pub function: Value,
    pub loop_stmt: Value,
}

pub fn dump_ast_json(path: &Path) -> Result<Value> {
    let output = Command::new("clang")
        .args(["-x", "c", "-Xclang", "-ast-dump=json", "-fsyntax-only"])
        .arg(path)
        .output()
        .with_context(|| format!("failed to run clang on {}", path.display()))?;
    if !output.status.success() {
        bail!(
            "clang AST dump failed for {}: {}",
            path.display(),
            String::from_utf8_lossy(&output.stderr)
        );
    }
    serde_json::from_slice(&output.stdout).context("failed to parse clang AST JSON")
}

pub fn bind_pragma(input: &Path, ast: &Value, pragma: PragmaSpec) -> Result<BoundAstRegion> {
    let expected_line = pragma.statement_line;
    let expected_offset = pragma.statement_offset;
    let function = find_function_containing_offset(ast, expected_offset)
        .ok_or_else(|| anyhow::anyhow!("no function contains statement on line {expected_line}"))?;
    let for_stmt = find_for_stmt_by_begin_offset(&function, expected_offset).ok_or_else(|| {
        anyhow::anyhow!(
            "no outer ForStmt begins at line {expected_line}, column {} after pragma on line {}",
            pragma.statement_col,
            pragma.line,
        )
    })?;

    let loop_begin_line = node_begin_line(&for_stmt)
        .ok_or_else(|| anyhow::anyhow!("failed to determine bound loop begin line"))?;
    let loop_begin_col = node_begin_col(&for_stmt)
        .ok_or_else(|| anyhow::anyhow!("failed to determine bound loop begin column"))?;
    let loop_begin_offset = node_begin_offset(&for_stmt)
        .ok_or_else(|| anyhow::anyhow!("failed to determine bound loop begin offset"))?;
    let loop_end_line = node_end_line(&for_stmt)
        .ok_or_else(|| anyhow::anyhow!("failed to determine bound loop end line"))?;
    let loop_end_col = node_end_col(&for_stmt)
        .ok_or_else(|| anyhow::anyhow!("failed to determine bound loop end column"))?;
    let loop_end_offset = node_end_offset(&for_stmt)
        .ok_or_else(|| anyhow::anyhow!("failed to determine bound loop end offset"))?;
    let function_name = function
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("bound function is missing a name"))?;

    let file_path = input
        .canonicalize()
        .unwrap_or_else(|_| input.to_path_buf())
        .display()
        .to_string();

    Ok(BoundAstRegion {
        region: AnnotatedRegion {
            pragma_begin_offset: pragma.begin_offset,
            pragma_end_offset: pragma.end_offset,
            pragma,
            file: file_path,
            function_name: function_name.to_string(),
            begin_line: loop_begin_line,
            begin_col: loop_begin_col,
            begin_offset: loop_begin_offset,
            end_line: loop_end_line,
            end_col: loop_end_col,
            end_offset: loop_end_offset,
        },
        function,
        loop_stmt: for_stmt,
    })
}

pub fn bind_pragmas(
    input: &Path,
    ast: &Value,
    pragmas: Vec<PragmaSpec>,
) -> Result<Vec<BoundAstRegion>> {
    let mut bound = Vec::with_capacity(pragmas.len());
    for pragma in pragmas {
        bound.push(bind_pragma(input, ast, pragma)?);
    }
    ensure_non_overlapping_regions(&bound)?;
    Ok(bound)
}

fn ensure_non_overlapping_regions(bound: &[BoundAstRegion]) -> Result<()> {
    for pair in bound.windows(2) {
        let previous = &pair[0].region;
        let current = &pair[1].region;
        if current.pragma_begin_offset < previous.end_offset {
            bail!(
                "annotated regions overlap or nest: pragma on line {} overlaps region ending on line {}",
                current.pragma.line,
                previous.end_line
            );
        }
    }
    Ok(())
}

fn find_function_containing_offset(root: &Value, offset: usize) -> Option<Value> {
    let mut best: Option<Value> = None;
    visit(root, &mut |node| {
        if node_kind(node) != Some("FunctionDecl") {
            return;
        }
        let Some(begin) = node_begin_offset(node) else {
            return;
        };
        let Some(end) = node_end_offset(node) else {
            return;
        };
        if begin <= offset && offset < end && best.is_none() {
            best = Some(node.clone());
        }
    });
    best
}

fn find_for_stmt_by_begin_offset(root: &Value, offset: usize) -> Option<Value> {
    let mut found: Option<Value> = None;
    visit(root, &mut |node| {
        if found.is_some() || node_kind(node) != Some("ForStmt") {
            return;
        }
        if node_begin_offset(node) == Some(offset) {
            found = Some(node.clone());
        }
    });
    found
}

fn visit<F>(node: &Value, visit_fn: &mut F)
where
    F: FnMut(&Value),
{
    if !node.is_object() {
        return;
    }
    visit_fn(node);
    if let Some(inner) = node.get("inner").and_then(Value::as_array) {
        for child in inner {
            visit(child, visit_fn);
        }
    }
}

fn node_kind(node: &Value) -> Option<&str> {
    node.get("kind").and_then(Value::as_str)
}

fn node_begin_line(node: &Value) -> Option<usize> {
    node.pointer("/range/begin/line")
        .and_then(as_usize)
        .or_else(|| node.pointer("/loc/line").and_then(as_usize))
}

fn node_begin_col(node: &Value) -> Option<usize> {
    node.pointer("/range/begin/col")
        .and_then(as_usize)
        .or_else(|| node.pointer("/loc/col").and_then(as_usize))
}

fn node_begin_offset(node: &Value) -> Option<usize> {
    node.pointer("/range/begin/offset").and_then(as_usize)
}

fn node_end_line(node: &Value) -> Option<usize> {
    node.pointer("/range/end/line")
        .and_then(as_usize)
        .or_else(|| node.pointer("/loc/line").and_then(as_usize))
}

fn node_end_col(node: &Value) -> Option<usize> {
    node.pointer("/range/end/col")
        .and_then(as_usize)
        .or_else(|| node.pointer("/loc/col").and_then(as_usize))
}

fn node_end_offset(node: &Value) -> Option<usize> {
    let offset = node.pointer("/range/end/offset").and_then(as_usize)?;
    let token_len = node
        .pointer("/range/end/tokLen")
        .and_then(as_usize)
        .unwrap_or(1);
    Some(offset + token_len)
}

fn as_usize(value: &Value) -> Option<usize> {
    value.as_u64().map(|value| value as usize)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use tempfile::tempdir;

    use crate::front_end::{bind_pragma, bind_pragmas, dump_ast_json, scan_pragmas};

    #[test]
    fn binds_pragma_to_following_for_stmt() {
        let dir = tempdir().expect("tempdir");
        let input = dir.path().join("sample.c");
        let source = r#"
void helper(void) {}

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
        fs::write(&input, source).expect("write source");
        let ast = dump_ast_json(&input).expect("clang AST");
        let pragmas = scan_pragmas(source).expect("parse pragma");
        let bound = bind_pragma(&input, &ast, pragmas[0].clone()).expect("bind pragma");
        assert_eq!(bound.region.function_name, "example");
        assert_eq!(bound.region.begin_line, 6);
        assert_eq!(bound.region.begin_col, 3);
        assert_eq!(bound.region.end_line, 12);
        assert!(bound.region.begin_offset < bound.region.end_offset);
        assert_eq!(bound.region.pragma_begin_offset, pragmas[0].begin_offset);
    }

    #[test]
    fn binds_multiple_pragmas_in_source_order() {
        let dir = tempdir().expect("tempdir");
        let input = dir.path().join("multi.c");
        let source = r#"
void example(const _Float16 *A, const _Float16 *B, float *C, float *D) {
#pragma npu matmul M=4 N=16 K=32
  for (int i = 0; i < 4; i++) {
    C[i] = 0;
  }
#pragma npu matmul M=4 N=16 K=32
  for (int j = 0; j < 16; j++) {
    D[j] = 0;
  }
}
"#;
        fs::write(&input, source).expect("write source");
        let ast = dump_ast_json(&input).expect("clang AST");
        let pragmas = scan_pragmas(source).expect("parse pragmas");
        let bound = bind_pragmas(&input, &ast, pragmas).expect("bind pragmas");
        assert_eq!(bound.len(), 2);
        assert!(bound[0].region.pragma_begin_offset < bound[1].region.pragma_begin_offset);
        assert_eq!(bound[0].region.begin_line, 4);
        assert_eq!(bound[1].region.begin_line, 8);
    }

    #[test]
    fn rejects_overlapping_regions() {
        let dir = tempdir().expect("tempdir");
        let input = dir.path().join("nested.c");
        let source = r#"
void example(const _Float16 *A, const _Float16 *B, float *C) {
#pragma npu matmul M=4 N=16 K=32
  for (int i = 0; i < 4; i++) {
#pragma npu matmul M=4 N=16 K=32
    for (int j = 0; j < 16; j++) {
      C[j] = 0;
    }
  }
}
"#;
        fs::write(&input, source).expect("write source");
        let ast = dump_ast_json(&input).expect("clang AST");
        let pragmas = scan_pragmas(source).expect("parse pragmas");
        let error = bind_pragmas(&input, &ast, pragmas).expect_err("nested pragmas must fail");
        assert!(error.to_string().contains("overlap or nest"));
    }
}
