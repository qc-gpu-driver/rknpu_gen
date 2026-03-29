use anyhow::{Result, bail};

use crate::types::PragmaSpec;

pub fn scan_pragmas(source: &str) -> Result<Vec<PragmaSpec>> {
    let mut pragmas = Vec::new();
    let mut in_block_comment = false;
    let lines = collect_source_lines(source);

    for (index, line) in lines.iter().enumerate() {
        let trimmed = line.trimmed;
        if in_block_comment {
            if trimmed.contains("*/") {
                in_block_comment = false;
            }
            continue;
        }
        if trimmed.starts_with("/*") && !trimmed.contains("*/") {
            in_block_comment = true;
            continue;
        }
        if !trimmed.starts_with("#pragma") {
            continue;
        }

        let statement_line = find_next_statement_line(&lines, index + 1)?;
        pragmas.push(parse_pragma_line(line, &statement_line)?);
    }

    Ok(pragmas)
}

#[derive(Debug, Clone)]
struct SourceLine<'a> {
    raw: &'a str,
    trimmed: &'a str,
    line_number: usize,
    start_offset: usize,
    first_non_ws_col: usize,
    first_non_ws_offset: usize,
}

fn collect_source_lines(source: &str) -> Vec<SourceLine<'_>> {
    let mut lines = Vec::new();
    let mut start_offset = 0;
    for (index, raw) in source.split_inclusive('\n').enumerate() {
        let trimmed = raw.trim();
        let first_non_ws = raw
            .char_indices()
            .find(|(_, ch)| !ch.is_whitespace())
            .map(|(offset, _)| offset)
            .unwrap_or(raw.len());
        lines.push(SourceLine {
            raw,
            trimmed,
            line_number: index + 1,
            start_offset,
            first_non_ws_col: first_non_ws + 1,
            first_non_ws_offset: start_offset + first_non_ws,
        });
        start_offset += raw.len();
    }
    lines
}

fn find_next_statement_line<'a>(
    lines: &'a [SourceLine<'a>],
    start_index: usize,
) -> Result<SourceLine<'a>> {
    let mut in_block_comment = false;
    for (index, line) in lines.iter().enumerate().skip(start_index) {
        let trimmed = line.trimmed;
        if in_block_comment {
            if trimmed.contains("*/") {
                in_block_comment = false;
            }
            continue;
        }
        if trimmed.starts_with("/*") && !trimmed.contains("*/") {
            in_block_comment = true;
            continue;
        }
        if trimmed.is_empty() || trimmed.starts_with("//") {
            continue;
        }
        return Ok(lines[index].clone());
    }
    bail!("pragma is not followed by a statement")
}

fn parse_pragma_line(line: &SourceLine<'_>, statement_line: &SourceLine<'_>) -> Result<PragmaSpec> {
    let trimmed_end_len = line
        .raw
        .trim_end_matches(|ch: char| matches!(ch, ' ' | '\t' | '\r' | '\n'))
        .len();
    let pragma_end_offset = line.start_offset + trimmed_end_len;
    let mut parts = line.trimmed.split_whitespace();
    let Some("#pragma") = parts.next() else {
        bail!("line {} is not a pragma", line.line_number);
    };
    let Some("npu") = parts.next() else {
        bail!("unsupported pragma namespace on line {}", line.line_number);
    };
    let Some("matmul") = parts.next() else {
        bail!(
            "only #pragma npu matmul is supported on line {}",
            line.line_number
        );
    };

    let mut m = None;
    let mut n = None;
    let mut k = None;

    for token in parts {
        let Some((raw_key, raw_value)) = token.split_once('=') else {
            bail!(
                "invalid pragma token '{token}' on line {}",
                line.line_number
            );
        };
        let value = raw_value.parse::<u16>().map_err(|_| {
            anyhow::anyhow!(
                "invalid integer '{raw_value}' for {raw_key} on line {}",
                line.line_number
            )
        })?;
        match raw_key {
            "M" => assign_unique(&mut m, "M", line.line_number, value)?,
            "N" => assign_unique(&mut n, "N", line.line_number, value)?,
            "K" => assign_unique(&mut k, "K", line.line_number, value)?,
            _ => bail!(
                "unknown pragma key '{raw_key}' on line {}",
                line.line_number
            ),
        }
    }

    Ok(PragmaSpec {
        operator: "matmul".to_string(),
        m: m.ok_or_else(|| anyhow::anyhow!("missing M on line {}", line.line_number))?,
        n: n.ok_or_else(|| anyhow::anyhow!("missing N on line {}", line.line_number))?,
        k: k.ok_or_else(|| anyhow::anyhow!("missing K on line {}", line.line_number))?,
        line: line.line_number,
        column: line.first_non_ws_col,
        begin_offset: line.first_non_ws_offset,
        end_offset: pragma_end_offset,
        statement_line: statement_line.line_number,
        statement_col: statement_line.first_non_ws_col,
        statement_offset: statement_line.first_non_ws_offset,
        raw: line.trimmed.to_string(),
    })
}

fn assign_unique(slot: &mut Option<u16>, key: &str, line_number: usize, value: u16) -> Result<()> {
    if slot.replace(value).is_some() {
        bail!("duplicate {key} on line {line_number}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::scan_pragmas;

    #[test]
    fn parses_valid_matmul_pragma() {
        let source = r#"
#pragma npu matmul M=4 N=16 K=32
for (int i = 0; i < 4; i++) {}
"#;
        let pragmas = scan_pragmas(source).expect("pragma should parse");
        assert_eq!(pragmas.len(), 1);
        let pragma = &pragmas[0];
        assert_eq!(pragma.m, 4);
        assert_eq!(pragma.n, 16);
        assert_eq!(pragma.k, 32);
        assert_eq!(pragma.statement_line, 3);
        assert_eq!(pragma.statement_col, 1);
        assert_eq!(pragma.column, 1);
    }

    #[test]
    fn rejects_missing_dimension() {
        let source = r#"
#pragma npu matmul M=4 N=16
for (int i = 0; i < 4; i++) {}
"#;
        let error = scan_pragmas(source).expect_err("missing K should fail");
        assert!(error.to_string().contains("missing K"));
    }

    #[test]
    fn rejects_duplicate_dimension() {
        let source = r#"
#pragma npu matmul M=4 M=8 N=16 K=32
for (int i = 0; i < 4; i++) {}
"#;
        let error = scan_pragmas(source).expect_err("duplicate M should fail");
        assert!(error.to_string().contains("duplicate M"));
    }

    #[test]
    fn rejects_non_integer_dimension() {
        let source = r#"
#pragma npu matmul M=four N=16 K=32
for (int i = 0; i < 4; i++) {}
"#;
        let error = scan_pragmas(source).expect_err("non-integer dimension should fail");
        assert!(error.to_string().contains("invalid integer"));
    }
}
