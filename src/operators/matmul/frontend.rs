use std::collections::BTreeMap;

use anyhow::{Context, Result, bail};
use serde_json::Value;

use crate::front_end::BoundAstRegion;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopExtract {
    pub var: String,
    pub bound: u16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinearIndex {
    pub base: String,
    pub outer_var: String,
    pub outer_multiplier: u16,
    pub inner_var: String,
}

#[derive(Debug, Clone)]
pub struct ExtractedMatmul {
    pub function_name: String,
    pub param_types: BTreeMap<String, String>,
    pub outer: LoopExtract,
    pub middle: LoopExtract,
    pub inner: LoopExtract,
    pub accumulator_name: String,
    pub accumulator_type: String,
    pub input_a: LinearIndex,
    pub input_b: LinearIndex,
    pub output: LinearIndex,
}

pub fn extract(region: &BoundAstRegion) -> Result<ExtractedMatmul> {
    let function_name = region.region.function_name.clone();
    let param_types = extract_param_types(&region.function)?;

    let (outer_loop, outer_body) =
        parse_for_loop(&region.loop_stmt).context("failed to parse outer loop")?;
    let middle_for = peel_wrappers(outer_body);
    if kind_of(middle_for) != Some("ForStmt") {
        bail!("outer loop body must be a nested ForStmt");
    }
    let (middle_loop, middle_body) =
        parse_for_loop(middle_for).context("failed to parse middle loop")?;
    let middle_body = peel_wrappers(middle_body);
    if kind_of(middle_body) != Some("CompoundStmt") {
        bail!("middle loop body must be a compound statement");
    }
    let statements = significant_children(middle_body);
    if statements.len() != 3 {
        bail!(
            "middle loop body must contain exactly accumulator declaration, inner loop, and store; found {}",
            statements.len()
        );
    }

    let (accumulator_name, accumulator_type) = parse_accumulator_decl(statements[0])?;

    let inner_for = peel_wrappers(statements[1]);
    if kind_of(inner_for) != Some("ForStmt") {
        bail!("third statement in middle loop body must be the inner ForStmt");
    }
    let (inner_loop, inner_body) =
        parse_for_loop(inner_for).context("failed to parse inner loop")?;
    let update_stmt = peel_wrappers(inner_body);
    let (lhs_acc, input_a, input_b) = parse_accumulator_update(update_stmt)?;
    if lhs_acc != accumulator_name {
        bail!("inner accumulation must write back into accumulator '{accumulator_name}'");
    }

    let (output, rhs_acc) = parse_output_store(statements[2])?;
    if rhs_acc != accumulator_name {
        bail!("output store must assign accumulator '{accumulator_name}'");
    }

    Ok(ExtractedMatmul {
        function_name,
        param_types,
        outer: outer_loop,
        middle: middle_loop,
        inner: inner_loop,
        accumulator_name,
        accumulator_type,
        input_a,
        input_b,
        output,
    })
}

fn extract_param_types(function: &Value) -> Result<BTreeMap<String, String>> {
    let mut result = BTreeMap::new();
    for child in significant_children(function) {
        if kind_of(child) != Some("ParmVarDecl") {
            continue;
        }
        let name = child
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("parameter missing name"))?;
        let qual_type = child
            .pointer("/type/qualType")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("parameter {name} missing qualType"))?;
        result.insert(name.to_string(), qual_type.to_string());
    }
    Ok(result)
}

fn parse_for_loop(node: &Value) -> Result<(LoopExtract, &Value)> {
    let children = significant_children(node);
    let init = children
        .iter()
        .find(|child| kind_of(child) == Some("DeclStmt"))
        .copied()
        .ok_or_else(|| anyhow::anyhow!("for loop is missing initializer declaration"))?;
    let condition = children
        .iter()
        .find(|child| {
            kind_of(child) == Some("BinaryOperator")
                && child.get("opcode").and_then(Value::as_str) == Some("<")
        })
        .copied()
        .ok_or_else(|| anyhow::anyhow!("for loop is missing '<' condition"))?;
    let increment = children
        .iter()
        .find(|child| {
            kind_of(child) == Some("UnaryOperator")
                && child.get("opcode").and_then(Value::as_str) == Some("++")
        })
        .copied()
        .ok_or_else(|| anyhow::anyhow!("for loop is missing '++' increment"))?;
    let body = children
        .last()
        .copied()
        .ok_or_else(|| anyhow::anyhow!("for loop is missing a body"))?;

    let var_decl = significant_children(init)
        .into_iter()
        .find(|child| kind_of(child) == Some("VarDecl"))
        .ok_or_else(|| anyhow::anyhow!("initializer declaration is missing a variable"))?;
    let var_name = var_decl
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("loop variable is missing a name"))?;
    let init_value = initializer_integer(var_decl)?;
    if init_value != 0 {
        bail!("loop variable '{var_name}' must initialize to 0");
    }
    let bound = condition_bound(condition, var_name)?;
    increment_target_matches(increment, var_name)?;

    Ok((
        LoopExtract {
            var: var_name.to_string(),
            bound,
        },
        body,
    ))
}

fn parse_accumulator_decl(node: &Value) -> Result<(String, String)> {
    let decl = significant_children(node)
        .into_iter()
        .find(|child| kind_of(child) == Some("VarDecl"))
        .ok_or_else(|| anyhow::anyhow!("accumulator declaration is missing a variable"))?;
    let name = decl
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("accumulator variable is missing a name"))?;
    let qual_type = decl
        .pointer("/type/qualType")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("accumulator variable is missing a type"))?;
    let init_value = initializer_integer(decl)?;
    if init_value != 0 {
        bail!("accumulator '{name}' must initialize to 0");
    }
    Ok((name.to_string(), qual_type.to_string()))
}

fn parse_accumulator_update(node: &Value) -> Result<(String, LinearIndex, LinearIndex)> {
    let node = peel_wrappers(node);
    if kind_of(node) != Some("CompoundAssignOperator")
        || node.get("opcode").and_then(Value::as_str) != Some("+=")
    {
        bail!("inner loop body must be a '+=' accumulation");
    }
    let children = significant_children(node);
    if children.len() != 2 {
        bail!("'+=' accumulation must have exactly two operands");
    }
    let lhs = decl_ref_name(children[0])
        .ok_or_else(|| anyhow::anyhow!("accumulation lhs must be a variable"))?;
    let rhs = peel_wrappers(children[1]);
    if kind_of(rhs) != Some("BinaryOperator")
        || rhs.get("opcode").and_then(Value::as_str) != Some("*")
    {
        bail!("accumulation rhs must be a multiplication");
    }
    let operands = significant_children(rhs);
    if operands.len() != 2 {
        bail!("multiplication must have exactly two operands");
    }
    let input_a = parse_array_access(operands[0])?;
    let input_b = parse_array_access(operands[1])?;
    Ok((lhs, input_a, input_b))
}

fn parse_output_store(node: &Value) -> Result<(LinearIndex, String)> {
    let node = peel_wrappers(node);
    if kind_of(node) != Some("BinaryOperator")
        || node.get("opcode").and_then(Value::as_str) != Some("=")
    {
        bail!("output write must be a simple assignment");
    }
    let children = significant_children(node);
    if children.len() != 2 {
        bail!("output assignment must have exactly two operands");
    }
    let output = parse_array_access(children[0])?;
    let rhs = decl_ref_name(children[1])
        .ok_or_else(|| anyhow::anyhow!("assignment rhs must be the accumulator"))?;
    Ok((output, rhs))
}

fn parse_array_access(node: &Value) -> Result<LinearIndex> {
    let node = peel_wrappers(node);
    if kind_of(node) != Some("ArraySubscriptExpr") {
        bail!("expected an array subscript expression");
    }
    let children = significant_children(node);
    if children.len() != 2 {
        bail!("array subscript must have base and index");
    }
    let base = decl_ref_name(children[0])
        .ok_or_else(|| anyhow::anyhow!("array base must be a named pointer"))?;
    let (outer_var, outer_multiplier, inner_var) = parse_linear_index(children[1])?;
    Ok(LinearIndex {
        base,
        outer_var,
        outer_multiplier,
        inner_var,
    })
}

fn parse_linear_index(node: &Value) -> Result<(String, u16, String)> {
    let node = peel_wrappers(node);
    if kind_of(node) != Some("BinaryOperator")
        || node.get("opcode").and_then(Value::as_str) != Some("+")
    {
        bail!("index expression must be of the form outer * CONST + inner");
    }
    let children = significant_children(node);
    if children.len() != 2 {
        bail!("index expression must have two operands");
    }
    let product = peel_wrappers(children[0]);
    let inner = decl_ref_name(children[1])
        .ok_or_else(|| anyhow::anyhow!("index tail must be a loop variable"))?;
    if kind_of(product) != Some("BinaryOperator")
        || product.get("opcode").and_then(Value::as_str) != Some("*")
    {
        bail!("index head must be a multiplication");
    }
    let factors = significant_children(product);
    if factors.len() != 2 {
        bail!("index multiplication must have exactly two operands");
    }
    let outer = decl_ref_name(factors[0])
        .ok_or_else(|| anyhow::anyhow!("index multiplier lhs must be a loop variable"))?;
    let multiplier = integer_literal_value(factors[1])?;
    Ok((outer, multiplier, inner))
}

fn condition_bound(node: &Value, expected_var: &str) -> Result<u16> {
    let children = significant_children(node);
    if children.len() != 2 {
        bail!("loop condition must have exactly two operands");
    }
    let lhs = decl_ref_name(children[0])
        .ok_or_else(|| anyhow::anyhow!("loop condition lhs must be loop variable"))?;
    if lhs != expected_var {
        bail!("loop condition must compare loop variable '{expected_var}'");
    }
    integer_literal_value(children[1])
}

fn increment_target_matches(node: &Value, expected_var: &str) -> Result<()> {
    let child = significant_children(node)
        .into_iter()
        .next()
        .ok_or_else(|| anyhow::anyhow!("increment is missing its operand"))?;
    let target = decl_ref_name(child)
        .ok_or_else(|| anyhow::anyhow!("increment operand must be loop variable"))?;
    if target != expected_var {
        bail!("increment must target loop variable '{expected_var}'");
    }
    Ok(())
}

fn initializer_integer(node: &Value) -> Result<i64> {
    let init = significant_children(node)
        .into_iter()
        .next()
        .ok_or_else(|| anyhow::anyhow!("variable declaration is missing initializer"))?;
    let init = peel_wrappers(init);
    match kind_of(init) {
        Some("IntegerLiteral") => init
            .get("value")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("integer literal missing value"))?
            .parse::<i64>()
            .context("failed to parse integer literal"),
        Some("FloatingLiteral") => {
            let raw = init
                .get("value")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow::anyhow!("floating literal missing value"))?;
            let parsed = raw
                .parse::<f64>()
                .context("failed to parse floating literal")?;
            if parsed != 0.0 {
                bail!("initializer must be zero");
            }
            Ok(0)
        }
        _ => bail!("initializer must be an integer or zero-valued float literal"),
    }
}

fn integer_literal_value(node: &Value) -> Result<u16> {
    let node = peel_wrappers(node);
    if kind_of(node) != Some("IntegerLiteral") {
        bail!("expected integer literal");
    }
    let value = node
        .get("value")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("integer literal missing value"))?
        .parse::<u16>()
        .context("failed to parse integer literal")?;
    Ok(value)
}

fn decl_ref_name(node: &Value) -> Option<String> {
    let node = peel_wrappers(node);
    if kind_of(node) != Some("DeclRefExpr") {
        return None;
    }
    node.pointer("/referencedDecl/name")
        .and_then(Value::as_str)
        .or_else(|| node.get("name").and_then(Value::as_str))
        .map(ToString::to_string)
}

fn peel_wrappers(mut node: &Value) -> &Value {
    loop {
        match kind_of(node) {
            Some("ImplicitCastExpr") | Some("ParenExpr") => {
                if let Some(child) = significant_children(node).into_iter().next() {
                    node = child;
                } else {
                    return node;
                }
            }
            _ => return node,
        }
    }
}

fn significant_children(node: &Value) -> Vec<&Value> {
    node.get("inner")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|child| {
            child
                .as_object()
                .map(|map| !map.is_empty())
                .unwrap_or(false)
        })
        .collect()
}

fn kind_of(node: &Value) -> Option<&str> {
    node.get("kind").and_then(Value::as_str)
}
