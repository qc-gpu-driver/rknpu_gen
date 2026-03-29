use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;
use tempfile::tempdir;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn example_input() -> PathBuf {
    repo_root().join("src/example/matmul_fp16.c")
}

fn multi_example_input() -> PathBuf {
    repo_root().join("src/example/matmul_fp16_multi.c")
}

fn generated_paths(out_dir: &Path, stem: &str) -> (PathBuf, PathBuf) {
    (
        out_dir.join(format!("{stem}.ir.json")),
        out_dir.join(format!("{stem}.rknpu.c")),
    )
}

fn rewritten_path(out_dir: &Path, stem: &str) -> PathBuf {
    out_dir.join(format!("{stem}.rewritten.c"))
}

#[test]
fn generated_ir_contains_expected_fields() {
    let temp = tempdir().expect("tempdir");
    let artifact =
        rknpu_gen::generate(&example_input(), temp.path()).expect("generation should succeed");
    let ir_text = fs::read_to_string(&artifact.ir_path).expect("read IR");
    let ir: Value = serde_json::from_str(&ir_text).expect("valid IR JSON");

    assert_eq!(ir["regions"].as_array().expect("regions").len(), 1);
    assert_eq!(ir["regions"][0]["matmul_op"]["m"], 4);
    assert_eq!(ir["regions"][0]["matmul_op"]["n"], 16);
    assert_eq!(ir["regions"][0]["matmul_op"]["k"], 32);
    assert_eq!(
        ir["regions"][0]["task_ir"]["regcmd_words"]
            .as_array()
            .expect("regcmd array")
            .len(),
        112
    );
    assert_eq!(ir["regions"][0]["task_ir"]["task_desc"]["regcfg_amount"], 104);
    assert_eq!(ir["regions"][0]["task_ir"]["task_desc"]["enable_mask"], 13);
    assert_eq!(ir["regions"][0]["task_ir"]["submit_desc"]["flags"], 5);
    assert_eq!(
        artifact.generated_entries,
        vec!["example_matmul_npu_0_run".to_string()]
    );
}

#[test]
fn generated_c_contains_runtime_scaffold() {
    let temp = tempdir().expect("tempdir");
    let artifact =
        rknpu_gen::generate(&example_input(), temp.path()).expect("generation should succeed");
    let generated = fs::read_to_string(&artifact.c_path).expect("read generated C");

    assert!(generated.contains("example_matmul_npu_0_run"));
    assert!(generated.contains("struct rknpu_task"));
    assert!(generated.contains("struct rknpu_submit"));
    assert!(generated.contains("generated_weight_fp16_index"));
    assert!(generated.contains("rknpu_support_submit"));
}

#[test]
fn cli_generates_sidecar_artifacts() {
    let temp = tempdir().expect("tempdir");
    let status = Command::new(env!("CARGO_BIN_EXE_rknpu_gen"))
        .arg("generate")
        .arg(example_input())
        .arg("--out-dir")
        .arg(temp.path())
        .status()
        .expect("run CLI");
    assert!(status.success());

    let (ir_path, c_path) = generated_paths(temp.path(), "matmul_fp16");
    assert!(ir_path.is_file(), "missing {}", ir_path.display());
    assert!(c_path.is_file(), "missing {}", c_path.display());
}

#[test]
fn generated_c_compiles_with_support_layer() {
    let temp = tempdir().expect("tempdir");
    let artifact =
        rknpu_gen::generate(&example_input(), temp.path()).expect("generation should succeed");
    let support_dir = repo_root().join("c_support");
    let support_c = support_dir.join("rknpu_support.c");

    let output = Command::new("clang")
        .arg("-I")
        .arg(&support_dir)
        .arg("-fsyntax-only")
        .arg(&artifact.c_path)
        .arg(&support_c)
        .output()
        .expect("run clang");

    if !output.status.success() {
        panic!(
            "clang compile-only check failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn multi_region_generation_aggregates_regions() {
    let temp = tempdir().expect("tempdir");
    let artifact = rknpu_gen::generate(&multi_example_input(), temp.path())
        .expect("generation should succeed");
    let ir_text = fs::read_to_string(&artifact.ir_path).expect("read IR");
    let ir: Value = serde_json::from_str(&ir_text).expect("valid IR JSON");
    let generated = fs::read_to_string(&artifact.c_path).expect("read generated C");

    assert_eq!(ir["regions"].as_array().expect("regions").len(), 2);
    assert_eq!(
        artifact.generated_entries,
        vec![
            "first_matmul_npu_0_run".to_string(),
            "second_matmul_npu_1_run".to_string()
        ]
    );
    assert!(generated.contains("first_matmul_npu_0_run"));
    assert!(generated.contains("second_matmul_npu_1_run"));
}

#[test]
fn rewrite_generates_sidecar_and_compiles() {
    let temp = tempdir().expect("tempdir");
    let artifact =
        rknpu_gen::rewrite(&multi_example_input(), temp.path()).expect("rewrite should succeed");
    let rewritten = fs::read_to_string(
        artifact
            .rewritten_path
            .as_ref()
            .expect("rewritten path should exist"),
    )
    .expect("read rewritten C");
    let support_dir = repo_root().join("c_support");
    let support_c = support_dir.join("rknpu_support.c");

    assert!(rewritten.contains("int first_matmul_npu_0_run"));
    assert!(rewritten.contains("int second_matmul_npu_1_run"));
    assert!(rewritten.contains("(void)first_matmul_npu_0_run(A, B, C);"));
    assert!(rewritten.contains("(void)second_matmul_npu_1_run(A, B, C);"));
    assert!(!rewritten.contains("#pragma npu matmul"));

    let output = Command::new("clang")
        .arg("-I")
        .arg(&support_dir)
        .arg("-fsyntax-only")
        .arg(
            artifact
                .rewritten_path
                .as_ref()
                .expect("rewritten path should exist"),
        )
        .arg(&artifact.c_path)
        .arg(&support_c)
        .output()
        .expect("run clang");

    if !output.status.success() {
        panic!(
            "clang rewrite compile-only check failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn rewrite_cli_generates_sidecar_artifacts() {
    let temp = tempdir().expect("tempdir");
    let status = Command::new(env!("CARGO_BIN_EXE_rknpu_gen"))
        .arg("rewrite")
        .arg(multi_example_input())
        .arg("--out-dir")
        .arg(temp.path())
        .status()
        .expect("run CLI");
    assert!(status.success());

    let (ir_path, c_path) = generated_paths(temp.path(), "matmul_fp16_multi");
    let rewritten = rewritten_path(temp.path(), "matmul_fp16_multi");
    assert!(ir_path.is_file(), "missing {}", ir_path.display());
    assert!(c_path.is_file(), "missing {}", c_path.display());
    assert!(rewritten.is_file(), "missing {}", rewritten.display());
}
