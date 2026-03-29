use std::fmt::Write;

use anyhow::Result;

use crate::types::{BufferSpec, RegionDocument, TaskIr};

pub fn generate_c(regions: &[RegionDocument]) -> Result<String> {
    let mut out = String::new();
    emit_prelude(&mut out);
    for region in regions {
        emit_region(&mut out, region);
    }
    Ok(out)
}

fn emit_prelude(out: &mut String) {
    writeln!(out, "#include <stdint.h>").unwrap();
    writeln!(out, "#include <stddef.h>").unwrap();
    writeln!(out, "#include <string.h>").unwrap();
    writeln!(out, "#include \"rknpu_support.h\"").unwrap();
    writeln!(out).unwrap();
    writeln!(
        out,
        "static uint64_t generated_patch_dma_word(uint64_t word, uint64_t dma_addr) {{"
    )
    .unwrap();
    writeln!(
        out,
        "  return (word & ~(((uint64_t)0xffffffffu) << 16)) | (((uint64_t)((uint32_t)dma_addr)) << 16);"
    )
    .unwrap();
    writeln!(out, "}}").unwrap();
    writeln!(out).unwrap();
    writeln!(
        out,
        "static size_t generated_feature_data_index(size_t C, size_t H, size_t W, size_t C2, size_t c, size_t h, size_t w) {{"
    )
    .unwrap();
    writeln!(out, "  size_t plane = (c - 1u) / C2;").unwrap();
    writeln!(out, "  size_t src = plane * H * W * C2;").unwrap();
    writeln!(out, "  size_t offset = (c - 1u) % C2;").unwrap();
    writeln!(
        out,
        "  return src + C2 * ((h - 1u) * W + (w - 1u)) + offset;"
    )
    .unwrap();
    writeln!(out, "}}").unwrap();
    writeln!(out).unwrap();
    writeln!(
        out,
        "static size_t generated_weight_fp16_index(size_t C, size_t kernel, size_t channel) {{"
    )
    .unwrap();
    writeln!(out, "  size_t kpg = (kernel - 1u) / 16u;").unwrap();
    writeln!(out, "  size_t cpg = (channel - 1u) / 32u;").unwrap();
    writeln!(
        out,
        "  size_t base = ((cpg * 32u) * 16u) + (kpg * 16u * C);"
    )
    .unwrap();
    writeln!(
        out,
        "  return base + ((channel - 1u) % 32u) + (((kernel - 1u) % 16u) * 32u);"
    )
    .unwrap();
    writeln!(out, "}}").unwrap();
    writeln!(out).unwrap();
}

fn emit_region(out: &mut String, region: &RegionDocument) {
    let matmul = &region.matmul_op;
    let task_ir = &region.task_ir;
    let entry = &region.generated_entry;
    let input = buffer(task_ir, "input_packed_fp16");
    let weights = buffer(task_ir, "weight_packed_fp16");
    let output = buffer(task_ir, "output_packed_fp32");
    let regcmd = buffer(task_ir, "regcmd_buffer");
    let task = buffer(task_ir, "task_buffer");

    writeln!(
        out,
        "static const uint64_t {entry}_regcmd_words[{}] = {{",
        task_ir.regcmd_words.len()
    )
    .unwrap();
    for chunk in task_ir.regcmd_words.chunks(4) {
        write!(out, "  ").unwrap();
        for (index, word) in chunk.iter().enumerate() {
            if index > 0 {
                write!(out, " ").unwrap();
            }
            write!(out, "0x{word:016x}ULL,").unwrap();
        }
        writeln!(out).unwrap();
    }
    writeln!(out, "}};").unwrap();
    writeln!(out).unwrap();

    writeln!(
        out,
        "int {entry}(const _Float16 *A, const _Float16 *B, float *C) {{"
    )
    .unwrap();
    writeln!(out, "  const size_t generated_m = {}u;", matmul.m).unwrap();
    writeln!(out, "  const size_t generated_n = {}u;", matmul.n).unwrap();
    writeln!(out, "  const size_t generated_k = {}u;", matmul.k).unwrap();
    writeln!(
        out,
        "  const size_t generated_input_bytes = {}u;",
        input.bytes
    )
    .unwrap();
    writeln!(
        out,
        "  const size_t generated_weight_bytes = {}u;",
        weights.bytes
    )
    .unwrap();
    writeln!(
        out,
        "  const size_t generated_output_bytes = {}u;",
        output.bytes
    )
    .unwrap();
    writeln!(
        out,
        "  const size_t generated_regcmd_bytes = {}u;",
        regcmd.bytes
    )
    .unwrap();
    writeln!(
        out,
        "  const size_t generated_task_bytes = {}u;",
        task.bytes
    )
    .unwrap();
    writeln!(out, "  int fd = -1;").unwrap();
    writeln!(out, "  int rc = -1;").unwrap();
    writeln!(out, "  struct rknpu_support_buffer regcmd_buf = {{0}};").unwrap();
    writeln!(out, "  struct rknpu_support_buffer task_buf = {{0}};").unwrap();
    writeln!(out, "  struct rknpu_support_buffer input_buf = {{0}};").unwrap();
    writeln!(out, "  struct rknpu_support_buffer weight_buf = {{0}};").unwrap();
    writeln!(out, "  struct rknpu_support_buffer output_buf = {{0}};").unwrap();
    writeln!(out, "  uint64_t *regcmd = NULL;").unwrap();
    writeln!(out, "  struct rknpu_task *tasks = NULL;").unwrap();
    writeln!(out, "  _Float16 *packed_input = NULL;").unwrap();
    writeln!(out, "  _Float16 *packed_weight = NULL;").unwrap();
    writeln!(out, "  float *packed_output = NULL;").unwrap();
    writeln!(out, "  struct rknpu_submit submit;").unwrap();
    writeln!(
        out,
        "  memset(C, 0, sizeof(float) * generated_m * generated_n);"
    )
    .unwrap();
    writeln!(out, "  memset(&submit, 0, sizeof(submit));").unwrap();
    writeln!(out).unwrap();
    writeln!(out, "  fd = rknpu_support_open();").unwrap();
    writeln!(out, "  if (fd < 0) {{").unwrap();
    writeln!(out, "    return fd;").unwrap();
    writeln!(out, "  }}").unwrap();
    writeln!(
        out,
        "  rc = rknpu_support_buffer_alloc(fd, generated_regcmd_bytes, 0, &regcmd_buf);"
    )
    .unwrap();
    writeln!(out, "  if (rc < 0) goto cleanup;").unwrap();
    writeln!(
        out,
        "  rc = rknpu_support_buffer_alloc(fd, generated_task_bytes, RKNPU_MEM_KERNEL_MAPPING, &task_buf);"
    )
    .unwrap();
    writeln!(out, "  if (rc < 0) goto cleanup;").unwrap();
    writeln!(
        out,
        "  rc = rknpu_support_buffer_alloc(fd, generated_input_bytes, 0, &input_buf);"
    )
    .unwrap();
    writeln!(out, "  if (rc < 0) goto cleanup;").unwrap();
    writeln!(
        out,
        "  rc = rknpu_support_buffer_alloc(fd, generated_weight_bytes, 0, &weight_buf);"
    )
    .unwrap();
    writeln!(out, "  if (rc < 0) goto cleanup;").unwrap();
    writeln!(
        out,
        "  rc = rknpu_support_buffer_alloc(fd, generated_output_bytes, 0, &output_buf);"
    )
    .unwrap();
    writeln!(out, "  if (rc < 0) goto cleanup;").unwrap();
    writeln!(out, "  rc = rknpu_support_reset(fd);").unwrap();
    writeln!(out, "  if (rc < 0) goto cleanup;").unwrap();
    writeln!(out).unwrap();
    writeln!(out, "  regcmd = (uint64_t *)regcmd_buf.map;").unwrap();
    writeln!(out, "  tasks = (struct rknpu_task *)task_buf.map;").unwrap();
    writeln!(out, "  packed_input = (_Float16 *)input_buf.map;").unwrap();
    writeln!(out, "  packed_weight = (_Float16 *)weight_buf.map;").unwrap();
    writeln!(out, "  packed_output = (float *)output_buf.map;").unwrap();
    writeln!(
        out,
        "  memcpy(regcmd, {entry}_regcmd_words, sizeof({entry}_regcmd_words));"
    )
    .unwrap();
    writeln!(out, "  memset(tasks, 0, sizeof(struct rknpu_task));").unwrap();
    writeln!(out, "  memset(packed_input, 0, generated_input_bytes);").unwrap();
    writeln!(out, "  memset(packed_weight, 0, generated_weight_bytes);").unwrap();
    writeln!(out, "  memset(packed_output, 0, generated_output_bytes);").unwrap();
    writeln!(out).unwrap();
    for patch in &task_ir.runtime_patches {
        if patch.patch_kind == "regcmd_word_dma_addr" {
            let dma_expr = match patch.source_buffer.as_str() {
                "input_packed_fp16" => "input_buf.dma_addr",
                "weight_packed_fp16" => "weight_buf.dma_addr",
                "output_packed_fp32" => "output_buf.dma_addr",
                _ => continue,
            };
            let index = patch.regcmd_index.expect("regcmd index for DMA patch");
            writeln!(
                out,
                "  regcmd[{index}] = generated_patch_dma_word(regcmd[{index}], {dma_expr});"
            )
            .unwrap();
        }
    }
    writeln!(out).unwrap();
    writeln!(out, "  for (size_t row = 1; row <= generated_m; ++row) {{").unwrap();
    writeln!(
        out,
        "    for (size_t channel = 1; channel <= generated_k; ++channel) {{"
    )
    .unwrap();
    writeln!(
        out,
        "      packed_input[generated_feature_data_index(generated_k, generated_m, 1, 8, channel, row, 1)] = A[((row - 1u) * generated_k) + (channel - 1u)];"
    )
    .unwrap();
    writeln!(out, "    }}").unwrap();
    writeln!(out, "  }}").unwrap();
    writeln!(
        out,
        "  for (size_t kernel = 1; kernel <= generated_n; ++kernel) {{"
    )
    .unwrap();
    writeln!(
        out,
        "    for (size_t channel = 1; channel <= generated_k; ++channel) {{"
    )
    .unwrap();
    writeln!(
        out,
        "      packed_weight[generated_weight_fp16_index(generated_k, kernel, channel)] = B[((channel - 1u) * generated_n) + (kernel - 1u)];"
    )
    .unwrap();
    writeln!(out, "    }}").unwrap();
    writeln!(out, "  }}").unwrap();
    writeln!(out).unwrap();
    writeln!(out, "  tasks[0].flags = {}u;", task_ir.task_desc.flags).unwrap();
    writeln!(out, "  tasks[0].op_idx = {}u;", task_ir.task_desc.op_idx).unwrap();
    writeln!(
        out,
        "  tasks[0].enable_mask = 0x{:x}u;",
        task_ir.task_desc.enable_mask
    )
    .unwrap();
    writeln!(
        out,
        "  tasks[0].int_mask = 0x{:x}u;",
        task_ir.task_desc.int_mask
    )
    .unwrap();
    writeln!(
        out,
        "  tasks[0].int_clear = 0x{:x}u;",
        task_ir.task_desc.int_clear
    )
    .unwrap();
    writeln!(
        out,
        "  tasks[0].int_status = {}u;",
        task_ir.task_desc.int_status
    )
    .unwrap();
    writeln!(
        out,
        "  tasks[0].regcfg_amount = {}u;",
        task_ir.task_desc.regcfg_amount
    )
    .unwrap();
    writeln!(
        out,
        "  tasks[0].regcfg_offset = {}u;",
        task_ir.task_desc.regcfg_offset
    )
    .unwrap();
    writeln!(out, "  tasks[0].regcmd_addr = regcmd_buf.dma_addr;").unwrap();
    writeln!(out).unwrap();
    writeln!(out, "  submit.flags = 0x{:x}u;", task_ir.submit_desc.flags).unwrap();
    writeln!(out, "  submit.timeout = {}u;", task_ir.submit_desc.timeout).unwrap();
    writeln!(
        out,
        "  submit.task_start = {}u;",
        task_ir.submit_desc.task_start
    )
    .unwrap();
    writeln!(
        out,
        "  submit.task_number = {}u;",
        task_ir.submit_desc.task_number
    )
    .unwrap();
    writeln!(
        out,
        "  submit.task_counter = {}u;",
        task_ir.submit_desc.task_counter
    )
    .unwrap();
    writeln!(out, "  submit.priority = {};", task_ir.submit_desc.priority).unwrap();
    writeln!(out, "  submit.task_obj_addr = task_buf.obj_addr;").unwrap();
    writeln!(
        out,
        "  submit.regcfg_obj_addr = {}ULL;",
        task_ir.submit_desc.regcfg_obj_addr
    )
    .unwrap();
    writeln!(
        out,
        "  submit.task_base_addr = {}ULL;",
        task_ir.submit_desc.task_base_addr
    )
    .unwrap();
    writeln!(
        out,
        "  submit.user_data = {}ULL;",
        task_ir.submit_desc.user_data
    )
    .unwrap();
    writeln!(
        out,
        "  submit.core_mask = {}u;",
        task_ir.submit_desc.core_mask
    )
    .unwrap();
    writeln!(out, "  submit.fence_fd = {};", task_ir.submit_desc.fence_fd).unwrap();
    for (index, subcore) in task_ir.submit_desc.subcore_task.iter().enumerate() {
        writeln!(
            out,
            "  submit.subcore_task[{index}].task_start = {}u;",
            subcore.task_start
        )
        .unwrap();
        writeln!(
            out,
            "  submit.subcore_task[{index}].task_number = {}u;",
            subcore.task_number
        )
        .unwrap();
    }
    writeln!(out).unwrap();
    writeln!(out, "  rc = rknpu_support_submit(fd, &submit);").unwrap();
    writeln!(out, "  if (rc < 0) goto cleanup;").unwrap();
    writeln!(out, "  for (size_t row = 1; row <= generated_m; ++row) {{").unwrap();
    writeln!(
        out,
        "    for (size_t kernel = 1; kernel <= generated_n; ++kernel) {{"
    )
    .unwrap();
    writeln!(
        out,
        "      C[((row - 1u) * generated_n) + (kernel - 1u)] = packed_output[generated_feature_data_index(generated_n, generated_m, 1, 4, kernel, row, 1)];"
    )
    .unwrap();
    writeln!(out, "    }}").unwrap();
    writeln!(out, "  }}").unwrap();
    writeln!(out).unwrap();
    writeln!(out, "cleanup:").unwrap();
    writeln!(out, "  rknpu_support_buffer_free(fd, &output_buf);").unwrap();
    writeln!(out, "  rknpu_support_buffer_free(fd, &weight_buf);").unwrap();
    writeln!(out, "  rknpu_support_buffer_free(fd, &input_buf);").unwrap();
    writeln!(out, "  rknpu_support_buffer_free(fd, &task_buf);").unwrap();
    writeln!(out, "  rknpu_support_buffer_free(fd, &regcmd_buf);").unwrap();
    writeln!(out, "  if (fd >= 0) {{").unwrap();
    writeln!(out, "    rknpu_support_close(fd);").unwrap();
    writeln!(out, "  }}").unwrap();
    writeln!(out, "  return rc;").unwrap();
    writeln!(out, "}}").unwrap();
    writeln!(out).unwrap();
}

fn buffer<'a>(task_ir: &'a TaskIr, name: &str) -> &'a BufferSpec {
    task_ir
        .buffers
        .iter()
        .find(|buffer| buffer.name == name)
        .unwrap_or_else(|| panic!("missing buffer '{name}'"))
}
