use std::path::PathBuf;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PragmaSpec {
    pub operator: String,
    pub m: u16,
    pub n: u16,
    pub k: u16,
    pub line: usize,
    pub column: usize,
    pub begin_offset: usize,
    pub end_offset: usize,
    pub statement_line: usize,
    pub statement_col: usize,
    pub statement_offset: usize,
    pub raw: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AnnotatedRegion {
    pub pragma: PragmaSpec,
    pub file: String,
    pub function_name: String,
    pub begin_line: usize,
    pub begin_col: usize,
    pub begin_offset: usize,
    pub end_line: usize,
    pub end_col: usize,
    pub end_offset: usize,
    pub pragma_begin_offset: usize,
    pub pragma_end_offset: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MatmulOp {
    pub source: AnnotatedRegion,
    pub m: u16,
    pub n: u16,
    pub k: u16,
    pub a_symbol: String,
    pub b_symbol: String,
    pub c_symbol: String,
    pub a_element_type: String,
    pub b_element_type: String,
    pub c_element_type: String,
    pub accumulator_symbol: String,
    pub loop_variables: [String; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BufferSpec {
    pub name: String,
    pub role: String,
    pub element_type: String,
    pub logical_elements: usize,
    pub packed_elements: usize,
    pub bytes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PackPlan {
    pub input_formula: String,
    pub weight_formula: String,
    pub input_packed_elements: usize,
    pub weight_packed_elements: usize,
    pub input_vector_width: usize,
    pub weight_kernel_group: usize,
    pub weight_channel_group: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct UnpackPlan {
    pub output_formula: String,
    pub output_packed_elements: usize,
    pub output_vector_width: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TaskDesc {
    pub flags: u32,
    pub op_idx: u32,
    pub enable_mask: u32,
    pub int_mask: u32,
    pub int_clear: u32,
    pub int_status: u32,
    pub regcfg_amount: u32,
    pub regcfg_offset: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SubcoreTaskDesc {
    pub task_start: u32,
    pub task_number: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SubmitDesc {
    pub flags: u32,
    pub timeout: u32,
    pub task_start: u32,
    pub task_number: u32,
    pub task_counter: u32,
    pub priority: i32,
    pub task_obj_addr: u64,
    pub regcfg_obj_addr: u64,
    pub task_base_addr: u64,
    pub user_data: u64,
    pub core_mask: u32,
    pub fence_fd: i32,
    pub subcore_task: Vec<SubcoreTaskDesc>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RuntimePatch {
    pub patch_kind: String,
    pub target: String,
    pub source_buffer: String,
    pub regcmd_index: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TaskIr {
    pub buffers: Vec<BufferSpec>,
    pub pack_plan: PackPlan,
    pub regcmd_words: Vec<u64>,
    pub task_desc: TaskDesc,
    pub submit_desc: SubmitDesc,
    pub unpack_plan: UnpackPlan,
    pub runtime_patches: Vec<RuntimePatch>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RegionDocument {
    pub pragma_spec: PragmaSpec,
    pub annotated_region: AnnotatedRegion,
    pub matmul_op: MatmulOp,
    pub task_ir: TaskIr,
    pub generated_entry: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct IrDocument {
    pub input_file: String,
    pub regions: Vec<RegionDocument>,
}

#[derive(Debug, Clone)]
pub struct GeneratedArtifact {
    pub ir_path: PathBuf,
    pub c_path: PathBuf,
    pub rewritten_path: Option<PathBuf>,
    pub document: IrDocument,
    pub generated_c: String,
    pub rewritten_c: Option<String>,
    pub generated_entries: Vec<String>,
}
