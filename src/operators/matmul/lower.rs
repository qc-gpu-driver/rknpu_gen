use anyhow::{Result, bail};

use crate::types::{
    BufferSpec, MatmulOp, PackPlan, RuntimePatch, SubcoreTaskDesc, SubmitDesc, TaskDesc, TaskIr,
    UnpackPlan,
};

const REGCMD_BUFFER_BYTES: usize = 1024;
const TASK_BUFFER_BYTES: usize = 1024;
const RKNPU_PC_DATA_EXTRA_AMOUNT: usize = 4;

const NPU_CBUF_BANK_SIZE: u32 = 32_768;
const NPU_CBUF_BANKS: u32 = 12;

const RKNPU_JOB_PC: u32 = 1 << 0;
const RKNPU_JOB_BLOCK: u32 = 0 << 1;
const RKNPU_JOB_PINGPONG: u32 = 1 << 2;

const BLOCK_PC: u16 = 0x0100;
const BLOCK_CNA: u16 = 0x0200;
const BLOCK_CORE: u16 = 0x0800;
const BLOCK_DPU: u16 = 0x1000;

const PC_OP_01: u16 = 0x01;
const PC_OP_40: u16 = 0x40;
const PC_OP_ENABLE: u16 = 0x80;

const OP_REG_PC: u16 = BLOCK_PC | PC_OP_01;
const OP_REG_CNA: u16 = BLOCK_CNA | PC_OP_01;
const OP_REG_CORE: u16 = BLOCK_CORE | PC_OP_01;
const OP_REG_DPU: u16 = BLOCK_DPU | PC_OP_01;
const OP_40: u16 = PC_OP_40 | PC_OP_01;
const OP_ENABLE: u16 = PC_OP_ENABLE | PC_OP_01;
const OP_NONE: u16 = 0x0;

const PC_OPERATION_ENABLE: u16 = 0x0008;
const PC_REGISTER_AMOUNTS: u16 = 0x0014;
const CNA_CONV_CON1: u16 = 0x100C;
const CNA_CONV_CON2: u16 = 0x1010;
const CNA_CONV_CON3: u16 = 0x1014;
const CNA_DATA_SIZE0: u16 = 0x1020;
const CNA_DATA_SIZE1: u16 = 0x1024;
const CNA_DATA_SIZE2: u16 = 0x1028;
const CNA_DATA_SIZE3: u16 = 0x102C;
const CNA_WEIGHT_SIZE0: u16 = 0x1030;
const CNA_WEIGHT_SIZE1: u16 = 0x1034;
const CNA_WEIGHT_SIZE2: u16 = 0x1038;
const CNA_CBUF_CON0: u16 = 0x1040;
const CNA_CBUF_CON1: u16 = 0x1044;
const CNA_CVT_CON0: u16 = 0x104C;
const CNA_CVT_CON1: u16 = 0x1050;
const CNA_CVT_CON2: u16 = 0x1054;
const CNA_CVT_CON3: u16 = 0x1058;
const CNA_CVT_CON4: u16 = 0x105C;
const CNA_FC_CON0: u16 = 0x1060;
const CNA_FC_CON1: u16 = 0x1064;
const CNA_PAD_CON0: u16 = 0x1068;
const CNA_FEATURE_DATA_ADDR: u16 = 0x1070;
const CNA_FC_CON2: u16 = 0x1074;
const CNA_DMA_CON0: u16 = 0x1078;
const CNA_DMA_CON1: u16 = 0x107C;
const CNA_DMA_CON2: u16 = 0x1080;
const CNA_FC_DATA_SIZE0: u16 = 0x1084;
const CNA_FC_DATA_SIZE1: u16 = 0x1088;
const CNA_DCOMP_CTRL: u16 = 0x1100;
const CNA_DCOMP_REGNUM: u16 = 0x1104;
const CNA_DCOMP_ADDR0: u16 = 0x1110;
const CNA_DCOMP_AMOUNT: u16 = 0x1140;
const CNA_DCOMP_AMOUNT1: u16 = 0x1144;
const CNA_DCOMP_AMOUNT2: u16 = 0x1148;
const CNA_DCOMP_AMOUNT3: u16 = 0x114C;
const CNA_DCOMP_AMOUNT4: u16 = 0x1150;
const CNA_DCOMP_AMOUNT5: u16 = 0x1154;
const CNA_DCOMP_AMOUNT6: u16 = 0x1158;
const CNA_DCOMP_AMOUNT7: u16 = 0x115C;
const CNA_DCOMP_AMOUNT8: u16 = 0x1160;
const CNA_DCOMP_AMOUNT9: u16 = 0x1164;
const CNA_DCOMP_AMOUNT10: u16 = 0x1168;
const CNA_DCOMP_AMOUNT11: u16 = 0x116C;
const CNA_DCOMP_AMOUNT12: u16 = 0x1170;
const CNA_DCOMP_AMOUNT13: u16 = 0x1174;
const CNA_DCOMP_AMOUNT14: u16 = 0x1178;
const CNA_DCOMP_AMOUNT15: u16 = 0x117C;
const CNA_CVT_CON5: u16 = 0x1180;
const CNA_PAD_CON1: u16 = 0x1184;
const CORE_MISC_CFG: u16 = 0x3010;
const CORE_DATAOUT_SIZE_0: u16 = 0x3014;
const CORE_DATAOUT_SIZE_1: u16 = 0x3018;
const CORE_CLIP_TRUNCATE: u16 = 0x301C;
const CORE_3030: u16 = 0x3030;
const DPU_S_POINTER: u16 = 0x4004;
const DPU_FEATURE_MODE_CFG: u16 = 0x400C;
const DPU_DATA_FORMAT: u16 = 0x4010;
const DPU_OFFSET_PEND: u16 = 0x4014;
const DPU_DST_BASE_ADD: u16 = 0x4020;
const DPU_DST_SURF_STRIDE: u16 = 0x4024;
const DPU_DATA_CUBE_WIDTH: u16 = 0x4030;
const DPU_DATA_CUBE_HEIGHT: u16 = 0x4034;
const DPU_DATA_CUBE_NOTCH_ADDR: u16 = 0x4038;
const DPU_DATA_CUBE_CHANNEL: u16 = 0x403C;
const DPU_BS_CFG: u16 = 0x4040;
const DPU_BS_ALU_CFG: u16 = 0x4044;
const DPU_BS_MUL_CFG: u16 = 0x4048;
const DPU_BS_RELUX_CMP_VALUE: u16 = 0x404C;
const DPU_BS_OW_CFG: u16 = 0x4050;
const DPU_BS_OW_OP: u16 = 0x4054;
const DPU_WDMA_SIZE_0: u16 = 0x4058;
const DPU_WDMA_SIZE_1: u16 = 0x405C;
const DPU_BN_CFG: u16 = 0x4060;
const DPU_BN_ALU_CFG: u16 = 0x4064;
const DPU_BN_MUL_CFG: u16 = 0x4068;
const DPU_BN_RELUX_CMP_VALUE: u16 = 0x406C;
const DPU_EW_CFG: u16 = 0x4070;
const DPU_EW_CVT_OFFSET_VALUE: u16 = 0x4074;
const DPU_EW_CVT_SCALE_VALUE: u16 = 0x4078;
const DPU_EW_RELUX_CMP_VALUE: u16 = 0x407C;
const DPU_OUT_CVT_OFFSET: u16 = 0x4080;
const DPU_OUT_CVT_SCALE: u16 = 0x4084;
const DPU_OUT_CVT_SHIFT: u16 = 0x4088;
const DPU_EW_OP_VALUE_0: u16 = 0x4090;
const DPU_EW_OP_VALUE_1: u16 = 0x4094;
const DPU_EW_OP_VALUE_2: u16 = 0x4098;
const DPU_EW_OP_VALUE_3: u16 = 0x409C;
const DPU_EW_OP_VALUE_4: u16 = 0x40A0;
const DPU_EW_OP_VALUE_5: u16 = 0x40A4;
const DPU_EW_OP_VALUE_6: u16 = 0x40A8;
const DPU_EW_OP_VALUE_7: u16 = 0x40AC;
const DPU_SURFACE_ADD: u16 = 0x40C0;
const DPU_40C4: u16 = 0x40C4;
const DPU_LUT_ACCESS_CFG: u16 = 0x4100;
const DPU_LUT_ACCESS_DATA: u16 = 0x4104;
const DPU_LUT_CFG: u16 = 0x4108;
const DPU_LUT_INFO: u16 = 0x410C;
const DPU_LUT_LE_START: u16 = 0x4110;
const DPU_LUT_LE_END: u16 = 0x4114;
const DPU_LUT_LO_START: u16 = 0x4118;
const DPU_LUT_LO_END: u16 = 0x411C;
const DPU_LUT_LE_SLOPE_SCALE: u16 = 0x4120;
const DPU_LUT_LE_SLOPE_SHIFT: u16 = 0x4124;
const DPU_LUT_LO_SLOPE_SCALE: u16 = 0x4128;
const DPU_LUT_LO_SLOPE_SHIFT: u16 = 0x412C;

const DIRECT_CONVOLUTION: u32 = 0;
const PRECISION_FLOAT16: u32 = 2;
const PRECISION_FLOAT32: u32 = 5;

#[derive(Debug, Clone)]
struct CnaDesc {
    conv_mode: u32,
    in_precision: u32,
    proc_precision: u32,
    kernel_groups: u32,
    feature_grains: u32,
    conv_y_stride: u32,
    conv_x_stride: u32,
    datain_width: u32,
    datain_height: u32,
    datain_channel: u32,
    dataout_width: u32,
    dataout_atomics: u32,
    weight_bytes: u32,
    weight_bytes_per_kernel: u32,
    weight_width: u32,
    weight_height: u32,
    weight_kernels: u32,
    weight_bank: u32,
    data_bank: u32,
    data_entries: u32,
    data_sign: u32,
    cvt_type: u32,
    cvt_bypass: u32,
    cvt_scale0: u32,
    cvt_scale1: u32,
    cvt_scale2: u32,
    cvt_scale3: u32,
    fc_skip_en: u32,
    data_offset: u32,
    pad_left: u32,
    pad_top: u32,
    feature_base_addr: u32,
    weight_offset: u32,
    weight_burst_len: u32,
    data_burst_len: u32,
    line_stride: u32,
    surf_stride: i32,
    dma_width: u32,
    dma_height: u32,
    dma_channel: u32,
    decompress_addr0: u32,
}

#[derive(Debug, Clone)]
struct CoreDesc {
    proc_precision: u32,
    qd_en: u32,
    dataout_height: u32,
    dataout_width: u32,
    dataout_channel: u32,
}

#[derive(Debug, Clone)]
struct DpuDesc {
    burst_len: u32,
    conv_mode: u32,
    output_mode: u32,
    flying_mode: u32,
    out_precision: u32,
    in_precision: u32,
    proc_precision: u32,
    dst_base_addr: u32,
    dst_surf_stride: u32,
    width: u32,
    height: u32,
    channel: u32,
    bs_bypass: u32,
    bs_alu_bypass: u32,
    bs_mul_bypass: u32,
    bs_relu_bypass: u32,
    od_bypass: u32,
    size_e_2: u32,
    size_e_1: u32,
    size_e_0: u32,
    channel_wdma: u32,
    height_wdma: u32,
    width_wdma: u32,
    bn_relu_bypass: u32,
    bn_mul_bypass: u32,
    bn_alu_bypass: u32,
    bn_bypass: u32,
    ew_bypass: u32,
    ew_op_bypass: u32,
    ew_lut_bypass: u32,
    ew_op_cvt_bypass: u32,
    ew_relu_bypass: u32,
    fp32tofp16_en: u32,
    out_cvt_scale: u32,
    surf_add: u32,
}

pub fn lower_matmul(matmul: &MatmulOp) -> Result<TaskIr> {
    let m = matmul.m as u32;
    let n = matmul.n as u32;
    let k = matmul.k as u32;

    if m == 0 || n == 0 || k == 0 {
        bail!("M, N and K must all be non-zero");
    }
    if m != 1 && m % 4 != 0 {
        bail!("M={m} is unsupported for the mirrored FP16 path; expected 1 or a multiple of 4");
    }
    if k % 32 != 0 {
        bail!("K={k} is unsupported for the mirrored FP16 path; expected a multiple of 32");
    }
    if n % 16 != 0 {
        bail!("N={n} is unsupported for the mirrored FP16 path; expected a multiple of 16");
    }

    let regcmd_words = generate_regcmd_fp16(m, k, n)?;

    let input_packed_elements = packed_elements_feature_data(k as usize, m as usize, 1, 8);
    let weight_packed_elements = packed_elements_weight_fp16(k as usize, n as usize);
    let output_packed_elements = packed_elements_feature_data(n as usize, m as usize, 1, 4);

    let buffers = vec![
        BufferSpec {
            name: "input_packed_fp16".to_string(),
            role: "input".to_string(),
            element_type: "_Float16".to_string(),
            logical_elements: (m * k) as usize,
            packed_elements: input_packed_elements,
            bytes: input_packed_elements * std::mem::size_of::<u16>(),
        },
        BufferSpec {
            name: "weight_packed_fp16".to_string(),
            role: "weights".to_string(),
            element_type: "_Float16".to_string(),
            logical_elements: (k * n) as usize,
            packed_elements: weight_packed_elements,
            bytes: weight_packed_elements * std::mem::size_of::<u16>(),
        },
        BufferSpec {
            name: "output_packed_fp32".to_string(),
            role: "output".to_string(),
            element_type: "float".to_string(),
            logical_elements: (m * n) as usize,
            packed_elements: output_packed_elements,
            bytes: output_packed_elements * std::mem::size_of::<f32>(),
        },
        BufferSpec {
            name: "regcmd_buffer".to_string(),
            role: "regcmd".to_string(),
            element_type: "uint64_t".to_string(),
            logical_elements: regcmd_words.len(),
            packed_elements: regcmd_words.len(),
            bytes: REGCMD_BUFFER_BYTES,
        },
        BufferSpec {
            name: "task_buffer".to_string(),
            role: "task".to_string(),
            element_type: "struct rknpu_task".to_string(),
            logical_elements: 1,
            packed_elements: 1,
            bytes: TASK_BUFFER_BYTES,
        },
    ];

    let pack_plan = PackPlan {
        input_formula: format!("feature_data(C={k}, H={m}, W=1, C2=8, c=k, h=m, w=1)"),
        weight_formula: format!("weight_fp16(C={k}, kernel=n, channel=k)"),
        input_packed_elements,
        weight_packed_elements,
        input_vector_width: 8,
        weight_kernel_group: 16,
        weight_channel_group: 32,
    };

    let unpack_plan = UnpackPlan {
        output_formula: format!("feature_data(C={n}, H={m}, W=1, C2=4, c=n, h=m, w=1)"),
        output_packed_elements,
        output_vector_width: 4,
    };

    let task_desc = TaskDesc {
        flags: 0,
        op_idx: 0,
        enable_mask: 0x0d,
        int_mask: 0x300,
        int_clear: 0x1ffff,
        int_status: 0,
        regcfg_amount: (regcmd_words.len() - (RKNPU_PC_DATA_EXTRA_AMOUNT + 4)) as u32,
        regcfg_offset: 0,
    };

    let submit_desc = SubmitDesc {
        flags: RKNPU_JOB_PC | RKNPU_JOB_BLOCK | RKNPU_JOB_PINGPONG,
        timeout: 6000,
        task_start: 0,
        task_number: 1,
        task_counter: 0,
        priority: 0,
        task_obj_addr: 0,
        regcfg_obj_addr: 0,
        task_base_addr: 0,
        user_data: 0,
        core_mask: 1,
        fence_fd: -1,
        subcore_task: vec![
            SubcoreTaskDesc {
                task_start: 0,
                task_number: 1,
            },
            SubcoreTaskDesc {
                task_start: 1,
                task_number: 0,
            },
            SubcoreTaskDesc {
                task_start: 2,
                task_number: 0,
            },
            SubcoreTaskDesc {
                task_start: 0,
                task_number: 0,
            },
            SubcoreTaskDesc {
                task_start: 0,
                task_number: 0,
            },
        ],
    };

    let runtime_patches = vec![
        RuntimePatch {
            patch_kind: "regcmd_word_dma_addr".to_string(),
            target: "feature_base_addr".to_string(),
            source_buffer: "input_packed_fp16".to_string(),
            regcmd_index: Some(21),
        },
        RuntimePatch {
            patch_kind: "regcmd_word_dma_addr".to_string(),
            target: "decompress_addr0".to_string(),
            source_buffer: "weight_packed_fp16".to_string(),
            regcmd_index: Some(30),
        },
        RuntimePatch {
            patch_kind: "regcmd_word_dma_addr".to_string(),
            target: "dst_base_addr".to_string(),
            source_buffer: "output_packed_fp32".to_string(),
            regcmd_index: Some(57),
        },
        RuntimePatch {
            patch_kind: "task_regcmd_addr".to_string(),
            target: "task_desc.regcmd_addr".to_string(),
            source_buffer: "regcmd_buffer".to_string(),
            regcmd_index: None,
        },
        RuntimePatch {
            patch_kind: "submit_task_obj_addr".to_string(),
            target: "submit_desc.task_obj_addr".to_string(),
            source_buffer: "task_buffer".to_string(),
            regcmd_index: None,
        },
    ];

    Ok(TaskIr {
        buffers,
        pack_plan,
        regcmd_words,
        task_desc,
        submit_desc,
        unpack_plan,
        runtime_patches,
    })
}

fn generate_regcmd_fp16(m: u32, k: u32, n: u32) -> Result<Vec<u64>> {
    let conv_mode = DIRECT_CONVOLUTION;
    let in_precision = PRECISION_FLOAT16;
    let proc_precision = PRECISION_FLOAT16;

    let datain_width = 1;
    let datain_height = m;
    let datain_channel = k;
    let dataout_width = 1;
    let dataout_height = m;
    let dataout_atomics = dataout_width * dataout_height;

    let weight_width = 1;
    let weight_height = 1;
    let weight_kernels = n;
    let weight_bytes_per_kernel = weight_width * weight_height * datain_channel * 2;
    let weight_bytes = weight_bytes_per_kernel * weight_kernels;

    let fd_bytes = datain_width * datain_height * datain_channel * 2;
    let fd_banks = div_ceil(fd_bytes, NPU_CBUF_BANK_SIZE);
    if fd_banks > NPU_CBUF_BANKS - 1 {
        bail!(
            "input feature data requires {fd_banks} CBUF banks, which exceeds the single-task path"
        );
    }
    if weight_bytes_per_kernel > NPU_CBUF_BANK_SIZE {
        bail!("weight bytes per kernel ({weight_bytes_per_kernel}) exceed one CBUF bank");
    }
    let weight_banks = NPU_CBUF_BANKS - fd_banks;
    let data_entries = div_ceil(datain_width * datain_channel, 32);
    let line_stride = datain_width * 4;
    let mut surf_stride = line_stride as i32 * ((datain_height / 4) as i32 - 1);
    if surf_stride < 0 {
        surf_stride += 1;
    }

    let cna = CnaDesc {
        conv_mode,
        in_precision,
        proc_precision,
        kernel_groups: 0,
        feature_grains: m + 1,
        conv_y_stride: 1,
        conv_x_stride: 1,
        datain_width,
        datain_height,
        datain_channel,
        dataout_width,
        dataout_atomics,
        weight_bytes,
        weight_bytes_per_kernel,
        weight_width,
        weight_height,
        weight_kernels,
        weight_bank: weight_banks,
        data_bank: fd_banks,
        data_entries,
        data_sign: 1,
        cvt_type: 1,
        cvt_bypass: 1,
        cvt_scale0: 1,
        cvt_scale1: 1,
        cvt_scale2: 1,
        cvt_scale3: 1,
        fc_skip_en: 0,
        data_offset: 0,
        pad_left: 0,
        pad_top: 0,
        feature_base_addr: 0,
        weight_offset: 0,
        weight_burst_len: 0x0f,
        data_burst_len: 0x0f,
        line_stride,
        surf_stride,
        dma_width: datain_width,
        dma_height: datain_height,
        dma_channel: datain_channel,
        decompress_addr0: 0,
    };

    let core = CoreDesc {
        proc_precision: PRECISION_FLOAT16,
        qd_en: 1,
        dataout_height: dataout_height - 1,
        dataout_width: dataout_width - 1,
        dataout_channel: weight_kernels - 1,
    };

    let dst_surf_stride = dataout_height * dataout_width;
    let dpu = DpuDesc {
        burst_len: 0x0f,
        conv_mode,
        output_mode: 0x2,
        flying_mode: 0x0,
        out_precision: PRECISION_FLOAT32,
        in_precision: PRECISION_FLOAT16,
        proc_precision: PRECISION_FLOAT16,
        dst_base_addr: 0,
        dst_surf_stride,
        width: core.dataout_width,
        height: core.dataout_height,
        channel: core.dataout_channel,
        bs_bypass: 1,
        bs_alu_bypass: 1,
        bs_mul_bypass: 1,
        bs_relu_bypass: 1,
        od_bypass: 1,
        size_e_2: 3,
        size_e_1: 3,
        size_e_0: 3,
        channel_wdma: core.dataout_channel,
        height_wdma: core.dataout_height,
        width_wdma: core.dataout_width,
        bn_relu_bypass: 1,
        bn_mul_bypass: 1,
        bn_alu_bypass: 1,
        bn_bypass: 1,
        ew_bypass: 1,
        ew_op_bypass: 1,
        ew_lut_bypass: 1,
        ew_op_cvt_bypass: 1,
        ew_relu_bypass: 1,
        fp32tofp16_en: 0,
        out_cvt_scale: 1,
        surf_add: dst_surf_stride * 4,
    };

    Ok(gen_matmul_task(&cna, &core, &dpu))
}

fn gen_matmul_task(cna: &CnaDesc, core: &CoreDesc, dpu: &DpuDesc) -> Vec<u64> {
    // The hardware command stream contains 108 live words, but benchmark and
    // Starry submit paths reserve 112 slots per task. The last 4 words stay
    // zero so `regcfg_amount` can be reported as 112 - (extra 4 + tail 4) = 104,
    // which makes the driver fetch the 108 live words.
    let mut ops = vec![0u64; 112];
    let mut value;

    ops[0] = npuop(OP_REG_DPU, 0xE, DPU_S_POINTER);
    value =
        ((cna.proc_precision & 0x7) << 7) | ((cna.in_precision & 0x7) << 4) | (cna.conv_mode & 0xf);
    ops[1] = npuop(OP_REG_CNA, value, CNA_CONV_CON1);
    value = ((cna.kernel_groups & 0xFF) << 16) | ((cna.feature_grains & 0x3FF) << 4);
    ops[2] = npuop(OP_REG_CNA, value, CNA_CONV_CON2);
    value = ((cna.conv_y_stride & 0x7) << 3) | (cna.conv_x_stride & 0x7);
    ops[3] = npuop(OP_REG_CNA, value, CNA_CONV_CON3);
    value = ((cna.datain_width & 0x7FF) << 16) | (cna.datain_height & 0x7FF);
    ops[4] = npuop(OP_REG_CNA, value, CNA_DATA_SIZE0);
    value = (((cna.datain_channel - 1) & 0xFFFF) << 16) | (cna.datain_channel & 0xFFFF);
    ops[5] = npuop(OP_REG_CNA, value, CNA_DATA_SIZE1);
    value = cna.dataout_width & 0x7FF;
    ops[6] = npuop(OP_REG_CNA, value, CNA_DATA_SIZE2);
    value = cna.dataout_atomics & 0x3FFFF;
    ops[7] = npuop(OP_REG_CNA, value, CNA_DATA_SIZE3);
    value = cna.weight_bytes;
    ops[8] = npuop(OP_REG_CNA, value, CNA_WEIGHT_SIZE0);
    value = cna.weight_bytes_per_kernel & 0x7FFFF;
    ops[9] = npuop(OP_REG_CNA, value, CNA_WEIGHT_SIZE1);
    value = ((cna.weight_width & 0x1F) << 24)
        | ((cna.weight_height & 0x1F) << 16)
        | (cna.weight_kernels & 0x3FFF);
    ops[10] = npuop(OP_REG_CNA, value, CNA_WEIGHT_SIZE2);
    value = ((cna.weight_bank & 0xF) << 4) | (cna.data_bank & 0xF);
    ops[11] = npuop(OP_REG_CNA, value, CNA_CBUF_CON0);
    value = cna.data_entries & 0x1FFF;
    ops[12] = npuop(OP_REG_CNA, value, CNA_CBUF_CON1);
    value = ((cna.data_sign & 0x1) << 3) | ((cna.cvt_type & 0x1) << 1) | (cna.cvt_bypass & 0x1);
    ops[13] = npuop(OP_REG_CNA, value, CNA_CVT_CON0);
    value = (cna.cvt_scale0 & 0xFFFF) << 16;
    ops[14] = npuop(OP_REG_CNA, value, CNA_CVT_CON1);
    value = (cna.cvt_scale1 & 0xFFFF) << 16;
    ops[15] = npuop(OP_REG_CNA, value, CNA_CVT_CON2);
    value = (cna.cvt_scale2 & 0xFFFF) << 16;
    ops[16] = npuop(OP_REG_CNA, value, CNA_CVT_CON3);
    value = (cna.cvt_scale3 & 0xFFFF) << 16;
    ops[17] = npuop(OP_REG_CNA, value, CNA_CVT_CON4);
    value = cna.fc_skip_en & 0x1;
    ops[18] = npuop(OP_REG_CNA, value, CNA_FC_CON0);
    value = cna.data_offset & 0x1FFFF;
    ops[19] = npuop(OP_REG_CNA, value, CNA_FC_CON1);
    value = ((cna.pad_left & 0xF) << 4) | (cna.pad_top & 0xF);
    ops[20] = npuop(OP_REG_CNA, value, CNA_PAD_CON0);
    ops[21] = npuop(OP_REG_CNA, cna.feature_base_addr, CNA_FEATURE_DATA_ADDR);
    value = cna.weight_offset & 0x1FFFF;
    ops[22] = npuop(OP_REG_CNA, value, CNA_FC_CON2);
    value = ((cna.weight_burst_len & 0xF) << 16) | (cna.data_burst_len & 0xF);
    ops[23] = npuop(OP_REG_CNA, value, CNA_DMA_CON0);
    value = cna.line_stride & 0x0FFF_FFFF;
    ops[24] = npuop(OP_REG_CNA, value, CNA_DMA_CON1);
    value = (cna.surf_stride as u32) & 0x0FFF_FFFF;
    ops[25] = npuop(OP_REG_CNA, value, CNA_DMA_CON2);
    value = ((cna.dma_width & 0x7FF) << 16) | (cna.dma_height & 0x7FF);
    ops[26] = npuop(OP_REG_CNA, value, CNA_FC_DATA_SIZE0);
    value = cna.dma_channel & 0xFFFF;
    ops[27] = npuop(OP_REG_CNA, value, CNA_FC_DATA_SIZE1);
    ops[28] = npuop(OP_REG_CNA, 0, CNA_DCOMP_CTRL);
    ops[29] = npuop(OP_REG_CNA, 0, CNA_DCOMP_REGNUM);
    ops[30] = npuop(OP_REG_CNA, cna.decompress_addr0, CNA_DCOMP_ADDR0);
    ops[31] = npuop(OP_REG_CNA, 0, CNA_DCOMP_AMOUNT);
    ops[32] = npuop(OP_REG_CNA, 0, CNA_DCOMP_AMOUNT1);
    ops[33] = npuop(OP_REG_CNA, 0, CNA_DCOMP_AMOUNT2);
    ops[34] = npuop(OP_REG_CNA, 0, CNA_DCOMP_AMOUNT3);
    ops[35] = npuop(OP_REG_CNA, 0, CNA_DCOMP_AMOUNT4);
    ops[36] = npuop(OP_REG_CNA, 0, CNA_DCOMP_AMOUNT5);
    ops[37] = npuop(OP_REG_CNA, 0, CNA_DCOMP_AMOUNT6);
    ops[38] = npuop(OP_REG_CNA, 0, CNA_DCOMP_AMOUNT7);
    ops[39] = npuop(OP_REG_CNA, 0, CNA_DCOMP_AMOUNT8);
    ops[40] = npuop(OP_REG_CNA, 0, CNA_DCOMP_AMOUNT9);
    ops[41] = npuop(OP_REG_CNA, 0, CNA_DCOMP_AMOUNT10);
    ops[42] = npuop(OP_REG_CNA, 0, CNA_DCOMP_AMOUNT11);
    ops[43] = npuop(OP_REG_CNA, 0, CNA_DCOMP_AMOUNT12);
    ops[44] = npuop(OP_REG_CNA, 0, CNA_DCOMP_AMOUNT13);
    ops[45] = npuop(OP_REG_CNA, 0, CNA_DCOMP_AMOUNT14);
    ops[46] = npuop(OP_REG_CNA, 0, CNA_DCOMP_AMOUNT15);
    ops[47] = npuop(OP_REG_CNA, 0, CNA_CVT_CON5);
    ops[48] = npuop(OP_REG_CNA, 0, CNA_PAD_CON1);
    value = ((core.proc_precision & 0x7) << 8) | (core.qd_en & 0x1);
    ops[49] = npuop(OP_REG_CORE, value, CORE_MISC_CFG);
    value = ((core.dataout_height & 0xFFFF) << 16) | (core.dataout_width & 0xFFFF);
    ops[50] = npuop(OP_REG_CORE, value, CORE_DATAOUT_SIZE_0);
    value = core.dataout_channel & 0xFFFF;
    ops[51] = npuop(OP_REG_CORE, value, CORE_DATAOUT_SIZE_1);
    ops[52] = npuop(OP_REG_CORE, 0, CORE_CLIP_TRUNCATE);
    ops[53] = npuop(OP_REG_CORE, 0, CORE_3030);
    value = ((dpu.burst_len & 0xF) << 5)
        | ((dpu.conv_mode & 0x3) << 3)
        | ((dpu.output_mode & 0x3) << 1)
        | (dpu.flying_mode & 0x1);
    ops[54] = npuop(OP_REG_DPU, value, DPU_FEATURE_MODE_CFG);
    value = ((dpu.out_precision & 0x7) << 29)
        | ((dpu.in_precision & 0x7) << 26)
        | (dpu.proc_precision & 0x7);
    ops[55] = npuop(OP_REG_DPU, value, DPU_DATA_FORMAT);
    ops[56] = npuop(OP_REG_DPU, 0, DPU_OFFSET_PEND);
    ops[57] = npuop(OP_REG_DPU, dpu.dst_base_addr, DPU_DST_BASE_ADD);
    value = (dpu.dst_surf_stride & 0x0FFF_FFFF) << 4;
    ops[58] = npuop(OP_REG_DPU, value, DPU_DST_SURF_STRIDE);
    value = dpu.width & 0x1FFF;
    ops[59] = npuop(OP_REG_DPU, value, DPU_DATA_CUBE_WIDTH);
    value = dpu.height & 0x1FFF;
    ops[60] = npuop(OP_REG_DPU, value, DPU_DATA_CUBE_HEIGHT);
    ops[61] = npuop(OP_REG_DPU, 0, DPU_DATA_CUBE_NOTCH_ADDR);
    value = ((dpu.channel & 0x1FFF) << 16) | (dpu.channel & 0x1FFF);
    ops[62] = npuop(OP_REG_DPU, value, DPU_DATA_CUBE_CHANNEL);
    value = ((dpu.bs_relu_bypass & 0x1) << 6)
        | ((dpu.bs_mul_bypass & 0x1) << 4)
        | ((dpu.bs_alu_bypass & 0x1) << 1)
        | (dpu.bs_bypass & 0x1);
    ops[63] = npuop(OP_REG_DPU, value, DPU_BS_CFG);
    ops[64] = npuop(OP_REG_DPU, 0, DPU_BS_ALU_CFG);
    ops[65] = npuop(OP_REG_DPU, 0, DPU_BS_MUL_CFG);
    ops[66] = npuop(OP_REG_DPU, 0, DPU_BS_RELUX_CMP_VALUE);
    value = ((dpu.size_e_2 & 0x7) << 8)
        | ((dpu.size_e_1 & 0x7) << 5)
        | ((dpu.size_e_0 & 0x7) << 2)
        | ((dpu.od_bypass & 0x1) << 1);
    ops[67] = npuop(OP_REG_DPU, value, DPU_BS_OW_CFG);
    ops[68] = npuop(OP_REG_DPU, 0, DPU_BS_OW_OP);
    value = dpu.channel_wdma & 0x1FFF;
    ops[69] = npuop(OP_REG_DPU, value, DPU_WDMA_SIZE_0);
    value = ((dpu.height_wdma & 0x1FFF) << 16) | (dpu.width_wdma & 0x1FFF);
    ops[70] = npuop(OP_REG_DPU, value, DPU_WDMA_SIZE_1);
    value = ((dpu.bn_relu_bypass & 0x1) << 6)
        | ((dpu.bn_mul_bypass & 0x1) << 4)
        | ((dpu.bn_alu_bypass & 0x1) << 1)
        | (dpu.bn_bypass & 0x1);
    ops[71] = npuop(OP_REG_DPU, value, DPU_BN_CFG);
    ops[72] = npuop(OP_REG_DPU, 0, DPU_BN_ALU_CFG);
    ops[73] = npuop(OP_REG_DPU, 0, DPU_BN_MUL_CFG);
    ops[74] = npuop(OP_REG_DPU, 0, DPU_BN_RELUX_CMP_VALUE);
    value = ((dpu.ew_relu_bypass & 0x1) << 9)
        | ((dpu.ew_op_cvt_bypass & 0x1) << 8)
        | ((dpu.ew_lut_bypass & 0x1) << 7)
        | ((dpu.ew_op_bypass & 0x1) << 1)
        | (dpu.ew_bypass & 0x1);
    ops[75] = npuop(OP_REG_DPU, value, DPU_EW_CFG);
    ops[76] = npuop(OP_REG_DPU, 0, DPU_EW_CVT_OFFSET_VALUE);
    ops[77] = npuop(OP_REG_DPU, 1, DPU_EW_CVT_SCALE_VALUE);
    ops[78] = npuop(OP_REG_DPU, 0, DPU_EW_RELUX_CMP_VALUE);
    ops[79] = npuop(OP_REG_DPU, 0, DPU_OUT_CVT_OFFSET);
    value = ((dpu.fp32tofp16_en & 0x1) << 16) | (dpu.out_cvt_scale & 0xFFFF);
    ops[80] = npuop(OP_REG_DPU, value, DPU_OUT_CVT_SCALE);
    ops[81] = npuop(OP_REG_DPU, 0, DPU_OUT_CVT_SHIFT);
    ops[82] = npuop(OP_REG_DPU, 0, DPU_EW_OP_VALUE_0);
    ops[83] = npuop(OP_REG_DPU, 0, DPU_EW_OP_VALUE_1);
    ops[84] = npuop(OP_REG_DPU, 0, DPU_EW_OP_VALUE_2);
    ops[85] = npuop(OP_REG_DPU, 0, DPU_EW_OP_VALUE_3);
    ops[86] = npuop(OP_REG_DPU, 0, DPU_EW_OP_VALUE_4);
    ops[87] = npuop(OP_REG_DPU, 0, DPU_EW_OP_VALUE_5);
    ops[88] = npuop(OP_REG_DPU, 0, DPU_EW_OP_VALUE_6);
    ops[89] = npuop(OP_REG_DPU, 0, DPU_EW_OP_VALUE_7);
    value = (dpu.surf_add & 0x0FFF_FFFF) << 4;
    ops[90] = npuop(OP_REG_DPU, value, DPU_SURFACE_ADD);
    ops[91] = npuop(OP_REG_DPU, 0, DPU_40C4);
    ops[92] = npuop(OP_REG_DPU, 0, DPU_LUT_ACCESS_CFG);
    ops[93] = npuop(OP_REG_DPU, 0, DPU_LUT_ACCESS_DATA);
    ops[94] = npuop(OP_REG_DPU, 0, DPU_LUT_CFG);
    ops[95] = npuop(OP_REG_DPU, 0, DPU_LUT_INFO);
    ops[96] = npuop(OP_REG_DPU, 0, DPU_LUT_LE_START);
    ops[97] = npuop(OP_REG_DPU, 0, DPU_LUT_LE_END);
    ops[98] = npuop(OP_REG_DPU, 0, DPU_LUT_LO_START);
    ops[99] = npuop(OP_REG_DPU, 0, DPU_LUT_LO_END);
    ops[100] = npuop(OP_REG_DPU, 0, DPU_LUT_LE_SLOPE_SCALE);
    ops[101] = npuop(OP_REG_DPU, 0, DPU_LUT_LE_SLOPE_SHIFT);
    ops[102] = npuop(OP_REG_DPU, 0, DPU_LUT_LO_SLOPE_SCALE);
    ops[103] = npuop(OP_REG_DPU, 0, DPU_LUT_LO_SLOPE_SHIFT);
    ops[104] = npuop(OP_NONE, 0, 0);
    ops[105] = npuop(OP_REG_PC, 0, PC_REGISTER_AMOUNTS);
    ops[106] = npuop(OP_40, 0, 0);
    ops[107] = npuop(OP_ENABLE, 0x0d, PC_OPERATION_ENABLE);

    ops
}

fn feature_data_index(
    _c: usize,
    h: usize,
    w: usize,
    c2: usize,
    channel: usize,
    row: usize,
    col: usize,
) -> usize {
    let plane = (channel - 1) / c2;
    let src = plane * h * w * c2;
    let offset = (channel - 1) % c2;
    src + c2 * ((row - 1) * w + (col - 1)) + offset
}

fn weight_fp16_index(c: usize, kernel: usize, channel: usize) -> usize {
    let kpg = (kernel - 1) / 16;
    let cpg = (channel - 1) / 32;
    let base = (cpg * 32) * 16 + (kpg * 16 * c);
    base + ((channel - 1) % 32) + (((kernel - 1) % 16) * 32)
}

fn packed_elements_feature_data(c: usize, h: usize, w: usize, c2: usize) -> usize {
    let mut max_index = 0usize;
    for row in 1..=h {
        for channel in 1..=c {
            max_index = max_index.max(feature_data_index(c, h, w, c2, channel, row, 1));
        }
    }
    max_index + 1
}

fn packed_elements_weight_fp16(c: usize, n: usize) -> usize {
    let mut max_index = 0usize;
    for kernel in 1..=n {
        for channel in 1..=c {
            max_index = max_index.max(weight_fp16_index(c, kernel, channel));
        }
    }
    max_index + 1
}

fn div_ceil(lhs: u32, rhs: u32) -> u32 {
    lhs / rhs + u32::from(lhs % rhs != 0)
}

fn npuop(op: u16, value: u32, reg: u16) -> u64 {
    (((op & 0xffff) as u64) << 48)
        | (((value & 0xffff_ffff) as u64) << 16)
        | ((reg & 0xffff) as u64)
}

#[cfg(test)]
mod tests {
    use crate::types::{AnnotatedRegion, PragmaSpec};

    use super::lower_matmul;
    use crate::types::MatmulOp;

    fn sample_matmul() -> MatmulOp {
        MatmulOp {
            source: AnnotatedRegion {
                pragma: PragmaSpec {
                    operator: "matmul".to_string(),
                    m: 4,
                    n: 16,
                    k: 32,
                    line: 1,
                    column: 1,
                    begin_offset: 0,
                    end_offset: 31,
                    statement_line: 2,
                    statement_col: 1,
                    statement_offset: 32,
                    raw: "#pragma npu matmul M=4 N=16 K=32".to_string(),
                },
                file: "sample.c".to_string(),
                function_name: "example".to_string(),
                begin_line: 2,
                begin_col: 1,
                begin_offset: 32,
                end_line: 8,
                end_col: 1,
                end_offset: 128,
                pragma_begin_offset: 0,
                pragma_end_offset: 31,
            },
            m: 4,
            n: 16,
            k: 32,
            a_symbol: "A".to_string(),
            b_symbol: "B".to_string(),
            c_symbol: "C".to_string(),
            a_element_type: "_Float16".to_string(),
            b_element_type: "_Float16".to_string(),
            c_element_type: "float".to_string(),
            accumulator_symbol: "acc".to_string(),
            loop_variables: ["i".to_string(), "j".to_string(), "k".to_string()],
        }
    }

    #[test]
    fn lowers_to_stable_task_ir() {
        let task_ir = lower_matmul(&sample_matmul()).expect("lowering should succeed");
        assert_eq!(task_ir.regcmd_words.len(), 112);
        assert_eq!(task_ir.task_desc.regcfg_amount, 104);
        assert_eq!(task_ir.task_desc.enable_mask, 0x0d);
        assert_eq!(task_ir.task_desc.int_mask, 0x300);
        assert_eq!(task_ir.submit_desc.flags, 0x05);
        assert_eq!(task_ir.submit_desc.core_mask, 1);
        assert_eq!(task_ir.pack_plan.input_packed_elements, 128);
        assert_eq!(task_ir.unpack_plan.output_packed_elements, 64);
    }
}
