//! Experimental cuBLASLt BF16 velocity projection. The reference uses the
//! bias epilogue and a 1 MiB heuristic budget. Reuse the backend scratch
//! instead of allocating an additional persistent library workspace.
use anyhow::{ensure, Result};
use cudarc::cublaslt::{result as lt, sys::*};
use cudarc::driver::CudaStream;
use std::ptr::from_ref;

pub const WORKSPACE: usize = 1 << 20;

macro_rules! owned {
    ($name:ident, $ty:ty, $destroy:ident) => {
        struct $name($ty);
        impl Drop for $name {
            fn drop(&mut self) {
                // Only wrap handles successfully created by cuBLASLt.
                unsafe {
                    let _ = lt::$destroy(self.0);
                }
            }
        }
    };
}
owned!(Handle, cublasLtHandle_t, destroy_handle);
owned!(Layout, cublasLtMatrixLayout_t, destroy_matrix_layout);
owned!(Desc, cublasLtMatmulDesc_t, destroy_matmul_desc);
owned!(Pref, cublasLtMatmulPreference_t, destroy_matmul_pref);

struct Plan {
    rows: usize,
    bias: u64,
    desc: Desc,
    w: Layout,
    x: Layout,
    y: Layout,
    algo: cublasLtMatmulAlgo_t,
}

pub struct Velocity {
    plan: Option<Plan>,
    handle: Handle,
    reference: bool,
}

impl Velocity {
    // Try the 12.8 reference's BF16 algorithm only after checking the
    // current library and device support it within the workspace limit.
    fn candidate(
        &self,
        desc: &Desc,
        w: &Layout,
        x: &Layout,
        y: &Layout,
        split: bool,
    ) -> Result<cublasLtMatmulAlgo_t> {
        use cublasLtMatmulAlgoConfigAttributes_t::*;
        use cublasLtMatmulStages_t::*;
        use cudaDataType::{CUDA_R_16BF, CUDA_R_32F};
        use std::mem::MaybeUninit;
        let mut algo = MaybeUninit::uninit();
        let mut result = MaybeUninit::uninit();
        let stages = if split {
            CUBLASLT_MATMUL_STAGES_128x1
        } else {
            CUBLASLT_MATMUL_STAGES_128x2
        };
        unsafe {
            cublasLtMatmulAlgoInit(
                self.handle.0,
                cublasComputeType_t::CUBLAS_COMPUTE_32F,
                CUDA_R_32F,
                CUDA_R_16BF,
                CUDA_R_16BF,
                CUDA_R_16BF,
                CUDA_R_16BF,
                21,
                algo.as_mut_ptr(),
            )
            .result()?;
            let mut algo = algo.assume_init();
            let mut set = |attr, value: u32| {
                cublasLtMatmulAlgoConfigSetAttribute(
                    &mut algo,
                    attr,
                    from_ref(&value).cast(),
                    size_of_val(&value),
                )
                .result()
            };
            set(
                CUBLASLT_ALGO_CONFIG_TILE_ID,
                cublasLtMatmulTile_t::CUBLASLT_MATMUL_TILE_32x32 as u32,
            )?;
            set(CUBLASLT_ALGO_CONFIG_STAGES_ID, stages as u32)?;
            if split {
                set(CUBLASLT_ALGO_CONFIG_SPLITK_NUM, 9)?;
                set(
                    CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                    cublasLtReductionScheme_t::CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE as u32,
                )?;
            }
            cublasLtMatmulAlgoCheck(
                self.handle.0,
                desc.0,
                w.0,
                x.0,
                y.0,
                y.0,
                &algo,
                result.as_mut_ptr(),
            )
            .result()?;
            let result = result.assume_init();
            result.state.result()?;
            ensure!(
                result.workspaceSize <= WORKSPACE,
                "velocity workspace limit"
            );
            Ok(algo)
        }
    }

    pub fn deferred_bias(&self, rows: usize) -> bool {
        // cuBLASLt 12.8 on SM120, W[32,1280], 1 MiB, BF16 epilogue:
        // a sweep over M=1..768 shows a contiguous split-K interval.
        // Both reported split counts (8/9) reduce 192-wide BF16 partials.
        // 13.3's bias epilogue adds before the same reduction has rounded.
        self.reference && (52..=532).contains(&rows)
    }

    pub fn new(reference: bool) -> Result<Self> {
        ensure!(unsafe { is_culib_present() }, "cuBLASLt unavailable");
        Ok(Self {
            plan: None,
            handle: Handle(lt::create_handle()?),
            reference,
        })
    }

    fn prepare(&self, rows: usize, bias: u64) -> Result<Plan> {
        use cublasLtMatmulDescAttributes_t::*;
        use cudaDataType::{CUDA_R_16BF, CUDA_R_32F};
        let w = Layout(lt::create_matrix_layout(CUDA_R_16BF, 1280, 32, 1280)?);
        let x = Layout(lt::create_matrix_layout(
            CUDA_R_16BF,
            1280,
            rows as u64,
            1280,
        )?);
        let y = Layout(lt::create_matrix_layout(CUDA_R_16BF, 32, rows as u64, 32)?);
        let desc = Desc(lt::create_matmul_desc(
            cublasComputeType_t::CUBLAS_COMPUTE_32F,
            CUDA_R_32F,
        )?);
        let pref = Pref(lt::create_matmul_pref()?);
        let op = cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_T;
        let epilogue = cublasLtEpilogue_t::CUBLASLT_EPILOGUE_BIAS;
        let budget = WORKSPACE as u64;
        // Attribute values are copied into the descriptors. The packed bias
        // pointer is checked every time the cached plan is used.
        let split = self.deferred_bias(rows);
        let algo = unsafe {
            lt::set_matmul_desc_attribute(
                desc.0,
                CUBLASLT_MATMUL_DESC_TRANSA,
                from_ref(&op).cast(),
                size_of_val(&op),
            )?;
            if !split {
                lt::set_matmul_desc_attribute(
                    desc.0,
                    CUBLASLT_MATMUL_DESC_EPILOGUE,
                    from_ref(&epilogue).cast(),
                    size_of_val(&epilogue),
                )?;
                lt::set_matmul_desc_attribute(
                    desc.0,
                    CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                    from_ref(&bias).cast(),
                    size_of_val(&bias),
                )?;
            }
            lt::set_matmul_pref_attribute(
                pref.0,
                cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                from_ref(&budget).cast(),
                size_of_val(&budget),
            )?;
            lt::get_matmul_algo_heuristic(self.handle.0, desc.0, w.0, x.0, y.0, y.0, pref.0)?.algo
        };
        let algo = if self.reference {
            self.candidate(&desc, &w, &x, &y, split).unwrap_or(algo)
        } else {
            algo
        };
        Ok(Plan {
            rows,
            bias,
            desc,
            w,
            x,
            y,
            algo,
        })
    }

    /// Caller validates 1280-wide BF16 rows of X, 32x1280 W, 32-wide Y,
    /// 32-element bias and WORKSPACE scratch, live on this stream.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run(
        &mut self,
        stream: &CudaStream,
        rows: usize,
        w: u64,
        x: u64,
        y: u64,
        bias: u64,
        scratch: u64,
    ) -> Result<()> {
        if self
            .plan
            .as_ref()
            .is_none_or(|p| p.rows != rows || p.bias != bias)
        {
            self.plan = Some(self.prepare(rows, bias)?);
        }
        let p = self.plan.as_ref().unwrap();
        lt::matmul(
            self.handle.0,
            p.desc.0,
            from_ref(&1f32).cast(),
            from_ref(&0f32).cast(),
            w as _,
            p.w.0,
            x as _,
            p.x.0,
            y as _,
            p.y.0,
            y as _,
            p.y.0,
            &p.algo,
            scratch as _,
            WORKSPACE,
            stream.cu_stream() as _,
        )?;
        Ok(())
    }
}
