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
}

impl Velocity {
    pub fn new() -> Result<Self> {
        ensure!(unsafe { is_culib_present() }, "cuBLASLt unavailable");
        Ok(Self {
            plan: None,
            handle: Handle(lt::create_handle()?),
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
        let algo = unsafe {
            lt::set_matmul_desc_attribute(
                desc.0,
                CUBLASLT_MATMUL_DESC_TRANSA,
                from_ref(&op).cast(),
                size_of_val(&op),
            )?;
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
            lt::set_matmul_pref_attribute(
                pref.0,
                cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                from_ref(&budget).cast(),
                size_of_val(&budget),
            )?;
            lt::get_matmul_algo_heuristic(self.handle.0, desc.0, w.0, x.0, y.0, y.0, pref.0)?.algo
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
