//! Raw mlx-c bindings plus the thin RAII layer the MLX indices use.
//!
//! Only the functions actually called are declared; signatures are copied
//! from `mlx/c/{array,ops,stream,error}.h` (mlx-c 0.7.0).

#![allow(non_camel_case_types)]

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::sync::Once;

use crate::prelude::*;

///////////
// Types //
///////////

/// `mlx_array`: an opaque handle around a pointer.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct mlx_array {
    /// Opaque pointer to the C++ array
    ctx: *mut c_void,
}

/// `mlx_stream`: an opaque handle around a pointer.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct mlx_stream {
    /// Opaque pointer to the C++ stream
    ctx: *mut c_void,
}

/// `mlx_vector_array`: an opaque handle around a pointer.
#[repr(C)]
#[derive(Clone, Copy)]
struct mlx_vector_array {
    /// Opaque pointer to the C++ vector
    ctx: *mut c_void,
}

/// `mlx_vector_string`: an opaque handle around a pointer.
#[repr(C)]
#[derive(Clone, Copy)]
struct mlx_vector_string {
    /// Opaque pointer to the C++ vector
    ctx: *mut c_void,
}

/// `mlx_fast_metal_kernel`: an opaque handle around a pointer.
#[repr(C)]
#[derive(Clone, Copy)]
struct mlx_fast_metal_kernel {
    /// Opaque pointer to the C++ kernel
    ctx: *mut c_void,
}

/// `mlx_fast_metal_kernel_config`: an opaque handle around a pointer.
#[repr(C)]
#[derive(Clone, Copy)]
struct mlx_fast_metal_kernel_config {
    /// Opaque pointer to the C++ config
    ctx: *mut c_void,
}

/// `mlx_dtype` is a C enum, so an `int` on the ABI.
pub type mlx_dtype = c_int;

/// `MLX_UINT32` in the `mlx_dtype` enum.
pub const MLX_UINT32: mlx_dtype = 3;

/// `MLX_FLOAT16` in the `mlx_dtype` enum.
pub const MLX_FLOAT16: mlx_dtype = 9;

/// `MLX_FLOAT32` in the `mlx_dtype` enum.
pub const MLX_FLOAT32: mlx_dtype = 10;

/// MLX's `metal_kernel` binds an input with fewer elements than this in the
/// `constant` address space rather than `device`, and every kernel here
/// declares `const device T*` pointers into its inputs, which then fail to
/// compile. [`MetalKernel::apply`] pads such inputs up; the tail is never
/// read because every kernel indexes from its template arguments.
const MLX_MIN_DEVICE_INPUT: usize = 8;

/// Signature of the callback `mlx_set_error_handler` takes.
type mlx_error_handler_func = unsafe extern "C" fn(msg: *const c_char, data: *mut c_void);

unsafe extern "C" {
    fn mlx_array_new() -> mlx_array;
    fn mlx_array_new_float(val: f32) -> mlx_array;
    fn mlx_array_new_data(
        data: *const c_void,
        shape: *const c_int,
        dim: c_int,
        dtype: mlx_dtype,
    ) -> mlx_array;
    fn mlx_array_free(arr: mlx_array) -> c_int;
    fn mlx_array_dtype(arr: mlx_array) -> mlx_dtype;
    fn mlx_array_size(arr: mlx_array) -> usize;
    fn mlx_array_data_float32(arr: mlx_array) -> *const f32;
    fn mlx_array_data_uint32(arr: mlx_array) -> *const u32;

    fn mlx_addmm(
        res: *mut mlx_array,
        c: mlx_array,
        a: mlx_array,
        b: mlx_array,
        alpha: f32,
        beta: f32,
        s: mlx_stream,
    ) -> c_int;
    fn mlx_transpose(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    fn mlx_astype(res: *mut mlx_array, a: mlx_array, dtype: mlx_dtype, s: mlx_stream) -> c_int;
    fn mlx_concatenate_axis(
        res: *mut mlx_array,
        arrays: mlx_vector_array,
        axis: c_int,
        s: mlx_stream,
    ) -> c_int;

    fn mlx_eval(outputs: mlx_vector_array) -> c_int;
    fn mlx_async_eval(outputs: mlx_vector_array) -> c_int;
    fn mlx_vector_array_new() -> mlx_vector_array;
    fn mlx_vector_array_new_data(data: *const mlx_array, size: usize) -> mlx_vector_array;
    fn mlx_vector_array_get(res: *mut mlx_array, vec: mlx_vector_array, idx: usize) -> c_int;
    fn mlx_vector_array_free(vec: mlx_vector_array) -> c_int;
    fn mlx_vector_string_new_data(data: *const *const c_char, size: usize) -> mlx_vector_string;
    fn mlx_vector_string_free(vec: mlx_vector_string) -> c_int;

    fn mlx_fast_metal_kernel_new(
        name: *const c_char,
        input_names: mlx_vector_string,
        output_names: mlx_vector_string,
        source: *const c_char,
        header: *const c_char,
        ensure_row_contiguous: bool,
        atomic_outputs: bool,
    ) -> mlx_fast_metal_kernel;
    fn mlx_fast_metal_kernel_free(cls: mlx_fast_metal_kernel);
    fn mlx_fast_metal_kernel_apply(
        outputs: *mut mlx_vector_array,
        cls: mlx_fast_metal_kernel,
        inputs: mlx_vector_array,
        config: mlx_fast_metal_kernel_config,
        stream: mlx_stream,
    ) -> c_int;
    fn mlx_fast_metal_kernel_config_new() -> mlx_fast_metal_kernel_config;
    fn mlx_fast_metal_kernel_config_free(cls: mlx_fast_metal_kernel_config);
    fn mlx_fast_metal_kernel_config_add_output_arg(
        cls: mlx_fast_metal_kernel_config,
        shape: *const c_int,
        size: usize,
        dtype: mlx_dtype,
    ) -> c_int;
    fn mlx_fast_metal_kernel_config_set_grid(
        cls: mlx_fast_metal_kernel_config,
        grid1: c_int,
        grid2: c_int,
        grid3: c_int,
    ) -> c_int;
    fn mlx_fast_metal_kernel_config_set_thread_group(
        cls: mlx_fast_metal_kernel_config,
        thread1: c_int,
        thread2: c_int,
        thread3: c_int,
    ) -> c_int;
    fn mlx_fast_metal_kernel_config_add_template_arg_int(
        cls: mlx_fast_metal_kernel_config,
        name: *const c_char,
        value: c_int,
    ) -> c_int;

    fn mlx_default_gpu_stream_new() -> mlx_stream;
    fn mlx_stream_free(stream: mlx_stream) -> c_int;

    fn mlx_set_error_handler(
        handler: mlx_error_handler_func,
        data: *mut c_void,
        dtor: Option<unsafe extern "C" fn(*mut c_void)>,
    );
}

///////////////////
// Error handler //
///////////////////

/// Replaces mlx-c's default handler, which prints and calls `exit(-1)`. This
/// one only prints; the failing call's non-zero return then becomes an
/// [`AnnSearchErrors::MlxError`].
///
/// ### Params
///
/// * `msg` - NUL-terminated message from mlx-c
/// * `_data` - Unused user data
unsafe extern "C" fn print_error(msg: *const c_char, _data: *mut c_void) {
    if !msg.is_null() {
        // SAFETY: mlx-c hands over a NUL-terminated buffer valid for the call.
        let msg = unsafe { CStr::from_ptr(msg) };
        eprintln!("[MLX] {}", msg.to_string_lossy());
    }
}

/// Install [`print_error`] once per process.
pub fn install_error_handler() {
    static ONCE: Once = Once::new();
    // SAFETY: a plain function pointer with no user data and no destructor.
    ONCE.call_once(|| unsafe { mlx_set_error_handler(print_error, std::ptr::null_mut(), None) });
}

/// Map an mlx-c return code onto the crate error.
///
/// ### Params
///
/// * `code` - Return code, zero on success
/// * `op` - Name of the mlx-c call, for the error message
///
/// ### Returns
///
/// `Ok(())` on zero, `MlxError` otherwise
fn check(code: c_int, op: &'static str) -> Result<(), AnnSearchErrors> {
    if code == 0 {
        Ok(())
    } else {
        Err(AnnSearchErrors::MlxError { op, code })
    }
}

unsafe extern "C" {
    fn mlx_clear_cache() -> c_int;
    fn mlx_get_active_memory(res: *mut usize) -> c_int;
    fn mlx_device_new() -> mlx_device;
    fn mlx_device_free(dev: mlx_device) -> c_int;
    fn mlx_get_default_device(dev: *mut mlx_device) -> c_int;
    fn mlx_device_info_new() -> mlx_device_info;
    fn mlx_device_info_free(info: mlx_device_info) -> c_int;
    fn mlx_device_info_get(info: *mut mlx_device_info, dev: mlx_device) -> c_int;
    fn mlx_device_info_get_size(
        value: *mut usize,
        info: mlx_device_info,
        key: *const c_char,
    ) -> c_int;
}

/// `mlx_device`: an opaque handle around a pointer.
#[repr(C)]
#[derive(Clone, Copy)]
struct mlx_device {
    ctx: *mut c_void,
}

/// `mlx_device_info`: an opaque handle around a pointer.
#[repr(C)]
#[derive(Clone, Copy)]
struct mlx_device_info {
    ctx: *mut c_void,
}

/// Device memory MLX holds now and the default device's recommended working
/// set, in bytes.
///
/// ### Returns
///
/// `Some((active, budget))`, or `None` when either cannot be read
pub fn memory_budget() -> Option<(usize, usize)> {
    let key = CString::new("max_recommended_working_set_size").expect("no NUL");
    let mut active = 0usize;
    let mut budget = 0usize;
    // SAFETY: every handle is created and freed here; out-pointers are live
    // locals.
    let ok = unsafe {
        let mut dev = mlx_device_new();
        let mut info = mlx_device_info_new();
        let ok = mlx_get_active_memory(&mut active) == 0
            && mlx_get_default_device(&mut dev) == 0
            && mlx_device_info_get(&mut info, dev) == 0
            && mlx_device_info_get_size(&mut budget, info, key.as_ptr()) == 0;
        mlx_device_info_free(info);
        mlx_device_free(dev);
        ok
    };
    (ok && budget > 0).then_some((active, budget))
}

/// Hand MLX's cached free buffers back to the system.
///
/// MLX keeps freed device buffers for reuse, and on unified memory they count
/// against the process. A build's transients (k-means tiles, staged uploads)
/// would otherwise stay resident for the index's lifetime.
///
/// ### Returns
///
/// `Ok(())`, or `MlxError` if mlx-c reports a failure
pub fn clear_cache() -> Result<(), AnnSearchErrors> {
    // SAFETY: no arguments, no preconditions.
    check(unsafe { mlx_clear_cache() }, "mlx_clear_cache")
}

/// Evaluate several arrays in one graph run.
///
/// ### Params
///
/// * `arrays` - Arrays to materialise
/// * `async_` - Submit and return at once (`mlx_async_eval`) instead of
///   waiting. A later blocking eval of the same arrays waits for them.
///
/// ### Returns
///
/// `Ok(())` once submitted (async) or materialised
pub fn eval_all(arrays: &[&Array], async_: bool) -> Result<(), AnnSearchErrors> {
    let raw: Vec<mlx_array> = arrays.iter().map(|a| a.raw).collect();
    // SAFETY: the vector holds copies of live handles and is freed below.
    unsafe {
        let v = mlx_vector_array_new_data(raw.as_ptr(), raw.len());
        let code = if async_ {
            mlx_async_eval(v)
        } else {
            mlx_eval(v)
        };
        mlx_vector_array_free(v);
        check(code, if async_ { "mlx_async_eval" } else { "mlx_eval" })
    }
}

////////////
// Stream //
////////////

/// Owned MLX stream on the default GPU device.
///
/// MLX streams are thread affine (the GPU command encoder is registered per
/// thread), so the raw pointer keeps this `!Send` and `!Sync` on purpose.
pub struct Stream {
    /// The raw handle
    raw: mlx_stream,
}

impl Stream {
    /// New stream on the default GPU device.
    ///
    /// ### Returns
    ///
    /// The owned stream
    pub fn default_gpu() -> Self {
        // SAFETY: no preconditions; the handle is freed in `Drop`.
        Self {
            raw: unsafe { mlx_default_gpu_stream_new() },
        }
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // SAFETY: owned handle, freed exactly once.
        unsafe { mlx_stream_free(self.raw) };
    }
}

///////////
// Array //
///////////

/// Owned MLX array, freed on drop. Ops are lazy: nothing runs on the device
/// until [`Array::eval`].
pub struct Array {
    /// The raw handle
    raw: mlx_array,
}

impl Drop for Array {
    fn drop(&mut self) {
        // SAFETY: owned handle, freed exactly once.
        unsafe { mlx_array_free(self.raw) };
    }
}

/// Run one mlx-c op that writes into a fresh `mlx_array`.
///
/// ### Params
///
/// * `op` - Name of the call, for the error message
/// * `f` - Closure making the call against the output slot
///
/// ### Returns
///
/// The owned result array
fn op_into(
    op: &'static str,
    f: impl FnOnce(*mut mlx_array) -> c_int,
) -> Result<Array, AnnSearchErrors> {
    // SAFETY: `mlx_array_new` returns an empty handle that the op overwrites;
    // the wrapper owns it from here, so it is freed even when the op fails.
    let mut out = Array {
        raw: unsafe { mlx_array_new() },
    };
    check(f(&mut out.raw), op)?;
    Ok(out)
}

impl Array {
    /// Copy a row-major f32 buffer into a new array.
    ///
    /// ### Params
    ///
    /// * `data` - Row-major values, `shape.iter().product()` of them
    /// * `shape` - Array shape
    ///
    /// ### Returns
    ///
    /// The owned array
    pub fn from_f32(data: &[f32], shape: &[i32]) -> Self {
        debug_assert_eq!(
            data.len(),
            shape.iter().map(|&s| s as usize).product::<usize>()
        );
        // SAFETY: mlx-c copies `data`, so the borrow only needs to outlive
        // the call.
        Self {
            raw: unsafe {
                mlx_array_new_data(
                    data.as_ptr().cast(),
                    shape.as_ptr(),
                    shape.len() as c_int,
                    MLX_FLOAT32,
                )
            },
        }
    }

    /// Scalar f32 array, broadcastable against anything.
    ///
    /// ### Params
    ///
    /// * `val` - The value
    ///
    /// ### Returns
    ///
    /// The owned array
    pub fn scalar_f32(val: f32) -> Self {
        // SAFETY: no preconditions.
        Self {
            raw: unsafe { mlx_array_new_float(val) },
        }
    }

    /// `alpha * (a @ b) + beta * c`, with `c` broadcast to the output shape.
    ///
    /// ### Params
    ///
    /// * `c` - Additive term
    /// * `a` - Left matrix
    /// * `b` - Right matrix
    /// * `alpha` - Scale on the product
    /// * `beta` - Scale on `c`
    /// * `s` - Stream to run on
    ///
    /// ### Returns
    ///
    /// The (lazy) result
    pub fn addmm(
        c: &Array,
        a: &Array,
        b: &Array,
        alpha: f32,
        beta: f32,
        s: &Stream,
    ) -> Result<Array, AnnSearchErrors> {
        op_into("mlx_addmm", |out| unsafe {
            mlx_addmm(out, c.raw, a.raw, b.raw, alpha, beta, s.raw)
        })
    }

    /// Reverse the axes (a view, no copy until something needs one).
    ///
    /// ### Params
    ///
    /// * `s` - Stream to run on
    ///
    /// ### Returns
    ///
    /// The (lazy) transpose
    pub fn transpose(&self, s: &Stream) -> Result<Array, AnnSearchErrors> {
        op_into("mlx_transpose", |out| unsafe {
            mlx_transpose(out, self.raw, s.raw)
        })
    }

    /// Cast to another element type.
    ///
    /// ### Params
    ///
    /// * `dtype` - Target element type
    /// * `s` - Stream to run on
    ///
    /// ### Returns
    ///
    /// The (lazy) cast
    pub fn astype(&self, dtype: mlx_dtype, s: &Stream) -> Result<Array, AnnSearchErrors> {
        op_into("mlx_astype", |out| unsafe {
            mlx_astype(out, self.raw, dtype, s.raw)
        })
    }

    /// Borrow the f32 buffer of an evaluated, contiguous array.
    ///
    /// ### Returns
    ///
    /// The values, row-major
    pub fn as_f32(&self) -> Result<&[f32], AnnSearchErrors> {
        // SAFETY: the dtype check makes the reinterpretation sound; the slice
        // borrows `self`, which keeps the buffer alive.
        unsafe {
            if mlx_array_dtype(self.raw) != MLX_FLOAT32 {
                return Err(AnnSearchErrors::MlxError {
                    op: "mlx_array_data_float32 (dtype)",
                    code: mlx_array_dtype(self.raw),
                });
            }
            let ptr = mlx_array_data_float32(self.raw);
            if ptr.is_null() {
                return Err(AnnSearchErrors::MlxError {
                    op: "mlx_array_data_float32",
                    code: -1,
                });
            }
            Ok(std::slice::from_raw_parts(ptr, mlx_array_size(self.raw)))
        }
    }

    /// Borrow the u32 buffer of an evaluated, contiguous array.
    ///
    /// ### Returns
    ///
    /// The values, row-major
    pub fn as_u32(&self) -> Result<&[u32], AnnSearchErrors> {
        // SAFETY: as for `as_f32`.
        unsafe {
            if mlx_array_dtype(self.raw) != MLX_UINT32 {
                return Err(AnnSearchErrors::MlxError {
                    op: "mlx_array_data_uint32 (dtype)",
                    code: mlx_array_dtype(self.raw),
                });
            }
            let ptr = mlx_array_data_uint32(self.raw);
            if ptr.is_null() {
                return Err(AnnSearchErrors::MlxError {
                    op: "mlx_array_data_uint32",
                    code: -1,
                });
            }
            Ok(std::slice::from_raw_parts(ptr, mlx_array_size(self.raw)))
        }
    }
}

//////////////////////////
// Array ops (IVF MLX) //
//////////////////////////

unsafe extern "C" {
    fn mlx_add(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    fn mlx_subtract(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    fn mlx_multiply(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    fn mlx_divide(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    fn mlx_maximum(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    fn mlx_greater(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    fn mlx_where(
        res: *mut mlx_array,
        condition: mlx_array,
        x: mlx_array,
        y: mlx_array,
        s: mlx_stream,
    ) -> c_int;
    fn mlx_square(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    fn mlx_rsqrt(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    fn mlx_sum_axis(
        res: *mut mlx_array,
        a: mlx_array,
        axis: c_int,
        keepdims: bool,
        s: mlx_stream,
    ) -> c_int;
    fn mlx_argsort_axis(res: *mut mlx_array, a: mlx_array, axis: c_int, s: mlx_stream) -> c_int;
    fn mlx_reshape(
        res: *mut mlx_array,
        a: mlx_array,
        shape: *const c_int,
        shape_num: usize,
        s: mlx_stream,
    ) -> c_int;
    fn mlx_slice(
        res: *mut mlx_array,
        a: mlx_array,
        start: *const c_int,
        start_num: usize,
        stop: *const c_int,
        stop_num: usize,
        strides: *const c_int,
        strides_num: usize,
        s: mlx_stream,
    ) -> c_int;
    fn mlx_take_axis(
        res: *mut mlx_array,
        a: mlx_array,
        indices: mlx_array,
        axis: c_int,
        s: mlx_stream,
    ) -> c_int;
    fn mlx_scatter_add(
        res: *mut mlx_array,
        a: mlx_array,
        indices: mlx_vector_array,
        updates: mlx_array,
        axes: *const c_int,
        axes_num: usize,
        s: mlx_stream,
    ) -> c_int;
    fn mlx_zeros(
        res: *mut mlx_array,
        shape: *const c_int,
        shape_num: usize,
        dtype: mlx_dtype,
        s: mlx_stream,
    ) -> c_int;
    fn mlx_ones(
        res: *mut mlx_array,
        shape: *const c_int,
        shape_num: usize,
        dtype: mlx_dtype,
        s: mlx_stream,
    ) -> c_int;
}

impl Array {
    /// Copy a row-major u32 buffer into a new array.
    ///
    /// ### Params
    ///
    /// * `data` - Row-major values, `shape.iter().product()` of them
    /// * `shape` - Array shape
    ///
    /// ### Returns
    ///
    /// The owned array
    pub fn from_u32(data: &[u32], shape: &[i32]) -> Self {
        debug_assert_eq!(
            data.len(),
            shape.iter().map(|&s| s as usize).product::<usize>()
        );
        // SAFETY: mlx-c copies `data`, so the borrow only needs to outlive
        // the call.
        Self {
            raw: unsafe {
                mlx_array_new_data(
                    data.as_ptr().cast(),
                    shape.as_ptr(),
                    shape.len() as c_int,
                    MLX_UINT32,
                )
            },
        }
    }

    /// Array of zeros.
    ///
    /// ### Params
    ///
    /// * `shape` - Array shape
    /// * `dtype` - Element type
    /// * `s` - Stream to run on
    ///
    /// ### Returns
    ///
    /// The (lazy) array
    pub fn zeros(shape: &[i32], dtype: mlx_dtype, s: &Stream) -> Result<Array, AnnSearchErrors> {
        op_into("mlx_zeros", |out| unsafe {
            mlx_zeros(out, shape.as_ptr(), shape.len(), dtype, s.raw)
        })
    }

    /// Array of ones.
    ///
    /// ### Params
    ///
    /// * `shape` - Array shape
    /// * `dtype` - Element type
    /// * `s` - Stream to run on
    ///
    /// ### Returns
    ///
    /// The (lazy) array
    pub fn ones(shape: &[i32], dtype: mlx_dtype, s: &Stream) -> Result<Array, AnnSearchErrors> {
        op_into("mlx_ones", |out| unsafe {
            mlx_ones(out, shape.as_ptr(), shape.len(), dtype, s.raw)
        })
    }

    /// Elementwise `self + b`, broadcasting.
    ///
    /// ### Params
    ///
    /// * `b` - Right operand
    /// * `s` - Stream to run on
    ///
    /// ### Returns
    ///
    /// The (lazy) result
    pub fn add(&self, b: &Array, s: &Stream) -> Result<Array, AnnSearchErrors> {
        op_into("mlx_add", |out| unsafe {
            mlx_add(out, self.raw, b.raw, s.raw)
        })
    }

    /// Elementwise `self - b`, broadcasting.
    ///
    /// ### Params
    ///
    /// * `b` - Right operand
    /// * `s` - Stream to run on
    ///
    /// ### Returns
    ///
    /// The (lazy) result
    pub fn subtract(&self, b: &Array, s: &Stream) -> Result<Array, AnnSearchErrors> {
        op_into("mlx_subtract", |out| unsafe {
            mlx_subtract(out, self.raw, b.raw, s.raw)
        })
    }

    /// Elementwise `self * b`, broadcasting.
    ///
    /// ### Params
    ///
    /// * `b` - Right operand
    /// * `s` - Stream to run on
    ///
    /// ### Returns
    ///
    /// The (lazy) result
    pub fn multiply(&self, b: &Array, s: &Stream) -> Result<Array, AnnSearchErrors> {
        op_into("mlx_multiply", |out| unsafe {
            mlx_multiply(out, self.raw, b.raw, s.raw)
        })
    }

    /// Elementwise `self / b`, broadcasting.
    ///
    /// ### Params
    ///
    /// * `b` - Right operand
    /// * `s` - Stream to run on
    ///
    /// ### Returns
    ///
    /// The (lazy) result
    pub fn divide(&self, b: &Array, s: &Stream) -> Result<Array, AnnSearchErrors> {
        op_into("mlx_divide", |out| unsafe {
            mlx_divide(out, self.raw, b.raw, s.raw)
        })
    }

    /// Elementwise `max(self, b)`, broadcasting.
    ///
    /// ### Params
    ///
    /// * `b` - Right operand
    /// * `s` - Stream to run on
    ///
    /// ### Returns
    ///
    /// The (lazy) result
    pub fn maximum(&self, b: &Array, s: &Stream) -> Result<Array, AnnSearchErrors> {
        op_into("mlx_maximum", |out| unsafe {
            mlx_maximum(out, self.raw, b.raw, s.raw)
        })
    }

    /// Elementwise `self > b` as a bool array, broadcasting.
    ///
    /// ### Params
    ///
    /// * `b` - Right operand
    /// * `s` - Stream to run on
    ///
    /// ### Returns
    ///
    /// The (lazy) result
    pub fn greater(&self, b: &Array, s: &Stream) -> Result<Array, AnnSearchErrors> {
        op_into("mlx_greater", |out| unsafe {
            mlx_greater(out, self.raw, b.raw, s.raw)
        })
    }

    /// Elementwise select: `x` where `cond`, else `y`, broadcasting.
    ///
    /// ### Params
    ///
    /// * `cond` - Boolean mask
    /// * `x` - Values where the mask is true
    /// * `y` - Values where the mask is false
    /// * `s` - Stream to run on
    ///
    /// ### Returns
    ///
    /// The (lazy) result
    pub fn select(
        cond: &Array,
        x: &Array,
        y: &Array,
        s: &Stream,
    ) -> Result<Array, AnnSearchErrors> {
        op_into("mlx_where", |out| unsafe {
            mlx_where(out, cond.raw, x.raw, y.raw, s.raw)
        })
    }

    /// Elementwise square.
    ///
    /// ### Params
    ///
    /// * `s` - Stream to run on
    ///
    /// ### Returns
    ///
    /// The (lazy) result
    pub fn square(&self, s: &Stream) -> Result<Array, AnnSearchErrors> {
        op_into("mlx_square", |out| unsafe {
            mlx_square(out, self.raw, s.raw)
        })
    }

    /// Elementwise reciprocal square root.
    ///
    /// ### Params
    ///
    /// * `s` - Stream to run on
    ///
    /// ### Returns
    ///
    /// The (lazy) result
    pub fn rsqrt(&self, s: &Stream) -> Result<Array, AnnSearchErrors> {
        op_into("mlx_rsqrt", |out| unsafe {
            mlx_rsqrt(out, self.raw, s.raw)
        })
    }

    /// Sum over one axis.
    ///
    /// ### Params
    ///
    /// * `axis` - Axis to reduce
    /// * `keepdims` - Keep the reduced axis with length 1
    /// * `s` - Stream to run on
    ///
    /// ### Returns
    ///
    /// The (lazy) result
    pub fn sum_axis(
        &self,
        axis: i32,
        keepdims: bool,
        s: &Stream,
    ) -> Result<Array, AnnSearchErrors> {
        op_into("mlx_sum_axis", |out| unsafe {
            mlx_sum_axis(out, self.raw, axis, keepdims, s.raw)
        })
    }

    /// Indices that sort along one axis, as u32.
    ///
    /// ### Params
    ///
    /// * `axis` - Axis to sort
    /// * `s` - Stream to run on
    ///
    /// ### Returns
    ///
    /// The (lazy) result
    pub fn argsort_axis(&self, axis: i32, s: &Stream) -> Result<Array, AnnSearchErrors> {
        op_into("mlx_argsort_axis", |out| unsafe {
            mlx_argsort_axis(out, self.raw, axis, s.raw)
        })
    }

    /// Reshape (a view where the layout allows).
    ///
    /// ### Params
    ///
    /// * `shape` - New shape, same element count
    /// * `s` - Stream to run on
    ///
    /// ### Returns
    ///
    /// The (lazy) result
    pub fn reshape(&self, shape: &[i32], s: &Stream) -> Result<Array, AnnSearchErrors> {
        op_into("mlx_reshape", |out| unsafe {
            mlx_reshape(out, self.raw, shape.as_ptr(), shape.len(), s.raw)
        })
    }

    /// Unit-stride slice `[start, stop)` on every axis.
    ///
    /// ### Params
    ///
    /// * `start` - Start per axis
    /// * `stop` - Exclusive stop per axis
    /// * `s` - Stream to run on
    ///
    /// ### Returns
    ///
    /// The (lazy) slice
    pub fn slice(&self, start: &[i32], stop: &[i32], s: &Stream) -> Result<Array, AnnSearchErrors> {
        let strides = vec![1i32; start.len()];
        op_into("mlx_slice", |out| unsafe {
            mlx_slice(
                out,
                self.raw,
                start.as_ptr(),
                start.len(),
                stop.as_ptr(),
                stop.len(),
                strides.as_ptr(),
                strides.len(),
                s.raw,
            )
        })
    }

    /// Rows of `self` at `indices`, along axis 0.
    ///
    /// ### Params
    ///
    /// * `indices` - Row ids, shape `[m]`
    /// * `s` - Stream to run on
    ///
    /// ### Returns
    ///
    /// The (lazy) gathered rows, shape `[m, rest of self's shape...]`
    pub fn take_rows(&self, indices: &Array, s: &Stream) -> Result<Array, AnnSearchErrors> {
        op_into("mlx_take_axis", |out| unsafe {
            mlx_take_axis(out, self.raw, indices.raw, 0, s.raw)
        })
    }

    /// `self` with `updates` added at `indices` along axis 0. Duplicate
    /// indices accumulate.
    ///
    /// ### Params
    ///
    /// * `indices` - Row index per update, shape `[m]`
    /// * `updates` - Shape `[m, 1, rest of self's shape...]`
    /// * `s` - Stream to run on
    ///
    /// ### Returns
    ///
    /// The (lazy) result
    pub fn scatter_add_rows(
        &self,
        indices: &Array,
        updates: &Array,
        s: &Stream,
    ) -> Result<Array, AnnSearchErrors> {
        let axes = [0 as c_int];
        // SAFETY: the vector holds a copy of a live handle and is freed below.
        unsafe {
            let idx = mlx_vector_array_new_data(&indices.raw, 1);
            let res = op_into("mlx_scatter_add", |out| {
                mlx_scatter_add(out, self.raw, idx, updates.raw, axes.as_ptr(), 1, s.raw)
            });
            mlx_vector_array_free(idx);
            res
        }
    }
}

//////////////////
// Metal kernel //
//////////////////

/// Specification of one kernel output.
pub struct OutputSpec<'a> {
    /// Output shape
    pub shape: &'a [i32],
    /// Output element type
    pub dtype: mlx_dtype,
}

/// A custom Metal kernel compiled through MLX's `metal_kernel`. MLX generates
/// the signature from the input and output names and JIT-compiles once per
/// distinct set of template arguments.
pub struct MetalKernel {
    /// The raw handle
    raw: mlx_fast_metal_kernel,
}

impl Drop for MetalKernel {
    fn drop(&mut self) {
        // SAFETY: owned handle, freed exactly once.
        unsafe { mlx_fast_metal_kernel_free(self.raw) };
    }
}

/// Kernel input handles, with any input below [`MLX_MIN_DEVICE_INPUT`]
/// elements flattened and zero-padded up to it.
///
/// ### Params
///
/// * `inputs` - Kernel inputs, in the registered order
/// * `s` - Stream to run on
///
/// ### Returns
///
/// The padded arrays (the caller keeps them alive until the kernel is
/// queued) and the raw handles to pass
fn device_inputs(
    inputs: &[&Array],
    s: &Stream,
) -> Result<(Vec<Array>, Vec<mlx_array>), AnnSearchErrors> {
    let mut padded = Vec::new();
    let mut raw = Vec::with_capacity(inputs.len());
    for a in inputs {
        // SAFETY: reads metadata of a live handle.
        let (size, dtype) = unsafe { (mlx_array_size(a.raw), mlx_array_dtype(a.raw)) };
        if size >= MLX_MIN_DEVICE_INPUT {
            raw.push(a.raw);
            continue;
        }
        let flat = a.reshape(&[size as i32], s)?;
        let tail = Array::zeros(&[(MLX_MIN_DEVICE_INPUT - size) as i32], dtype, s)?;
        let parts = [flat.raw, tail.raw];
        // SAFETY: the vector holds copies of live handles and is freed below.
        let p = unsafe {
            let v = mlx_vector_array_new_data(parts.as_ptr(), parts.len());
            let res = op_into("mlx_concatenate_axis", |out| {
                mlx_concatenate_axis(out, v, 0, s.raw)
            });
            mlx_vector_array_free(v);
            res
        }?;
        raw.push(p.raw);
        padded.push(p);
    }
    Ok((padded, raw))
}

impl MetalKernel {
    /// Register a kernel body.
    ///
    /// ### Params
    ///
    /// * `name` - Kernel name
    /// * `inputs` - Input buffer names, in `apply` order
    /// * `outputs` - Output buffer names, in `apply` order
    /// * `source` - Metal body; the signature is generated by MLX
    ///
    /// ### Returns
    ///
    /// The kernel handle
    pub fn new(name: &str, inputs: &[&str], outputs: &[&str], source: &str) -> Self {
        let cstr = |s: &str| CString::new(s).expect("kernel strings carry no NUL");
        let in_c: Vec<CString> = inputs.iter().map(|s| cstr(s)).collect();
        let out_c: Vec<CString> = outputs.iter().map(|s| cstr(s)).collect();
        let in_p: Vec<*const c_char> = in_c.iter().map(|s| s.as_ptr()).collect();
        let out_p: Vec<*const c_char> = out_c.iter().map(|s| s.as_ptr()).collect();
        let (name, source, header) = (cstr(name), cstr(source), cstr(""));
        // SAFETY: mlx-c copies every string; the vectors are freed after.
        unsafe {
            let in_v = mlx_vector_string_new_data(in_p.as_ptr(), in_p.len());
            let out_v = mlx_vector_string_new_data(out_p.as_ptr(), out_p.len());
            let raw = mlx_fast_metal_kernel_new(
                name.as_ptr(),
                in_v,
                out_v,
                source.as_ptr(),
                header.as_ptr(),
                true,
                false,
            );
            mlx_vector_string_free(in_v);
            mlx_vector_string_free(out_v);
            Self { raw }
        }
    }

    /// Queue the kernel on a stream (lazy, like any MLX op).
    ///
    /// ### Params
    ///
    /// * `inputs` - Input arrays, in the registered order
    /// * `outputs` - Output specs, in the registered order
    /// * `grid` - Total threads per axis (`dispatchThreads` semantics)
    /// * `threadgroup` - Threads per threadgroup per axis
    /// * `template_ints` - Integer template arguments
    /// * `s` - Stream to run on
    ///
    /// ### Returns
    ///
    /// The output arrays, in the registered order
    pub fn apply(
        &self,
        inputs: &[&Array],
        outputs: &[OutputSpec],
        grid: [i32; 3],
        threadgroup: [i32; 3],
        template_ints: &[(&str, i32)],
        s: &Stream,
    ) -> Result<Vec<Array>, AnnSearchErrors> {
        let (_padded, raw_in) = device_inputs(inputs, s)?;
        let names: Vec<CString> = template_ints
            .iter()
            .map(|(n, _)| CString::new(*n).expect("template names carry no NUL"))
            .collect();
        // SAFETY: every handle created here is freed before returning; the
        // outputs move into owned `Array`s.
        unsafe {
            let config = mlx_fast_metal_kernel_config_new();
            let in_v = mlx_vector_array_new_data(raw_in.as_ptr(), raw_in.len());
            let mut out_v = mlx_vector_array_new();
            let mut code = 0;
            for o in outputs {
                code |= mlx_fast_metal_kernel_config_add_output_arg(
                    config,
                    o.shape.as_ptr(),
                    o.shape.len(),
                    o.dtype,
                );
            }
            code |= mlx_fast_metal_kernel_config_set_grid(config, grid[0], grid[1], grid[2]);
            code |= mlx_fast_metal_kernel_config_set_thread_group(
                config,
                threadgroup[0],
                threadgroup[1],
                threadgroup[2],
            );
            for (name, (_, v)) in names.iter().zip(template_ints) {
                code |=
                    mlx_fast_metal_kernel_config_add_template_arg_int(config, name.as_ptr(), *v);
            }
            if code == 0 {
                code = mlx_fast_metal_kernel_apply(&mut out_v, self.raw, in_v, config, s.raw);
            }
            let mut res = Vec::with_capacity(outputs.len());
            if code == 0 {
                for i in 0..outputs.len() {
                    let mut a = Array {
                        raw: mlx_array_new(),
                    };
                    code |= mlx_vector_array_get(&mut a.raw, out_v, i);
                    res.push(a);
                }
            }
            mlx_vector_array_free(in_v);
            mlx_vector_array_free(out_v);
            mlx_fast_metal_kernel_config_free(config);
            check(code, "mlx_fast_metal_kernel_apply")?;
            Ok(res)
        }
    }
}

//////////////////////////////////
// NN-Descent additions (mlx-c) //
//////////////////////////////////

unsafe extern "C" {
    fn mlx_fast_metal_kernel_config_set_init_value(
        cls: mlx_fast_metal_kernel_config,
        value: f32,
    ) -> c_int;
}

impl MetalKernel {
    /// Register a kernel body with a header of helper functions, optionally
    /// with every output typed `device atomic<T>*`.
    ///
    /// MLX makes the atomic choice per kernel, not per output, so every output
    /// of an atomic kernel is written through `atomic_store_explicit` or an
    /// atomic RMW. Pair it with [`MetalKernel::apply_zeroed`]: atomic outputs
    /// need a defined starting value.
    ///
    /// ### Params
    ///
    /// * `name` - Kernel name
    /// * `inputs` - Input buffer names, in `apply` order
    /// * `outputs` - Output buffer names, in `apply` order
    /// * `header` - Metal source placed before the generated kernel
    /// * `source` - Metal body; the signature is generated by MLX
    /// * `atomic_outputs` - Type every output as `device atomic<T>*`
    ///
    /// ### Returns
    ///
    /// The kernel handle
    pub fn with_header(
        name: &str,
        inputs: &[&str],
        outputs: &[&str],
        header: &str,
        source: &str,
        atomic_outputs: bool,
    ) -> Self {
        let cstr = |s: &str| CString::new(s).expect("kernel strings carry no NUL");
        let in_c: Vec<CString> = inputs.iter().map(|s| cstr(s)).collect();
        let out_c: Vec<CString> = outputs.iter().map(|s| cstr(s)).collect();
        let in_p: Vec<*const c_char> = in_c.iter().map(|s| s.as_ptr()).collect();
        let out_p: Vec<*const c_char> = out_c.iter().map(|s| s.as_ptr()).collect();
        let (name, source, header) = (cstr(name), cstr(source), cstr(header));
        // SAFETY: mlx-c copies every string; the vectors are freed after.
        unsafe {
            let in_v = mlx_vector_string_new_data(in_p.as_ptr(), in_p.len());
            let out_v = mlx_vector_string_new_data(out_p.as_ptr(), out_p.len());
            let raw = mlx_fast_metal_kernel_new(
                name.as_ptr(),
                in_v,
                out_v,
                source.as_ptr(),
                header.as_ptr(),
                true,
                atomic_outputs,
            );
            mlx_vector_string_free(in_v);
            mlx_vector_string_free(out_v);
            Self { raw }
        }
    }

    /// Queue the kernel with every output zero-filled first. Same contract as
    /// [`MetalKernel::apply`] otherwise.
    ///
    /// ### Params
    ///
    /// * `inputs` - Input arrays, in the registered order
    /// * `outputs` - Output specs, in the registered order
    /// * `grid` - Total threads per axis (`dispatchThreads` semantics)
    /// * `threadgroup` - Threads per threadgroup per axis
    /// * `template_ints` - Integer template arguments
    /// * `s` - Stream to run on
    ///
    /// ### Returns
    ///
    /// The output arrays, in the registered order
    pub fn apply_zeroed(
        &self,
        inputs: &[&Array],
        outputs: &[OutputSpec],
        grid: [i32; 3],
        threadgroup: [i32; 3],
        template_ints: &[(&str, i32)],
        s: &Stream,
    ) -> Result<Vec<Array>, AnnSearchErrors> {
        let (_padded, raw_in) = device_inputs(inputs, s)?;
        let names: Vec<CString> = template_ints
            .iter()
            .map(|(n, _)| CString::new(*n).expect("template names carry no NUL"))
            .collect();
        // SAFETY: as for `apply`.
        unsafe {
            let config = mlx_fast_metal_kernel_config_new();
            let in_v = mlx_vector_array_new_data(raw_in.as_ptr(), raw_in.len());
            let mut out_v = mlx_vector_array_new();
            let mut code = mlx_fast_metal_kernel_config_set_init_value(config, 0.0);
            for o in outputs {
                code |= mlx_fast_metal_kernel_config_add_output_arg(
                    config,
                    o.shape.as_ptr(),
                    o.shape.len(),
                    o.dtype,
                );
            }
            code |= mlx_fast_metal_kernel_config_set_grid(config, grid[0], grid[1], grid[2]);
            code |= mlx_fast_metal_kernel_config_set_thread_group(
                config,
                threadgroup[0],
                threadgroup[1],
                threadgroup[2],
            );
            for (name, (_, v)) in names.iter().zip(template_ints) {
                code |=
                    mlx_fast_metal_kernel_config_add_template_arg_int(config, name.as_ptr(), *v);
            }
            if code == 0 {
                code = mlx_fast_metal_kernel_apply(&mut out_v, self.raw, in_v, config, s.raw);
            }
            let mut res = Vec::with_capacity(outputs.len());
            if code == 0 {
                for i in 0..outputs.len() {
                    let mut a = Array {
                        raw: mlx_array_new(),
                    };
                    code |= mlx_vector_array_get(&mut a.raw, out_v, i);
                    res.push(a);
                }
            }
            mlx_vector_array_free(in_v);
            mlx_vector_array_free(out_v);
            mlx_fast_metal_kernel_config_free(config);
            check(code, "mlx_fast_metal_kernel_apply")?;
            Ok(res)
        }
    }
}
