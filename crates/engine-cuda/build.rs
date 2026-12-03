use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=kernels/");
    println!("cargo:rerun-if-env-changed=SECRET_ENGINE_CUDA_ARCH");

    let cuda_path = env::var("CUDA_HOME")
        .or_else(|_| env::var("CUDA_PATH"))
        .unwrap_or_else(|_| "/usr/local/cuda".to_string());

    let arch_flags = env::var("SECRET_ENGINE_CUDA_ARCH").unwrap_or_else(|_| {
        "-gencode=arch=compute_80,code=sm_80 -gencode=arch=compute_86,code=sm_86".to_string()
    });

    let mut build = cc::Build::new();
    build
        .cuda(true)
        .cudart("shared")
        .compiler(format!("{}/bin/nvcc", cuda_path))
        .include("kernels")
        .flag("-O3")
        .flag("--use_fast_math")
        .flag("-std=c++17")
        .flag("--expt-relaxed-constexpr");

    for flag in arch_flags.split_whitespace() {
        build.flag(flag);
    }

    build
        .file("kernels/linear_ops.cu")
        .file("kernels/marlin_moe.cu")
        .file("kernels/gated_deltanet.cu")
        .file("kernels/flash_qsa.cu")
        .file("kernels/ple_uva_bridge.cu")
        .compile("secret_kernels");

    println!("cargo:rustc-link-search=native={}/lib64", cuda_path);
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cuda");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    println!("cargo:rustc-link-search=native={}", out_dir.display());
}