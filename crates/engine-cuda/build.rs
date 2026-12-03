use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let kernels = [
        "kernels/flash_qsa.cu",
        "kernels/gated_deltanet.cu",
        "kernels/linear_ops.cu",
        "kernels/marlin_moe.cu",
        "kernels/ple_uva_bridge.cu",
        "kernels/rope_yarn.cu",
    ];

    for k in &kernels {
        println!("cargo:rerun-if-changed={k}");
    }
    println!("cargo:rerun-if-changed=kernels/common.cuh");

    let mut obj_files = Vec::new();
    for kernel in &kernels {
        let stem = PathBuf::from(kernel).file_stem().unwrap().to_str().unwrap().to_string();
        let obj = out_dir.join(format!("{stem}.o"));

        let status = Command::new("nvcc")
            .args([
                "-O3",
                "--use_fast_math",
                "-std=c++17",
                "-Xcompiler",
                "-fPIC",
                // Arquiteturas Ampere: sm_80 (CMP 170HX / GA100) + sm_86 (RTX 3090 / GA102)
                "-gencode=arch=compute_80,code=sm_80",
                "-gencode=arch=compute_86,code=sm_86",
                "-gencode=arch=compute_86,code=compute_86",
                "-I",
                "kernels",
                "-c",
                kernel,
                "-o",
            ])
            .arg(&obj)
            .status()
            .expect("Falha ao invocar nvcc");

        assert!(status.success(), "Erro ao compilar kernel CUDA: {kernel}");
        obj_files.push(obj);
    }

    let lib_path = out_dir.join("libsecret_kernels.a");
    let mut ar_cmd = Command::new("ar");
    ar_cmd.arg("crus").arg(&lib_path);
    for obj in &obj_files {
        ar_cmd.arg(obj);
    }
    assert!(ar_cmd.status().unwrap().success(), "Falha ao empacotar libsecret_kernels.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=secret_kernels");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cuda");
}