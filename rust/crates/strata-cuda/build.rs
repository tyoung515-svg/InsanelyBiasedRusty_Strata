use std::env;
use std::path::{Path, PathBuf};

fn find_cuda_root() -> Option<PathBuf> {
    for var in ["CUDA_PATH", "CUDA_HOME"] {
        if let Ok(val) = env::var(var) {
            if !val.is_empty() {
                let p = PathBuf::from(&val);
                if p.exists() {
                    return Some(p);
                }
            }
        }
    }

    if cfg!(windows) {
        let base = Path::new(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
        if let Ok(entries) = std::fs::read_dir(base) {
            let mut versions: Vec<(Vec<u32>, PathBuf)> = entries
                .filter_map(|e| e.ok())
                .filter_map(|e| {
                    let path = e.path();
                    if !path.is_dir() {
                        return None;
                    }
                    let name = e.file_name().to_string_lossy().into_owned();
                    let stripped = name.strip_prefix('v')?;
                    let nums: Vec<u32> = stripped
                        .split('.')
                        .filter_map(|part| part.parse::<u32>().ok())
                        .collect();
                    if nums.is_empty() {
                        None
                    } else {
                        Some((nums, path))
                    }
                })
                .collect();
            versions.sort_by(|a, b| b.0.cmp(&a.0));
            if let Some((_, best)) = versions.into_iter().next() {
                return Some(best);
            }
        }
    } else {
        for candidate in ["/usr/local/cuda", "/opt/cuda"] {
            let p = PathBuf::from(candidate);
            if p.exists() {
                return Some(p);
            }
        }
    }

    None
}

fn main() {
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=STRATA_KERNELS_LIB_DIR");

    let cuda_root = find_cuda_root().unwrap_or_else(|| {
        panic!(
            "Could not locate CUDA Toolkit. Set CUDA_PATH (e.g. C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v13.2)."
        )
    });

    let lib_dir = if cfg!(windows) {
        cuda_root.join("lib").join("x64")
    } else {
        let lib64 = cuda_root.join("lib64");
        if lib64.exists() {
            lib64
        } else {
            cuda_root.join("lib")
        }
    };

    if !lib_dir.exists() {
        panic!(
            "CUDA library directory does not exist: {}",
            lib_dir.display()
        );
    }

    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cuda");
    println!("cargo:rustc-link-lib=dylib=cublas");

    if let Ok(dir) = env::var("STRATA_KERNELS_LIB_DIR") {
        if !dir.is_empty() {
            println!("cargo:rustc-link-search=native={dir}");
        }
    } else if let Ok(manifest_dir) = env::var("CARGO_MANIFEST_DIR") {
        let repo_root = Path::new(&manifest_dir).join("..").join("..").join("..");
        for rel in ["build/bin", "build/bin/Release", "build"] {
            let cand = repo_root.join(rel);
            if cand.exists() {
                println!("cargo:rustc-link-search=native={}", cand.display());
            }
        }
    }

    if env::var_os("CARGO_FEATURE_KERNELS_DLL").is_some() {
        println!("cargo:rustc-link-lib=dylib=strata_kernels");
    }
}
