use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=STRATA_KERNELS_LIB_DIR");

    if let Ok(dir) = std::env::var("STRATA_KERNELS_LIB_DIR") {
        if !dir.is_empty() {
            println!("cargo:rustc-link-search=native={dir}");
        }
    }

    if let Ok(manifest_dir) = std::env::var("CARGO_MANIFEST_DIR") {
        let repo_root = PathBuf::from(manifest_dir)
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.parent())
            .map(|p| p.to_path_buf());
        if let Some(root) = repo_root {
            for rel in ["build/bin", "build/bin/Release", "build"] {
                let candidate = root.join(rel);
                if candidate.is_dir() {
                    println!("cargo:rustc-link-search=native={}", candidate.display());
                }
            }
        }
    }

    println!("cargo:rustc-link-lib=dylib=strata_kernels");
}
