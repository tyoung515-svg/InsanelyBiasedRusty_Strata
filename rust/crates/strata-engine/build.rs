use std::env;
use std::path::Path;

fn main() {
    println!("cargo:rerun-if-env-changed=STRATA_KERNELS_LIB_DIR");

    if let Ok(dir) = env::var("STRATA_KERNELS_LIB_DIR") {
        if !dir.is_empty() {
            println!("cargo:rustc-link-search=native={dir}");
        }
    } else if let Ok(manifest_dir) = env::var("CARGO_MANIFEST_DIR") {
        let crate_dir = Path::new(&manifest_dir);
        let repo_root = crate_dir.join("..").join("..").join("..");
        for cand in [
            repo_root.join("build").join("bin"),
            repo_root.join("build").join("bin").join("Release"),
            repo_root.join("build"),
            crate_dir.join("..").join("..").join("build").join("bin"),
        ] {
            if cand.exists() {
                println!("cargo:rustc-link-search=native={}", cand.display());
            }
        }
    }

    println!("cargo:rustc-link-lib=dylib=strata_kernels");
}
