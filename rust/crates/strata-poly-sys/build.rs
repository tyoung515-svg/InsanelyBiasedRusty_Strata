fn main() {
    println!("cargo:rerun-if-env-changed=STRATA_POLY_LIB_DIR");

    #[cfg(feature = "cuda-engine")]
    {
        if let Ok(dir) = std::env::var("STRATA_POLY_LIB_DIR") {
            if !dir.is_empty() {
                println!("cargo:rustc-link-search=native={dir}");
            }
        }
        if let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") {
            let base = std::path::PathBuf::from(manifest);
            for rel in [
                "../../../build/bin",
                "../../../build/bin/Release",
                "../../../build",
                "../../build/bin",
                "../../build/bin/Release",
                "../../build",
            ] {
                let candidate = base.join(rel);
                if candidate.is_dir() {
                    println!("cargo:rustc-link-search=native={}", candidate.display());
                }
            }
        }
        println!("cargo:rustc-link-lib=dylib=strata_poly_core");
    }
}
