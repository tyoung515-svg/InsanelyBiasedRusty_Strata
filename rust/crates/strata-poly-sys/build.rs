fn main() {
    println!("cargo:rerun-if-env-changed=STRATA_POLY_LIB_DIR");

    #[cfg(feature = "cuda-engine")]
    {
        if let Ok(dir) = std::env::var("STRATA_POLY_LIB_DIR") {
            if !dir.is_empty() {
                println!("cargo:rustc-link-search=native={dir}");
            }
        }
        println!("cargo:rustc-link-lib=static=strata_poly_core");
    }
}
