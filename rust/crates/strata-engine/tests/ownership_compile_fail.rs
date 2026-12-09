use std::path::{Path, PathBuf};
use std::process::Command;

fn collect_artifacts(deps_dir: &Path, crate_prefix: &str) -> Vec<PathBuf> {
    let mut items: Vec<(bool, std::time::SystemTime, PathBuf)> = Vec::new();
    let Ok(rd) = std::fs::read_dir(deps_dir) else {
        return Vec::new();
    };
    for ent in rd.flatten() {
        let p = ent.path();
        let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if !name.starts_with(crate_prefix) {
            continue;
        }
        let is_rlib = name.ends_with(".rlib");
        let is_rmeta = name.ends_with(".rmeta");
        if !is_rlib && !is_rmeta {
            continue;
        }
        let mtime = ent
            .metadata()
            .and_then(|m| m.modified())
            .unwrap_or(std::time::UNIX_EPOCH);
        items.push((is_rlib, mtime, p));
    }
    // Prefer `.rlib` (library builds) first, then newest mtime.
    items.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    items.into_iter().map(|(_, _, p)| p).collect()
}

fn locate_deps_dir() -> PathBuf {
    let exe = std::env::current_exe().expect("current_exe");
    let dir = exe.parent().expect("exe parent");
    if dir.file_name().and_then(|s| s.to_str()) == Some("deps") {
        return dir.to_path_buf();
    }
    dir.join("deps")
}

struct CrateLibs {
    deps_dir: PathBuf,
    strata_cuda: PathBuf,
    strata_ple: PathBuf,
    strata_engine: PathBuf,
}

fn run_rustc_meta(libs: &CrateLibs, src: &Path, tag: &str) -> std::process::Output {
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
    Command::new(&rustc)
        .arg("--edition")
        .arg("2021")
        .arg("--crate-type")
        .arg("lib")
        .arg("--emit=metadata")
        .arg("-o")
        .arg(std::env::temp_dir().join(format!("strata_ui_{}_{tag}.rmeta", std::process::id())))
        .arg("-L")
        .arg(format!("dependency={}", libs.deps_dir.display()))
        .arg("--extern")
        .arg(format!("strata_cuda={}", libs.strata_cuda.display()))
        .arg("--extern")
        .arg(format!("strata_ple={}", libs.strata_ple.display()))
        .arg("--extern")
        .arg(format!("strata_engine={}", libs.strata_engine.display()))
        .arg(src)
        .output()
        .expect("failed to invoke rustc")
}

fn resolve_libs() -> CrateLibs {
    let deps_dir = locate_deps_dir();
    let cudas = collect_artifacts(&deps_dir, "libstrata_cuda-");
    let ples = collect_artifacts(&deps_dir, "libstrata_ple-");
    let engs = collect_artifacts(&deps_dir, "libstrata_engine-");
    assert!(!cudas.is_empty(), "missing libstrata_cuda in {}", deps_dir.display());
    assert!(!ples.is_empty(), "missing libstrata_ple in {}", deps_dir.display());
    assert!(!engs.is_empty(), "missing libstrata_engine in {}", deps_dir.display());

    let smoke_src = std::env::temp_dir().join(format!("strata_ui_smoke_{}.rs", std::process::id()));
    std::fs::write(
        &smoke_src,
        "pub use strata_cuda::CudaEvent;\npub use strata_ple::Shards;\npub use strata_engine::core::EngineCore;\n",
    )
    .unwrap();

    for c in &cudas {
        for p in &ples {
            for e in &engs {
                let candidate = CrateLibs {
                    deps_dir: deps_dir.clone(),
                    strata_cuda: c.clone(),
                    strata_ple: p.clone(),
                    strata_engine: e.clone(),
                };
                let out = run_rustc_meta(&candidate, &smoke_src, "smoke");
                if out.status.success() {
                    let _ = std::fs::remove_file(&smoke_src);
                    return candidate;
                }
            }
        }
    }
    let _ = std::fs::remove_file(&smoke_src);
    panic!("could not find a compatible non-test (strata_cuda, strata_ple, strata_engine) artifact tuple in {}", deps_dir.display());
}

fn assert_compile_fail(libs: &CrateLibs, ui_rel: &str, expected_substrings: &[&str]) {
    let ui_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("ui")
        .join(ui_rel);
    assert!(ui_path.exists(), "missing UI fixture {}", ui_path.display());

    let out = run_rustc_meta(libs, &ui_path, ui_rel);
    assert!(
        !out.status.success(),
        "expected `{ui_rel}` to FAIL compilation, but rustc succeeded!\nstderr:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );

    let stderr = String::from_utf8_lossy(&out.stderr);
    for needle in expected_substrings {
        assert!(
            stderr.contains(needle),
            "compile-fail `{ui_rel}` stderr did not contain `{needle}`:\n{stderr}"
        );
    }
}

#[test]
fn compile_fail_items_1_to_5() {
    let libs = resolve_libs();
    assert_compile_fail(&libs, "item1_event_as_raw_private.rs", &["as_raw", "private"]);
    assert_compile_fail(&libs, "item2_arch_not_sync.rs", &["Sync", "is not implemented"]);
    assert_compile_fail(
        &libs,
        "item3_non_send_closure_rejected.rs",
        &["Send", "Rc<Cell<usize>>"],
    );
    assert_compile_fail(
        &libs,
        "item4_forged_runtime_verified.rs",
        &["RuntimeVerified", "expected"],
    );
    assert_compile_fail(
        &libs,
        "item5_inflight_buffer_move.rs",
        &[
            "borrow of moved value: `buf`",
            "field `buf` of struct `InFlight` is private",
        ],
    );
}
