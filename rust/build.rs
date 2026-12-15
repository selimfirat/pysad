fn main() {
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_ACCELERATE");
    let has_accelerate = std::env::var_os("CARGO_FEATURE_ACCELERATE").is_some();
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if has_accelerate && target_os == "macos" {
        println!("cargo:rustc-link-lib=framework=Accelerate");
    }
}
