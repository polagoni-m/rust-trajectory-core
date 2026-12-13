//! Compiles the C++ reference planner for Cargo builds. Bazel links the
//! `//cpp_reference:minsnap_c_api` target instead and ignores this file.

use std::path::PathBuf;

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../cpp_reference");
    let eigen =
        std::env::var("EIGEN3_INCLUDE_DIR").unwrap_or_else(|_| "/usr/include/eigen3".into());
    for f in [
        "src/trajectory.cpp",
        "src/minsnap_c_api.cpp",
        "include/minsnap_c_api.h",
    ] {
        println!("cargo:rerun-if-changed={}", root.join(f).display());
    }
    println!(
        "cargo:rerun-if-changed={}",
        root.join("include/px4_offboard_control/trajectory.hpp")
            .display()
    );
    println!("cargo:rerun-if-env-changed=EIGEN3_INCLUDE_DIR");
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .opt_level(3)
        .define("NDEBUG", None)
        .include(root.join("include"))
        .include(eigen)
        .file(root.join("src/trajectory.cpp"))
        .file(root.join("src/minsnap_c_api.cpp"))
        .warnings(false)
        .compile("minsnap_cpp");
}
