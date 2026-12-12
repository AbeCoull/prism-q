fn main() {
    println!("cargo:rerun-if-changed=../Cargo.toml");
    let manifest = std::fs::read_to_string("../Cargo.toml").expect("read root Cargo.toml");
    let version = manifest
        .lines()
        .find_map(|line| {
            let rest = line
                .trim()
                .strip_prefix("version")?
                .trim()
                .strip_prefix('=')?;
            Some(rest.trim().trim_matches('"').to_string())
        })
        .expect("root Cargo.toml version");
    println!("cargo:rustc-env=PRISM_Q_VERSION={version}");
}
