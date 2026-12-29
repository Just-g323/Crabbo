//! Puts the crab into the programs, as their icon, and a grey one for when it's off.
//! Both are drawn from `src/crab.svg`.

fn main() {
    println!("cargo:rerun-if-changed=src/crab.ico");
    println!("cargo:rerun-if-changed=src/crab-off.ico");
    #[cfg(windows)]
    {
        let mut about = winresource::WindowsResource::new();
        about.set_icon("src/crab.ico");
        about.set_icon_with_id("src/crab-off.ico", "2");
        about.set("ProductName", "Crabbo");
        about.set("FileDescription", "Crabbo");
        about.compile().expect("can't add the icon");
    }
}
