fn main() {
    use sheaf_cohomology::*;

    // Circle S¹
    let circ = circle_complex(5).unwrap();
    let sheaf = constant_sheaf(&circ);
    let cohom = SheafCohomology::compute(&sheaf).unwrap();
    println!("H⁰ = {}, H¹ = {}", cohom.h0_dimension, cohom.h1_dimension); // 1, 1
}
