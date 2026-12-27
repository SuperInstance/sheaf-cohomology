# sheaf-cohomology

Sheaf cohomology in Rust. Local data, global constraints.

Computes H⁰ and H¹, sheaf Laplacians, spectral gaps, Betti numbers, and Euler characteristics for cellular sheaves on finite graphs and simplicial complexes.

## Quick Start

```rust
use sheaf_cohomology::*;

// Circle S¹
let circ = circle_complex(5).unwrap();
let sheaf = constant_sheaf(&circ);
let cohom = SheafCohomology::compute(&sheaf).unwrap();
println!("H⁰ = {}, H¹ = {}", cohom.h0_dimension, cohom.h1_dimension); // 1, 1
```

## What's Here

- **Cell complexes** — vertices, edges, triangles and higher simplices with boundary operators (other cell shapes are not supported)
- **Cellular sheaves** — stalks and restriction maps with functoriality checks
- **Sheaf cohomology** — H⁰, H¹ via Hodge theory (kernel of sheaf Laplacian)
- **Spectral analysis** — eigenvalues, spectral gap, harmonic sections, Dirichlet energy
- **Serialization** — serde for the data types

## Good to know

- A restriction map set with `set_restriction(face, coface, m)` has shape
  `stalk(face) × stalk(coface)`. The coboundary uses its transpose.
- A missing or wrongly shaped map, or maps that do not compose, give an error.
- Ranks are found in floating point, so nearly dependent data can be judged either way.
- Up to 2048 cells and 2048 stalk dimensions per degree.

## Install

See crates.io for the current version: `cargo add sheaf-cohomology`.

## Pre-built Spaces

```rust
use sheaf_cohomology::*;

let tri = triangle_complex();        // 2-simplex
let tet = tetrahedron_complex();     // S²
let circ = circle_complex(5).unwrap(); // S¹ with 5 vertices
```

## Run

```bash
cargo run    # Demo
cargo test
```

## Installation

```toml
[dependencies]
sheaf-cohomology = "0.4"
```

## Limitations

This is a 0.x research-grade crate: the API may change between minor versions, and it has not been independently audited. Where results are numerical, they are computed in floating point with tolerances, so validate against your own references before relying on them in production.

## Links

- API docs: https://docs.rs/sheaf-cohomology
- crates.io: https://crates.io/crates/sheaf-cohomology
- Sibling crate: [sheaf-agents](https://crates.io/crates/sheaf-agents)

## License

MIT
