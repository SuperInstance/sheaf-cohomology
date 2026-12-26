# Changelog

## 0.4.0

- `betti_numbers`, `coboundary_matrix`, `SheafCohomology::compute`, `circle_complex`,
  `eigenvalues`, `spectral_gap` and `energy` now return an error or `None`
  instead of a number for input they cannot handle.
- A missing restriction map is an error (it was read as zero). Maps that do not
  compose are an error.
- `verify_functoriality` now compares every chain of face maps.
- Removed `orientation_sheaf`: it applied the incidence signs twice, so its
  result depended on the number of edges.
- Boundary signs now respect the vertex order each face is written in.
- `image_basis` returned the wrong columns.
- Ranks use partial pivoting and a tolerance relative to the matrix.
- Eigenvalues sweep until converged.
- Licence is MIT.
