//! Cellular sheaves on finite simplicial complexes, and graphs, with real stalks.
//!
//! A restriction map set with `set_restriction(face, coface, m)` has shape
//! `stalk(face) x stalk(coface)`; the coboundary uses its transpose, which
//! takes data on the face to the coface. Ranks are found in floating point
//! with a tolerance relative to the largest entry, so nearly dependent data
//! can be judged either way.
#![deny(unsafe_code)]
#![allow(clippy::needless_range_loop)]

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::HashMap;

/// Helper: serialize HashMap<(usize,usize), T> as Vec<([usize,usize], T)> for JSON.
fn serialize_pair_map<T: Serialize, S: Serializer>(
    map: &HashMap<(usize, usize), T>,
    s: S,
) -> Result<S::Ok, S::Error> {
    let v: Vec<([usize; 2], &T)> = map.iter().map(|(&(a, b), v)| ([a, b], v)).collect();
    v.serialize(s)
}

fn deserialize_pair_map<'de, T: Deserialize<'de>, D: Deserializer<'de>>(
    d: D,
) -> Result<HashMap<(usize, usize), T>, D::Error> {
    let v: Vec<([usize; 2], T)> = Vec::deserialize(d)?;
    Ok(v.into_iter().map(|([a, b], v)| ((a, b), v)).collect())
}

/// Most cells in a complex, and most stalk dimensions per degree, that are computed.
pub const MAX_SIZE: usize = 2048;
/// Most entries (rows times columns) a matrix may have when it is read from text.
const MAX_ENTRIES: usize = 1 << 24;

/// Why something could not be computed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SheafError(pub String);

impl std::fmt::Display for SheafError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SheafError {}

fn fail<T>(msg: impl Into<String>) -> Result<T, SheafError> {
    Err(SheafError(msg.into()))
}

/// Reduced row echelon form with partial pivoting; returns the pivot columns.
fn rref(rows: &[Vec<f64>], ncols: usize) -> (Vec<usize>, Vec<Vec<f64>>) {
    let mut m = rows.to_vec();
    let largest = m.iter().flatten().fold(0.0f64, |a, v| a.max(v.abs()));
    let tol = largest * (m.len().max(ncols) as f64) * 1e-13;
    let mut pivots = Vec::new();
    for col in 0..ncols {
        let rank = pivots.len();
        let Some(best) =
            (rank..m.len()).max_by(|&a, &b| m[a][col].abs().total_cmp(&m[b][col].abs()))
        else {
            break;
        };
        if m[best][col].abs() <= tol {
            continue;
        }
        m.swap(rank, best);
        let scale = m[rank][col];
        for v in &mut m[rank] {
            *v /= scale;
        }
        let pivot = m[rank].clone();
        for (r, row) in m.iter_mut().enumerate() {
            let factor = row[col];
            if r != rank && factor != 0.0 {
                for (v, p) in row.iter_mut().zip(&pivot).skip(col) {
                    *v -= factor * p;
                }
            }
        }
        pivots.push(col);
    }
    (pivots, m)
}

fn kernel(rows: &[Vec<f64>], ncols: usize) -> Vec<Vec<f64>> {
    let (pivots, m) = rref(rows, ncols);
    (0..ncols)
        .filter(|j| !pivots.contains(j))
        .map(|free| {
            let mut v = vec![0.0; ncols];
            v[free] = 1.0;
            for (row, &p) in pivots.iter().enumerate() {
                v[p] = -m[row][free];
            }
            v
        })
        .collect()
}

fn size_ok(rows: usize, cols: usize) -> bool {
    rows <= MAX_ENTRIES
        && cols <= MAX_ENTRIES
        && rows.checked_mul(cols).is_some_and(|n| n <= MAX_ENTRIES)
}

#[derive(serde::Deserialize)]
struct RawSparse {
    rows: usize,
    cols: usize,
    #[serde(deserialize_with = "deserialize_pair_map")]
    entries: HashMap<(usize, usize), f64>,
}

impl TryFrom<RawSparse> for SparseMatrix {
    type Error = SheafError;
    fn try_from(r: RawSparse) -> Result<Self, SheafError> {
        if !size_ok(r.rows, r.cols) || r.entries.keys().any(|&(i, j)| i >= r.rows || j >= r.cols) {
            return fail("sparse matrix is too large or has an entry outside its shape");
        }
        Ok(SparseMatrix {
            rows: r.rows,
            cols: r.cols,
            entries: r.entries,
        })
    }
}

#[derive(serde::Deserialize)]
struct RawDense {
    rows: usize,
    cols: usize,
    data: Vec<Vec<f64>>,
}

impl TryFrom<RawDense> for DenseMatrix {
    type Error = SheafError;
    fn try_from(r: RawDense) -> Result<Self, SheafError> {
        let m = DenseMatrix {
            rows: r.rows,
            cols: r.cols,
            data: r.data,
        };
        if !size_ok(m.rows, m.cols) || !m.is_well_shaped() {
            return fail("matrix data does not match its shape, or it is too large");
        }
        Ok(m)
    }
}

/// A cell in a cell complex.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Cell {
    pub id: usize,
    pub dimension: usize,
    pub vertices: Vec<usize>,
    pub faces: Vec<usize>,
    pub cofaces: Vec<usize>,
}

impl Cell {
    pub fn new(id: usize, dimension: usize, vertices: Vec<usize>) -> Self {
        Self {
            id,
            dimension,
            vertices,
            faces: Vec::new(),
            cofaces: Vec::new(),
        }
    }
}

/// Sparse matrix stored as HashMap<(row, col), value>.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "RawSparse")]
pub struct SparseMatrix {
    pub rows: usize,
    pub cols: usize,
    #[serde(serialize_with = "serialize_pair_map")]
    pub entries: HashMap<(usize, usize), f64>,
}

impl SparseMatrix {
    pub fn new(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            entries: HashMap::new(),
        }
    }

    pub fn identity(n: usize) -> Self {
        let mut m = Self::new(n, n);
        for i in 0..n {
            m.entries.insert((i, i), 1.0);
        }
        m
    }

    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self::new(rows, cols)
    }

    pub fn get(&self, i: usize, j: usize) -> f64 {
        *self.entries.get(&(i, j)).unwrap_or(&0.0)
    }

    pub fn set(&mut self, i: usize, j: usize, v: f64) {
        if v != 0.0 {
            self.entries.insert((i, j), v);
        } else {
            self.entries.remove(&(i, j));
        }
    }

    pub fn multiply_vec(&self, v: &[f64]) -> Vec<f64> {
        assert_eq!(
            v.len(),
            self.cols,
            "Vector length must match matrix columns"
        );
        let mut result = vec![0.0; self.rows];
        for (&(i, j), &val) in &self.entries {
            result[i] += val * v[j];
        }
        result
    }

    pub fn transpose(&self) -> SparseMatrix {
        let mut t = SparseMatrix::new(self.cols, self.rows);
        for (&(i, j), &val) in &self.entries {
            t.entries.insert((j, i), val);
        }
        t
    }

    pub fn add(&self, other: &SparseMatrix) -> SparseMatrix {
        assert_eq!(self.rows, other.rows);
        assert_eq!(self.cols, other.cols);
        let mut result = self.clone();
        for (&(i, j), &val) in &other.entries {
            let cur = result.get(i, j);
            result.set(i, j, cur + val);
        }
        result
    }

    /// Multiply two sparse matrices.
    pub fn multiply(&self, other: &SparseMatrix) -> SparseMatrix {
        assert_eq!(self.cols, other.rows);
        let mut by_row: HashMap<usize, Vec<(usize, f64)>> = HashMap::new();
        for (&(k, j), &b) in &other.entries {
            by_row.entry(k).or_default().push((j, b));
        }
        let mut sums: HashMap<(usize, usize), f64> = HashMap::new();
        for (&(i, k), &a) in &self.entries {
            for &(j, b) in by_row.get(&k).into_iter().flatten() {
                *sums.entry((i, j)).or_insert(0.0) += a * b;
            }
        }
        sums.retain(|_, v| *v != 0.0);
        SparseMatrix {
            rows: self.rows,
            cols: other.cols,
            entries: sums,
        }
    }

    /// Rank by Gaussian elimination on a dense copy.
    pub fn rank(&self) -> usize {
        rref(&self.to_dense().data, self.cols).0.len()
    }

    pub fn nullity(&self) -> usize {
        self.cols.saturating_sub(self.rank())
    }

    /// Basis for the null space.
    pub fn kernel_basis(&self) -> Vec<Vec<f64>> {
        kernel(&self.to_dense().data, self.cols)
    }

    /// Convert to DenseMatrix.
    pub fn to_dense(&self) -> DenseMatrix {
        DenseMatrix::from_sparse(self)
    }
}

/// Dense matrix for stalk and restriction map computations.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "RawDense")]
pub struct DenseMatrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<Vec<f64>>,
}

impl DenseMatrix {
    pub fn new(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![vec![0.0; cols]; rows],
        }
    }

    pub fn identity(n: usize) -> Self {
        let mut m = Self::new(n, n);
        for i in 0..n {
            m.data[i][i] = 1.0;
        }
        m
    }

    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self::new(rows, cols)
    }

    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Self {
        assert_eq!(data.len(), rows * cols);
        let mut m = Self::new(rows, cols);
        for i in 0..rows {
            for j in 0..cols {
                m.data[i][j] = data[i * cols + j];
            }
        }
        m
    }

    pub fn from_sparse(s: &SparseMatrix) -> Self {
        let mut m = Self::new(s.rows, s.cols);
        for (&(i, j), &v) in &s.entries {
            m.data[i][j] = v;
        }
        m
    }

    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.data[i][j]
    }

    pub fn set(&mut self, i: usize, j: usize, v: f64) {
        self.data[i][j] = v;
    }

    pub fn multiply(&self, other: &DenseMatrix) -> DenseMatrix {
        assert_eq!(self.cols, other.rows);
        let mut result = DenseMatrix::new(self.rows, other.cols);
        for i in 0..self.rows {
            for j in 0..other.cols {
                let mut sum = 0.0;
                for k in 0..self.cols {
                    sum += self.data[i][k] * other.data[k][j];
                }
                result.data[i][j] = sum;
            }
        }
        result
    }

    pub fn multiply_vec(&self, v: &[f64]) -> Vec<f64> {
        assert_eq!(v.len(), self.cols);
        let mut result = vec![0.0; self.rows];
        for i in 0..self.rows {
            for j in 0..self.cols {
                result[i] += self.data[i][j] * v[j];
            }
        }
        result
    }

    pub fn transpose(&self) -> DenseMatrix {
        let mut t = DenseMatrix::new(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                t.data[j][i] = self.data[i][j];
            }
        }
        t
    }

    pub fn add(&self, other: &DenseMatrix) -> DenseMatrix {
        assert_eq!(self.rows, other.rows);
        assert_eq!(self.cols, other.cols);
        let mut r = DenseMatrix::new(self.rows, self.cols);
        for i in 0..self.rows {
            for j in 0..self.cols {
                r.data[i][j] = self.data[i][j] + other.data[i][j];
            }
        }
        r
    }

    pub fn scale(&self, s: f64) -> DenseMatrix {
        let mut r = DenseMatrix::new(self.rows, self.cols);
        for i in 0..self.rows {
            for j in 0..self.cols {
                r.data[i][j] = self.data[i][j] * s;
            }
        }
        r
    }

    fn is_well_shaped(&self) -> bool {
        self.data.len() == self.rows && self.data.iter().all(|r| r.len() == self.cols)
    }

    pub fn rank(&self) -> usize {
        rref(&self.data, self.cols).0.len()
    }

    pub fn nullity(&self) -> usize {
        self.cols.saturating_sub(self.rank())
    }

    pub fn kernel_basis(&self) -> Vec<Vec<f64>> {
        kernel(&self.data, self.cols)
    }

    /// Columns of this matrix that form a basis of its column space.
    pub fn image_basis(&self) -> Vec<Vec<f64>> {
        rref(&self.data, self.cols)
            .0
            .into_iter()
            .map(|col| self.data.iter().map(|row| row[col]).collect())
            .collect()
    }

    /// Check if matrix is approximately zero.
    pub fn is_zero(&self, tol: f64) -> bool {
        self.data
            .iter()
            .all(|row| row.iter().all(|&v| v.abs() < tol))
    }

    /// Check approximate equality.
    pub fn approx_eq(&self, other: &DenseMatrix, tol: f64) -> bool {
        if self.rows != other.rows || self.cols != other.cols {
            return false;
        }
        for i in 0..self.rows {
            for j in 0..self.cols {
                if (self.data[i][j] - other.data[i][j]).abs() > tol {
                    return false;
                }
            }
        }
        true
    }

    /// Column-vector version of data (for embedding in larger matrices).
    pub fn as_columns(&self) -> Vec<Vec<f64>> {
        let mut cols = Vec::new();
        for j in 0..self.cols {
            let mut c = vec![0.0; self.rows];
            for i in 0..self.rows {
                c[i] = self.data[i][j];
            }
            cols.push(c);
        }
        cols
    }
}

/// A cell complex — the underlying topological space.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CellComplex {
    pub cells: Vec<Cell>,
    pub dimension: usize,
}

impl Default for CellComplex {
    fn default() -> Self {
        Self::new()
    }
}

impl CellComplex {
    pub fn new() -> Self {
        Self {
            cells: Vec::new(),
            dimension: 0,
        }
    }

    /// Check that this is a simplicial complex (a graph is one): one label per
    /// vertex, and each k-cell has k+1 vertices and the k+1 faces that leave one
    /// of them out. Other cell shapes are not supported.
    pub fn validate(&self) -> Result<(), SheafError> {
        if self.cells.len() > MAX_SIZE {
            return fail(format!("more than {MAX_SIZE} cells"));
        }
        let mut by_id: HashMap<usize, &Cell> = HashMap::new();
        for c in &self.cells {
            if by_id.insert(c.id, c).is_some() {
                return fail(format!("cell id {} is used twice", c.id));
            }
        }
        let mut labels = std::collections::HashSet::new();
        let mut top = 0;
        for c in &self.cells {
            let distinct: std::collections::HashSet<_> = c.vertices.iter().collect();
            let size = c.dimension.checked_add(1);
            if Some(c.vertices.len()) != size || distinct.len() != c.vertices.len() {
                return fail(format!("cell {} needs dimension+1 distinct vertices", c.id));
            }
            top = top.max(c.dimension);
            if c.dimension == 0 {
                if !c.faces.is_empty() || !labels.insert(c.vertices[0]) {
                    return fail(format!("vertex {} has faces or a repeated label", c.id));
                }
                continue;
            }
            if c.faces.len() != c.vertices.len() {
                return fail(format!("cell {} needs dimension+1 faces", c.id));
            }
            let mut left_out = std::collections::HashSet::new();
            for f in &c.faces {
                let ok = by_id.get(f).filter(|face| {
                    face.dimension + 1 == c.dimension
                        && face.vertices.len() == c.dimension
                        && face.vertices.iter().all(|v| distinct.contains(v))
                });
                let Some(face) = ok else {
                    return fail(format!("cell {}: {f} is not one of its faces", c.id));
                };
                if let Some(v) = c.vertices.iter().find(|v| !face.vertices.contains(v)) {
                    left_out.insert(*v);
                }
            }
            if left_out.len() != c.vertices.len() {
                return fail(format!("cell {} lists a face twice", c.id));
            }
        }
        if top != self.dimension {
            return fail("dimension does not match the cells");
        }
        Ok(())
    }

    pub fn add_cell(
        &mut self,
        id: usize,
        dimension: usize,
        vertices: Vec<usize>,
        faces: Vec<usize>,
    ) {
        let mut cell = Cell::new(id, dimension, vertices);
        cell.faces = faces;
        // Register cofaces
        for &face_id in &cell.faces {
            if let Some(fc) = self.cells.iter_mut().find(|c| c.id == face_id) {
                fc.cofaces.push(id);
            }
        }
        self.cells.push(cell);
        self.dimension = self.dimension.max(dimension);
    }

    pub fn cell(&self, id: usize) -> Option<&Cell> {
        self.cells.iter().find(|c| c.id == id)
    }

    pub fn cell_mut(&mut self, id: usize) -> Option<&mut Cell> {
        self.cells.iter_mut().find(|c| c.id == id)
    }

    pub fn cells_of_dimension(&self, k: usize) -> Vec<&Cell> {
        self.cells.iter().filter(|c| c.dimension == k).collect()
    }

    /// Number of cells of dimension k.
    pub fn num_cells(&self, k: usize) -> usize {
        self.cells.iter().filter(|c| c.dimension == k).count()
    }

    /// Boundary matrix ∂ₖ: Cₖ → Cₖ₋₁
    /// Maps k-cells to (k-1)-cells. Sign determined by incidence.
    pub fn boundary_matrix(&self, k: usize) -> SparseMatrix {
        if k == 0 {
            return SparseMatrix::new(0, self.num_cells(0));
        }
        if k > self.cells.len() {
            return SparseMatrix::new(0, 0);
        }
        let k_cells: Vec<&Cell> = self.cells_of_dimension(k).into_iter().collect();
        let km1_cells: Vec<&Cell> = self.cells_of_dimension(k - 1).into_iter().collect();
        let ncols = k_cells.len();
        let nrows = km1_cells.len();
        let mut mat = SparseMatrix::new(nrows, ncols);

        // Build index maps: cell_id -> position in the filtered list
        let km1_idx: HashMap<usize, usize> = km1_cells
            .iter()
            .enumerate()
            .map(|(i, c)| (c.id, i))
            .collect();

        for (col, cell) in k_cells.iter().enumerate() {
            for &face_id in &cell.faces {
                if let Some(&row) = km1_idx.get(&face_id) {
                    // Determine sign: use vertex ordering to determine orientation
                    let sign = self.incidence_sign(cell, face_id);
                    mat.set(row, col, sign);
                }
            }
        }
        mat
    }

    /// Coboundary matrix δₖ = ∂ₖ₊₁ᵀ: Cᵏ → Cᵏ⁺¹
    pub fn coboundary_matrix(&self, k: usize) -> SparseMatrix {
        self.boundary_matrix(k.saturating_add(1)).transpose()
    }

    /// Determine the incidence sign of face_id in cell.
    fn incidence_sign(&self, cell: &Cell, face_id: usize) -> f64 {
        // For simplices: sign is (-1)^i where i is the position of the omitted vertex
        // For a k-cell with vertices [v0,...,vk] and a face missing vertex vi, sign = (-1)^i
        let face = match self.cell(face_id) {
            Some(f) => f,
            None => return 1.0,
        };

        // Find which vertex of cell is missing from face
        let missing: Vec<usize> = cell
            .vertices
            .iter()
            .filter(|v| !face.vertices.contains(v))
            .copied()
            .collect();

        if missing.len() != 1 {
            return 1.0;
        }
        let Some(idx) = cell.vertices.iter().position(|&v| v == missing[0]) else {
            return 1.0;
        };
        let mut sign = if idx % 2 == 0 { 1.0 } else { -1.0 };
        // The face may list its vertices in another order than the cell does:
        // each pair that is out of order flips the sign.
        let places: Vec<Option<usize>> = face
            .vertices
            .iter()
            .map(|v| cell.vertices.iter().position(|w| w == v))
            .collect();
        for (i, a) in places.iter().enumerate() {
            for b in &places[i + 1..] {
                if a > b {
                    sign = -sign;
                }
            }
        }
        sign
    }

    /// Betti numbers over the reals: βₖ = dim ker(∂ₖ) - rank(∂ₖ₊₁).
    pub fn betti_numbers(&self) -> Result<Vec<usize>, SheafError> {
        self.validate()?;
        let mut betti = Vec::new();
        for k in 0..=self.dimension {
            let b_k = self.boundary_matrix(k);
            let b_k1 = self.boundary_matrix(k + 1);
            let ker = b_k.nullity();
            let im = b_k1.rank();
            betti.push(ker.saturating_sub(im));
        }
        Ok(betti)
    }

    /// Euler characteristic: χ = Σ(-1)^k * |Cₖ|
    pub fn euler_characteristic(&self) -> i32 {
        self.cells
            .iter()
            .map(|c| if c.dimension % 2 == 0 { 1 } else { -1 })
            .sum()
    }

    /// Check connectivity: a complex is connected if its 1-skeleton graph is connected.
    pub fn is_connected(&self) -> bool {
        let vertices: Vec<&Cell> = self.cells_of_dimension(0).into_iter().collect();
        if vertices.is_empty() {
            return true;
        }
        let n = vertices.len();
        if n == 1 {
            return true;
        }
        let mut reached = std::collections::HashSet::from([vertices[0].id]);
        let mut grew = true;
        while grew {
            grew = false;
            for edge in self.cells.iter().filter(|c| c.dimension == 1) {
                if edge.faces.iter().any(|f| reached.contains(f)) {
                    for &f in &edge.faces {
                        grew |= reached.insert(f);
                    }
                }
            }
        }
        vertices.iter().all(|v| reached.contains(&v.id))
    }
}

/// A cellular sheaf on a cell complex.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CellularSheaf {
    pub complex: CellComplex,
    /// cell_id -> dimension of stalk F(σ)
    pub stalks: HashMap<usize, usize>,
    /// (σ, τ) -> restriction map F(σ⪯τ): F(τ) → F(σ)
    #[serde(
        serialize_with = "serialize_pair_map",
        deserialize_with = "deserialize_pair_map"
    )]
    pub restriction_maps: HashMap<(usize, usize), DenseMatrix>,
}

impl CellularSheaf {
    pub fn new(complex: CellComplex) -> Self {
        Self {
            complex,
            stalks: HashMap::new(),
            restriction_maps: HashMap::new(),
        }
    }

    /// Set the stalk dimension for a cell.
    pub fn set_stalk(&mut self, cell_id: usize, dim: usize) {
        self.stalks.insert(cell_id, dim);
    }

    /// Set the restriction map F(σ⪯τ): F(τ) → F(σ) for face relation σ⪯τ.
    pub fn set_restriction(&mut self, sigma: usize, tau: usize, map: DenseMatrix) {
        self.restriction_maps.insert((sigma, tau), map);
    }

    /// Dimension of stalk at cell.
    pub fn stalk_dimension(&self, cell_id: usize) -> usize {
        *self.stalks.get(&cell_id).unwrap_or(&0)
    }

    /// Total stalk dimension for all k-cells.
    pub fn total_stalk_dimension(&self, k: usize) -> usize {
        self.complex
            .cells_of_dimension(k)
            .iter()
            .map(|c| self.stalk_dimension(c.id))
            .sum()
    }

    /// Check the complex, that each cell has a stalk, that each face of each cell
    /// has a finite restriction map of the right shape, and that no map is set
    /// between cells that are not face and coface.
    pub fn validate(&self) -> Result<(), SheafError> {
        self.complex.validate()?;
        let mut per_degree: HashMap<usize, usize> = HashMap::new();
        let mut by_id: HashMap<usize, &Cell> = HashMap::new();
        for c in &self.complex.cells {
            by_id.insert(c.id, c);
            let Some(&d) = self.stalks.get(&c.id) else {
                return fail(format!("cell {} has no stalk", c.id));
            };
            let total = per_degree.entry(c.dimension).or_insert(0);
            *total = total.saturating_add(d);
            if *total > MAX_SIZE {
                return fail(format!(
                    "stalk dimensions of one degree add up past {MAX_SIZE}"
                ));
            }
            for &f in &c.faces {
                // A map to or from a zero stalk has no entries and may be left out.
                if d != 0
                    && self.stalk_dimension(f) != 0
                    && !self.restriction_maps.contains_key(&(f, c.id))
                {
                    return fail(format!("no restriction map from face {f} to cell {}", c.id));
                }
            }
        }
        for (&(a, b), m) in &self.restriction_maps {
            let (Some(face), Some(coface)) = (by_id.get(&a), by_id.get(&b)) else {
                return fail(format!("restriction map ({a}, {b}) names an unknown cell"));
            };
            if a != b
                && (face.dimension >= coface.dimension
                    || face.vertices.iter().any(|v| !coface.vertices.contains(v)))
            {
                return fail(format!(
                    "restriction map ({a}, {b}): {a} is not a face of {b}"
                ));
            }
            if (m.rows, m.cols) != (self.stalk_dimension(a), self.stalk_dimension(b))
                || !m.is_well_shaped()
                || m.data.iter().flatten().any(|v| !v.is_finite())
            {
                return fail(format!(
                    "restriction map ({a}, {b}) has a wrong shape or value"
                ));
            }
        }
        Ok(())
    }

    /// Verify functoriality: maps from a cell to itself are the identity, and every
    /// chain of face maps between two cells (and a directly set map) agree.
    /// False also when the sheaf does not pass [`CellularSheaf::validate`].
    pub fn verify_functoriality(&self) -> bool {
        if self.validate().is_err() {
            return false;
        }
        let close = |a: &DenseMatrix, b: &DenseMatrix| {
            let size = a.data.iter().flatten().fold(1.0f64, |m, v| m.max(v.abs()));
            a.approx_eq(b, 1e-10 * size)
        };
        let mut cells: Vec<&Cell> = self.complex.cells.iter().collect();
        cells.sort_by_key(|c| c.dimension);
        // maps[t] holds, for each proper face s of t, the composite F(s, t).
        let mut maps: HashMap<usize, HashMap<usize, DenseMatrix>> = HashMap::new();
        for t in cells {
            if let Some(m) = self.restriction_maps.get(&(t.id, t.id)) {
                if !close(m, &DenseMatrix::identity(self.stalk_dimension(t.id))) {
                    return false;
                }
            }
            let mut here: HashMap<usize, DenseMatrix> = HashMap::new();
            for &f in &t.faces {
                let (rows, cols) = (self.stalk_dimension(f), self.stalk_dimension(t.id));
                let zero = || DenseMatrix::new(rows, cols);
                let map = self.restriction_maps.get(&(f, t.id)).cloned();
                here.insert(f, map.unwrap_or_else(zero));
            }
            for &f in &t.faces {
                for (&s, to_f) in maps.get(&f).into_iter().flatten() {
                    let through = to_f.multiply(&here[&f]);
                    match here.get(&s) {
                        Some(seen) if !close(seen, &through) => return false,
                        Some(_) => {}
                        None => {
                            here.insert(s, through);
                        }
                    }
                }
            }
            for (&s, composite) in &here {
                if let Some(direct) = self.restriction_maps.get(&(s, t.id)) {
                    if !close(direct, composite) {
                        return false;
                    }
                }
            }
            maps.insert(t.id, here);
        }
        true
    }

    /// Build the sheaf coboundary operator matrix δₖᶠ: Cᵏ(F) → Cᵏ⁺¹(F)
    /// Cᵏ(F) = ⊕ F(σ) for σ in k-cells
    /// For a (k+1)-cell τ and its face σ, the block is the restriction F(σ⪯τ)
    pub fn coboundary_matrix(&self, k: usize) -> Result<SparseMatrix, SheafError> {
        self.validate()?;
        let k_cells: Vec<&Cell> = self.complex.cells_of_dimension(k);
        let k1_cells: Vec<&Cell> = self.complex.cells_of_dimension(k.saturating_add(1));

        // Compute offsets into C^k
        let mut offsets_k: HashMap<usize, usize> = HashMap::new();
        let mut off = 0;
        for c in &k_cells {
            offsets_k.insert(c.id, off);
            off += self.stalk_dimension(c.id);
        }
        let total_k = off;

        let mut offsets_k1: HashMap<usize, usize> = HashMap::new();
        off = 0;
        for c in &k1_cells {
            offsets_k1.insert(c.id, off);
            off += self.stalk_dimension(c.id);
        }
        let total_k1 = off;

        let mut mat = SparseMatrix::new(total_k1, total_k);

        for tau in &k1_cells {
            let tau_offset = offsets_k1[&tau.id];
            for &sigma_id in &tau.faces {
                let sigma_offset = offsets_k[&sigma_id];
                let sign = self.complex.incidence_sign(tau, sigma_id);
                // The stored map is stalk(sigma) x stalk(tau); the block is its transpose.
                let Some(rmap) = self.restriction_maps.get(&(sigma_id, tau.id)) else {
                    continue;
                };
                for (j, row) in rmap.data.iter().enumerate() {
                    for (i, &v) in row.iter().enumerate() {
                        mat.set(tau_offset + i, sigma_offset + j, sign * v);
                    }
                }
            }
        }
        Ok(mat)
    }
}

/// Coboundary operator for a sheaf.
#[derive(Debug, Clone)]
pub struct CoboundaryOperator<'a> {
    sheaf: &'a CellularSheaf,
    degree: usize,
}

impl<'a> CoboundaryOperator<'a> {
    pub fn new(sheaf: &'a CellularSheaf, degree: usize) -> Self {
        Self { sheaf, degree }
    }

    pub fn matrix(&self) -> Result<SparseMatrix, SheafError> {
        self.sheaf.coboundary_matrix(self.degree)
    }
}

/// The sheaf Laplacian — the spectral object.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SheafLaplacian {
    pub matrix: DenseMatrix,
    pub dimension: usize,
}

impl SheafLaplacian {
    pub fn new(matrix: DenseMatrix) -> Self {
        let dim = matrix.rows;
        Self {
            matrix,
            dimension: dim,
        }
    }

    /// Eigenvalues of a symmetric matrix, ascending, by cyclic Jacobi rotations.
    /// An error if the matrix is not finite and symmetric, is larger than
    /// [`MAX_SIZE`], or the sweeps do not converge.
    pub fn eigenvalues(&self) -> Result<Vec<f64>, SheafError> {
        let m = &self.matrix;
        let n = m.rows;
        if n > MAX_SIZE || m.cols != n || !m.is_well_shaped() {
            return fail("matrix is not square, or is too large");
        }
        let mut a = m.data.clone();
        if a.iter().flatten().any(|v| !v.is_finite()) {
            return fail("matrix has a value that is not finite");
        }
        let largest = a.iter().flatten().fold(0.0f64, |x, v| x.max(v.abs()));
        let asym = (0..n).any(|i| (0..i).any(|j| (a[i][j] - a[j][i]).abs() > 1e-9 * largest));
        if asym {
            return fail("matrix is not symmetric");
        }
        let tol = largest * 1e-13;
        for _sweep in 0..100 {
            let mut rotated = false;
            for p in 0..n {
                for q in p + 1..n {
                    if a[p][q].abs() <= tol {
                        continue;
                    }
                    rotated = true;
                    let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                    let t = theta.signum() / (theta.abs() + theta.hypot(1.0));
                    let c = 1.0 / t.hypot(1.0);
                    let s = t * c;
                    for row in a.iter_mut() {
                        let (x, y) = (row[p], row[q]);
                        row[p] = c * x - s * y;
                        row[q] = s * x + c * y;
                    }
                    for k in 0..n {
                        let (x, y) = (a[p][k], a[q][k]);
                        a[p][k] = c * x - s * y;
                        a[q][k] = s * x + c * y;
                    }
                }
            }
            if !rotated {
                let mut values: Vec<f64> = (0..n).map(|i| a[i][i]).collect();
                values.sort_by(f64::total_cmp);
                return Ok(values);
            }
        }
        fail("eigenvalue sweeps did not converge")
    }

    /// Smallest eigenvalue above zero (relative to the largest), or `None`.
    pub fn spectral_gap(&self) -> Result<Option<f64>, SheafError> {
        let values = self.eigenvalues()?;
        let largest = values.iter().fold(0.0f64, |x, v| x.max(v.abs()));
        Ok(values.into_iter().find(|&e| e > 1e-10 * largest))
    }

    /// Check if v is harmonic: Lv = 0. False if the length is wrong.
    pub fn is_harmonic(&self, v: &[f64]) -> bool {
        v.len() == self.matrix.cols && self.matrix.multiply_vec(v).iter().all(|&x| x.abs() < 1e-10)
    }

    /// Basis for harmonic space = kernel of Laplacian.
    pub fn harmonic_space(&self) -> Vec<Vec<f64>> {
        self.matrix.kernel_basis()
    }

    /// Energy: v^T L v.
    pub fn energy(&self, v: &[f64]) -> Option<f64> {
        if v.len() != self.matrix.cols || v.len() != self.matrix.rows {
            return None;
        }
        let lv = self.matrix.multiply_vec(v);
        Some(v.iter().zip(lv.iter()).map(|(&a, &b)| a * b).sum())
    }
}

/// Computed sheaf cohomology.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SheafCohomology {
    pub h0_dimension: usize,
    pub h1_dimension: usize,
    pub betti: Vec<usize>,
    h0_basis: Vec<Vec<f64>>,
    laplacian_0_matrix: DenseMatrix,
    laplacian_1_matrix: DenseMatrix,
}

impl SheafCohomology {
    /// Compute sheaf cohomology from a cellular sheaf.
    /// An error if the sheaf does not pass [`CellularSheaf::validate`] or
    /// [`CellularSheaf::verify_functoriality`].
    pub fn compute(sheaf: &CellularSheaf) -> Result<Self, SheafError> {
        sheaf.validate()?;
        if !sheaf.verify_functoriality() {
            return fail("restriction maps do not compose, so there is no cochain complex");
        }
        let betti = sheaf.complex.betti_numbers()?;
        let d0 = sheaf.coboundary_matrix(0)?;
        let d1 = sheaf.coboundary_matrix(1)?;
        let d0_t = d0.transpose();

        let l0 = d0_t.multiply(&d0).to_dense();
        let l1 = d1
            .transpose()
            .multiply(&d1)
            .add(&d0.multiply(&d0_t))
            .to_dense();

        // Counted from ranks of the coboundaries, not from the Laplacians,
        // which square the condition number.
        let h0_basis = d0.kernel_basis();
        let h0_dimension = h0_basis.len();
        let h1_dimension = d0.rows - d0.rank() - d1.rank().min(d0.rows - d0.rank());

        Ok(SheafCohomology {
            h0_dimension,
            h1_dimension,
            betti,
            h0_basis,
            laplacian_0_matrix: l0,
            laplacian_1_matrix: l1,
        })
    }

    /// Basis for H⁰ (global sections).
    pub fn global_sections(&self) -> Vec<Vec<f64>> {
        self.h0_basis.clone()
    }

    /// L₀ = δ₀ᵀδ₀ (sheaf Laplacian on 0-cochains).
    pub fn laplacian_0(&self) -> DenseMatrix {
        self.laplacian_0_matrix.clone()
    }

    /// L₁ = δ₁ᵀδ₁ + δ₀δ₀ᵀ (sheaf Laplacian on 1-cochains).
    pub fn laplacian_1(&self) -> DenseMatrix {
        self.laplacian_1_matrix.clone()
    }

    /// Get the sheaf Laplacian object for degree 0.
    pub fn sheaf_laplacian_0(&self) -> SheafLaplacian {
        SheafLaplacian::new(self.laplacian_0_matrix.clone())
    }

    /// Get the sheaf Laplacian object for degree 1.
    pub fn sheaf_laplacian_1(&self) -> SheafLaplacian {
        SheafLaplacian::new(self.laplacian_1_matrix.clone())
    }
}

// ===================== Concrete Examples =====================

/// Build a triangle complex (3 vertices, 3 edges, 1 triangle = 2-simplex).
pub fn triangle_complex() -> CellComplex {
    let mut cx = CellComplex::new();
    // Vertices: 0, 1, 2
    cx.add_cell(0, 0, vec![0], vec![]);
    cx.add_cell(1, 0, vec![1], vec![]);
    cx.add_cell(2, 0, vec![2], vec![]);
    // Edges: 3=(0,1), 4=(1,2), 5=(0,2)
    cx.add_cell(3, 1, vec![0, 1], vec![0, 1]);
    cx.add_cell(4, 1, vec![1, 2], vec![1, 2]);
    cx.add_cell(5, 1, vec![0, 2], vec![0, 2]);
    // Triangle: 6=(0,1,2) with faces [3,4,5]
    cx.add_cell(6, 2, vec![0, 1, 2], vec![3, 4, 5]);
    cx
}

/// Build a tetrahedron complex (4 vertices, 6 edges, 4 triangles).
pub fn tetrahedron_complex() -> CellComplex {
    let mut cx = CellComplex::new();
    // Vertices 0-3
    for i in 0..4 {
        cx.add_cell(i, 0, vec![i], vec![]);
    }
    // 6 edges
    let edges = [
        (0, 1, 4),
        (0, 2, 5),
        (0, 3, 6),
        (1, 2, 7),
        (1, 3, 8),
        (2, 3, 9),
    ];
    for &(a, b, id) in &edges {
        cx.add_cell(id, 1, vec![a, b], vec![a, b]);
    }
    // 4 triangles
    // (0,1,2) -> faces: edge(0,1)=4, edge(1,2)=7, edge(0,2)=5
    cx.add_cell(10, 2, vec![0, 1, 2], vec![4, 7, 5]);
    // (0,1,3) -> faces: edge(0,1)=4, edge(1,3)=8, edge(0,3)=6
    cx.add_cell(11, 2, vec![0, 1, 3], vec![4, 8, 6]);
    // (0,2,3) -> faces: edge(0,2)=5, edge(2,3)=9, edge(0,3)=6
    cx.add_cell(12, 2, vec![0, 2, 3], vec![5, 9, 6]);
    // (1,2,3) -> faces: edge(1,2)=7, edge(2,3)=9, edge(1,3)=8
    cx.add_cell(13, 2, vec![1, 2, 3], vec![7, 9, 8]);
    cx
}

/// Build a circle graph (n vertices, n edges forming a cycle).
///
/// An error if `n` is below 3 or the cells would pass [`MAX_SIZE`].
pub fn circle_complex(n: usize) -> Result<CellComplex, SheafError> {
    if !(3..=MAX_SIZE / 2).contains(&n) {
        return fail(format!("a circle needs 3 to {} vertices", MAX_SIZE / 2));
    }
    let mut cx = CellComplex::new();
    for i in 0..n {
        cx.add_cell(i, 0, vec![i], vec![]);
    }
    for i in 0..n {
        let next = (i + 1) % n;
        let edge_id = n + i;
        cx.add_cell(edge_id, 1, vec![i, next], vec![i, next]);
    }
    Ok(cx)
}

/// Constant sheaf: all stalks = ℝ (dimension 1), all restriction maps = identity.
pub fn constant_sheaf(complex: &CellComplex) -> CellularSheaf {
    let mut sheaf = CellularSheaf::new(complex.clone());
    let id = DenseMatrix::identity(1);
    for cell in &complex.cells {
        sheaf.set_stalk(cell.id, 1);
    }
    for cell in &complex.cells {
        // Identity restriction to self
        sheaf.set_restriction(cell.id, cell.id, id.clone());
        // Identity restriction for each face
        for &face_id in &cell.faces {
            sheaf.set_restriction(face_id, cell.id, id.clone());
        }
    }
    sheaf
}

#[cfg(test)]
mod tests {
    use super::*;

    // ==================== SparseMatrix Tests ====================

    #[test]
    fn test_sparse_identity() {
        let m = SparseMatrix::identity(3);
        assert_eq!(m.get(0, 0), 1.0);
        assert_eq!(m.get(1, 1), 1.0);
        assert_eq!(m.get(2, 2), 1.0);
        assert_eq!(m.get(0, 1), 0.0);
        assert_eq!(m.rank(), 3);
        assert_eq!(m.nullity(), 0);
    }

    #[test]
    fn test_sparse_multiply_vec() {
        let mut m = SparseMatrix::identity(2);
        m.set(0, 1, 2.0);
        let v = vec![1.0, 3.0];
        let r = m.multiply_vec(&v);
        assert_eq!(r, vec![7.0, 3.0]);
    }

    #[test]
    fn test_sparse_transpose() {
        let mut m = SparseMatrix::new(2, 3);
        m.set(0, 1, 5.0);
        m.set(1, 2, 3.0);
        let t = m.transpose();
        assert_eq!(t.rows, 3);
        assert_eq!(t.cols, 2);
        assert_eq!(t.get(1, 0), 5.0);
        assert_eq!(t.get(2, 1), 3.0);
    }

    #[test]
    fn test_sparse_multiply() {
        let mut a = SparseMatrix::new(2, 2);
        a.set(0, 0, 1.0);
        a.set(0, 1, 2.0);
        a.set(1, 0, 3.0);
        a.set(1, 1, 4.0);
        let mut b = SparseMatrix::new(2, 2);
        b.set(0, 0, 2.0);
        b.set(1, 1, 2.0);
        let c = a.multiply(&b);
        assert_eq!(c.get(0, 0), 2.0);
        assert_eq!(c.get(0, 1), 4.0);
        assert_eq!(c.get(1, 0), 6.0);
        assert_eq!(c.get(1, 1), 8.0);
    }

    #[test]
    fn test_sparse_rank() {
        let mut m = SparseMatrix::new(3, 3);
        m.set(0, 0, 1.0);
        m.set(1, 1, 2.0);
        // Row 2 is zero
        assert_eq!(m.rank(), 2);
    }

    #[test]
    fn test_sparse_kernel_basis() {
        let mut m = SparseMatrix::new(2, 3);
        m.set(0, 0, 1.0);
        m.set(0, 1, 2.0);
        m.set(1, 0, 2.0);
        m.set(1, 1, 4.0);
        // Columns 0,1 are dependent (rank 1), column 2 is free => nullity 2
        let ker = m.kernel_basis();
        assert_eq!(ker.len(), 2);
        // Verify m * v = 0
        let v = &ker[0];
        let mv = m.multiply_vec(v);
        for x in &mv {
            assert!(x.abs() < 1e-10);
        }
    }

    #[test]
    fn test_sparse_add() {
        let mut a = SparseMatrix::new(2, 2);
        a.set(0, 0, 1.0);
        let mut b = SparseMatrix::new(2, 2);
        b.set(0, 0, 2.0);
        b.set(1, 1, 3.0);
        let c = a.add(&b);
        assert_eq!(c.get(0, 0), 3.0);
        assert_eq!(c.get(1, 1), 3.0);
    }

    // ==================== DenseMatrix Tests ====================

    #[test]
    fn test_dense_identity() {
        let m = DenseMatrix::identity(3);
        assert_eq!(m.get(0, 0), 1.0);
        assert_eq!(m.get(1, 2), 0.0);
    }

    #[test]
    fn test_dense_multiply() {
        let a = DenseMatrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
        let b = DenseMatrix::from_vec(2, 2, vec![2.0, 0.0, 0.0, 2.0]);
        let c = a.multiply(&b);
        assert_eq!(c.get(0, 0), 2.0);
        assert_eq!(c.get(0, 1), 4.0);
        assert_eq!(c.get(1, 0), 6.0);
        assert_eq!(c.get(1, 1), 8.0);
    }

    #[test]
    fn test_dense_transpose() {
        let m = DenseMatrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let t = m.transpose();
        assert_eq!(t.rows, 3);
        assert_eq!(t.cols, 2);
        assert_eq!(t.get(0, 0), 1.0);
        assert_eq!(t.get(1, 0), 2.0);
        assert_eq!(t.get(2, 1), 6.0);
    }

    #[test]
    fn test_dense_rank() {
        let m = DenseMatrix::from_vec(3, 2, vec![1.0, 2.0, 3.0, 6.0, 2.0, 4.0]);
        assert_eq!(m.rank(), 1); // rows are dependent
    }

    #[test]
    fn test_dense_kernel_basis() {
        let m = DenseMatrix::from_vec(2, 3, vec![1.0, 0.0, 1.0, 0.0, 1.0, 1.0]);
        let ker = m.kernel_basis();
        // rank 2, cols 3 => nullity 1
        assert_eq!(ker.len(), 1);
    }

    #[test]
    fn test_dense_image_basis() {
        let m = DenseMatrix::from_vec(3, 2, vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
        let img = m.image_basis();
        assert_eq!(img.len(), 2); // full rank
    }

    #[test]
    fn test_dense_approx_eq() {
        let a = DenseMatrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
        let b = DenseMatrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
        assert!(a.approx_eq(&b, 1e-10));
    }

    #[test]
    fn test_dense_multiply_vec() {
        let m = DenseMatrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let v = vec![1.0, 0.0, 0.0];
        let r = m.multiply_vec(&v);
        assert_eq!(r, vec![1.0, 4.0]);
    }

    // ==================== CellComplex Tests ====================

    #[test]
    fn test_triangle_complex_cells() {
        let cx = triangle_complex();
        assert_eq!(cx.num_cells(0), 3);
        assert_eq!(cx.num_cells(1), 3);
        assert_eq!(cx.num_cells(2), 1);
        assert_eq!(cx.dimension, 2);
    }

    #[test]
    fn test_tetrahedron_complex_cells() {
        let cx = tetrahedron_complex();
        assert_eq!(cx.num_cells(0), 4);
        assert_eq!(cx.num_cells(1), 6);
        assert_eq!(cx.num_cells(2), 4);
        assert_eq!(cx.dimension, 2);
    }

    #[test]
    fn test_circle_complex_cells() {
        let cx = circle_complex(5).unwrap();
        assert_eq!(cx.num_cells(0), 5);
        assert_eq!(cx.num_cells(1), 5);
        assert_eq!(cx.dimension, 1);
    }

    #[test]
    fn test_euler_characteristic_triangle() {
        // Triangle: 3V - 3E + 1F = 1 (contractible)
        let cx = triangle_complex();
        assert_eq!(cx.euler_characteristic(), 1);
    }

    #[test]
    fn test_euler_characteristic_tetrahedron() {
        // Tetrahedron: 4V - 6E + 4F = 2 (sphere)
        let cx = tetrahedron_complex();
        assert_eq!(cx.euler_characteristic(), 2);
    }

    #[test]
    fn test_euler_characteristic_circle() {
        // Circle: nV - nE = 0
        let cx = circle_complex(5).unwrap();
        assert_eq!(cx.euler_characteristic(), 0);
    }

    #[test]
    fn test_betti_triangle() {
        // Contractible: β₀ = 1, β₁ = 0, β₂ = 0
        // But with boundary matrix approach: ∂₂ has rank 1, ∂₁ has rank 2
        // H₀ = ker(∂₀)/im(∂₁) = 3/2 = 1, H₁ = ker(∂₁)/im(∂₂) = (3-2)/1 = 0
        let cx = triangle_complex();
        let betti = cx.betti_numbers().unwrap();
        assert_eq!(betti[0], 1, "β₀ should be 1");
        // β₁ depends on whether the triangle fills the interior
        // For a filled triangle: β₁ = 0
        assert_eq!(betti[1], 0, "β₁ should be 0 for filled triangle");
    }

    #[test]
    fn test_betti_circle() {
        // Circle S¹: β₀ = 1, β₁ = 1
        let cx = circle_complex(5).unwrap();
        let betti = cx.betti_numbers().unwrap();
        assert_eq!(betti[0], 1, "β₀ should be 1");
        assert_eq!(betti[1], 1, "β₁ should be 1");
    }

    #[test]
    fn test_betti_tetrahedron() {
        // S²: β₀ = 1, β₁ = 0, β₂ = 1
        let cx = tetrahedron_complex();
        let betti = cx.betti_numbers().unwrap();
        assert_eq!(betti[0], 1, "β₀ should be 1");
        assert_eq!(betti[1], 0, "β₁ should be 0");
        assert_eq!(betti[2], 1, "β₂ should be 1");
    }

    #[test]
    fn test_is_connected_triangle() {
        assert!(triangle_complex().is_connected());
    }

    #[test]
    fn test_is_connected_tetrahedron() {
        assert!(tetrahedron_complex().is_connected());
    }

    #[test]
    fn test_is_connected_circle() {
        assert!(circle_complex(4).unwrap().is_connected());
    }

    #[test]
    fn test_boundary_matrix_triangle() {
        let cx = triangle_complex();
        let d1 = cx.boundary_matrix(1);
        // ∂₁: 3 edges -> 3 vertices
        assert_eq!(d1.rows, 3);
        assert_eq!(d1.cols, 3);
        // Edge (0,1) -> v0 - v1 => entries at (0,col)=1, (1,col)=-1
        // Edge (1,2) -> v1 - v2 => entries at (1,col)=1, (2,col)=-1
        // Edge (0,2) -> v0 - v2 => entries at (0,col)=1, (2,col)=-1
        // rank should be 2
        assert_eq!(d1.rank(), 2);
    }

    #[test]
    fn test_coboundary_matrix_circle() {
        let cx = circle_complex(4).unwrap();
        let d1 = cx.coboundary_matrix(0);
        // δ₀ = ∂₁ᵀ: 4 vertices -> 4 edges
        assert_eq!(d1.rows, 4);
        assert_eq!(d1.cols, 4);
    }

    // ==================== Sheaf Tests ====================

    #[test]
    fn test_constant_sheaf_stalks() {
        let cx = triangle_complex();
        let sheaf = constant_sheaf(&cx);
        for cell in &cx.cells {
            assert_eq!(sheaf.stalk_dimension(cell.id), 1);
        }
    }

    #[test]
    fn test_constant_sheaf_functoriality() {
        let cx = triangle_complex();
        let sheaf = constant_sheaf(&cx);
        assert!(
            sheaf.verify_functoriality(),
            "Constant sheaf must be functorial"
        );
    }

    #[test]
    fn test_total_stalk_dimension() {
        let cx = triangle_complex();
        let sheaf = constant_sheaf(&cx);
        assert_eq!(sheaf.total_stalk_dimension(0), 3);
        assert_eq!(sheaf.total_stalk_dimension(1), 3);
        assert_eq!(sheaf.total_stalk_dimension(2), 1);
    }

    // ==================== Sheaf Cohomology Tests ====================

    #[test]
    fn test_constant_sheaf_triangle_h0() {
        // Constant sheaf on contractible space: H⁰ = ℝ (1 global section)
        let cx = triangle_complex();
        let sheaf = constant_sheaf(&cx);
        let cohom = SheafCohomology::compute(&sheaf).unwrap();
        assert_eq!(
            cohom.h0_dimension, 1,
            "H⁰ of constant sheaf on triangle should be 1"
        );
    }

    #[test]
    fn test_constant_sheaf_triangle_h1() {
        let cx = triangle_complex();
        let sheaf = constant_sheaf(&cx);
        let cohom = SheafCohomology::compute(&sheaf).unwrap();
        assert_eq!(
            cohom.h1_dimension, 0,
            "H¹ of constant sheaf on triangle should be 0"
        );
    }

    #[test]
    fn test_constant_sheaf_circle_h0() {
        // Constant sheaf on S¹: H⁰ = ℝ
        let cx = circle_complex(5).unwrap();
        let sheaf = constant_sheaf(&cx);
        let cohom = SheafCohomology::compute(&sheaf).unwrap();
        assert_eq!(
            cohom.h0_dimension, 1,
            "H⁰ of constant sheaf on S¹ should be 1"
        );
    }

    #[test]
    fn test_constant_sheaf_circle_h1() {
        // Constant sheaf on S¹: H¹ = ℝ
        let cx = circle_complex(5).unwrap();
        let sheaf = constant_sheaf(&cx);
        let cohom = SheafCohomology::compute(&sheaf).unwrap();
        assert_eq!(
            cohom.h1_dimension, 1,
            "H¹ of constant sheaf on S¹ should be 1"
        );
    }

    #[test]
    fn test_constant_sheaf_tetrahedron_h0() {
        let cx = tetrahedron_complex();
        let sheaf = constant_sheaf(&cx);
        let cohom = SheafCohomology::compute(&sheaf).unwrap();
        assert_eq!(
            cohom.h0_dimension, 1,
            "H⁰ of constant sheaf on S² should be 1"
        );
    }

    #[test]
    fn test_constant_sheaf_tetrahedron_h1() {
        let cx = tetrahedron_complex();
        let sheaf = constant_sheaf(&cx);
        let cohom = SheafCohomology::compute(&sheaf).unwrap();
        assert_eq!(
            cohom.h1_dimension, 0,
            "H¹ of constant sheaf on S² should be 0"
        );
    }

    #[test]
    fn test_global_sections_constant_triangle() {
        let cx = triangle_complex();
        let sheaf = constant_sheaf(&cx);
        let cohom = SheafCohomology::compute(&sheaf).unwrap();
        let gs = cohom.global_sections();
        assert_eq!(gs.len(), 1);
        // Global section should be constant (same value at all vertices)
        let v = &gs[0];
        assert_eq!(v.len(), 3); // 3 vertices for C⁰
    }

    #[test]
    fn test_sheaf_cohomology_specializes_to_cellular() {
        // Theorem: sheaf cohomology with constant sheaf should agree with cellular cohomology
        let cx = circle_complex(5).unwrap();
        let sheaf = constant_sheaf(&cx);
        let cohom = SheafCohomology::compute(&sheaf).unwrap();
        assert_eq!(
            cohom.h0_dimension, cohom.betti[0],
            "H⁰ should equal β₀ for constant sheaf"
        );
        assert_eq!(
            cohom.h1_dimension, cohom.betti[1],
            "H¹ should equal β₁ for constant sheaf"
        );
    }

    #[test]
    fn test_sheaf_cohomology_specializes_triangle() {
        let cx = triangle_complex();
        let sheaf = constant_sheaf(&cx);
        let cohom = SheafCohomology::compute(&sheaf).unwrap();
        assert_eq!(cohom.h0_dimension, cohom.betti[0]);
        assert_eq!(cohom.h1_dimension, cohom.betti[1]);
    }

    // ==================== Laplacian Tests ====================

    #[test]
    fn test_laplacian_eigenvalues_triangle() {
        let cx = triangle_complex();
        let sheaf = constant_sheaf(&cx);
        let cohom = SheafCohomology::compute(&sheaf).unwrap();
        let lap = cohom.sheaf_laplacian_0();
        let evals = lap.eigenvalues().unwrap();
        // Should have one zero eigenvalue (constant functions are harmonic)
        let zero_count = evals.iter().filter(|&&e| e.abs() < 1e-8).count();
        assert_eq!(zero_count, 1, "Should have exactly 1 harmonic section");
    }

    #[test]
    fn test_laplacian_spectral_gap() {
        let cx = triangle_complex();
        let sheaf = constant_sheaf(&cx);
        let cohom = SheafCohomology::compute(&sheaf).unwrap();
        let lap = cohom.sheaf_laplacian_0();
        let gap = lap.spectral_gap().unwrap().unwrap_or(0.0);
        assert!(
            gap > 0.0,
            "Spectral gap should be positive for connected complex with constant sheaf"
        );
    }

    #[test]
    fn test_harmonic_section_energy_zero() {
        // Theorem: energy of harmonic section = 0
        let cx = triangle_complex();
        let sheaf = constant_sheaf(&cx);
        let cohom = SheafCohomology::compute(&sheaf).unwrap();
        let lap = cohom.sheaf_laplacian_0();
        let harmonic = lap.harmonic_space();
        for v in &harmonic {
            let e = lap.energy(v).unwrap();
            assert!(
                e.abs() < 1e-10,
                "Harmonic section must have zero energy, got {}",
                e
            );
        }
    }

    #[test]
    fn test_is_harmonic() {
        let cx = triangle_complex();
        let sheaf = constant_sheaf(&cx);
        let cohom = SheafCohomology::compute(&sheaf).unwrap();
        let lap = cohom.sheaf_laplacian_0();
        let harmonic = lap.harmonic_space();
        for v in &harmonic {
            assert!(lap.is_harmonic(v), "Kernel vectors should be harmonic");
        }
    }

    #[test]
    fn test_nonzero_vector_not_harmonic() {
        let cx = triangle_complex();
        let sheaf = constant_sheaf(&cx);
        let cohom = SheafCohomology::compute(&sheaf).unwrap();
        let lap = cohom.sheaf_laplacian_0();
        if lap.dimension >= 2 {
            // A random vector probably isn't harmonic
            let v = vec![1.0, 0.0, 0.0];
            if v.len() == lap.dimension {
                // Only test if dimensions match
                assert!(!lap.is_harmonic(&v) || lap.dimension == 1);
            }
        }
    }

    #[test]
    fn test_spectral_gap_implies_unique_global_section() {
        // Theorem: spectral gap > 0 => unique global section (for connected complex with constant sheaf)
        let cx = triangle_complex();
        let sheaf = constant_sheaf(&cx);
        let cohom = SheafCohomology::compute(&sheaf).unwrap();
        let lap = cohom.sheaf_laplacian_0();
        let gap = lap.spectral_gap().unwrap().unwrap_or(0.0);
        if gap > 0.0 && cx.is_connected() {
            // For constant sheaf on connected complex, H⁰ should be 1-dimensional
            assert_eq!(cohom.h0_dimension, 1);
        }
    }

    #[test]
    fn test_laplacian_positive_semidefinite() {
        // Sheaf Laplacian should be positive semidefinite: v^T L v >= 0 for all v
        let cx = triangle_complex();
        let sheaf = constant_sheaf(&cx);
        let cohom = SheafCohomology::compute(&sheaf).unwrap();
        let lap = cohom.sheaf_laplacian_0();
        let n = lap.dimension;
        // Test a few random-ish vectors
        for i in 0..5 {
            let v: Vec<f64> = (0..n).map(|j| ((i * 7 + j * 13) as f64).sin()).collect();
            let e = lap.energy(&v).unwrap();
            assert!(e >= -1e-10, "Laplacian should be PSD, got energy {}", e);
        }
    }

    #[test]
    fn test_laplacian_1_dimension_circle() {
        let cx = circle_complex(4).unwrap();
        let sheaf = constant_sheaf(&cx);
        let cohom = SheafCohomology::compute(&sheaf).unwrap();
        let l1 = cohom.laplacian_1();
        assert_eq!(l1.rows, 4); // 4 edges
        assert_eq!(l1.cols, 4);
    }

    // ==================== Orientation Sheaf Tests ====================

    // ==================== CoboundaryOperator Tests ====================

    #[test]
    fn test_coboundary_operator_triangle() {
        let cx = triangle_complex();
        let sheaf = constant_sheaf(&cx);
        let d0 = CoboundaryOperator::new(&sheaf, 0);
        let m = d0.matrix().unwrap();
        assert_eq!(m.cols, 3); // 3 vertices
        assert_eq!(m.rows, 3); // 3 edges
    }

    #[test]
    fn test_coboundary_operator_circle() {
        let cx = circle_complex(4).unwrap();
        let sheaf = constant_sheaf(&cx);
        let d0 = CoboundaryOperator::new(&sheaf, 0);
        let m = d0.matrix().unwrap();
        assert_eq!(m.cols, 4);
        assert_eq!(m.rows, 4);
    }

    // ==================== Cell Tests ====================

    #[test]
    fn test_cell_creation() {
        let c = Cell::new(0, 1, vec![0, 1]);
        assert_eq!(c.id, 0);
        assert_eq!(c.dimension, 1);
        assert_eq!(c.vertices, vec![0, 1]);
        assert!(c.faces.is_empty());
        assert!(c.cofaces.is_empty());
    }

    #[test]
    fn test_cell_cofaces() {
        let cx = triangle_complex();
        // Vertex 0 should have cofaces including edges that contain it
        let v0 = cx.cell(0).unwrap();
        assert!(v0.cofaces.contains(&3)); // edge (0,1)
        assert!(v0.cofaces.contains(&5)); // edge (0,2)
    }

    // ==================== Serde Tests ====================

    #[test]
    fn test_serde_sparse_matrix() {
        let mut m = SparseMatrix::new(3, 3);
        m.set(0, 1, 2.5);
        m.set(2, 2, -1.0);
        let json = serde_json::to_string(&m).unwrap();
        let m2: SparseMatrix = serde_json::from_str(&json).unwrap();
        assert_eq!(m2.get(0, 1), 2.5);
        assert_eq!(m2.get(2, 2), -1.0);
        assert_eq!(m2.get(1, 1), 0.0);
    }

    #[test]
    fn test_serde_dense_matrix() {
        let m = DenseMatrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let json = serde_json::to_string(&m).unwrap();
        let m2: DenseMatrix = serde_json::from_str(&json).unwrap();
        assert_eq!(m2.get(1, 2), 6.0);
    }

    #[test]
    fn test_serde_cell() {
        let c = Cell::new(5, 2, vec![0, 1, 2]);
        let json = serde_json::to_string(&c).unwrap();
        let c2: Cell = serde_json::from_str(&json).unwrap();
        assert_eq!(c2.id, 5);
        assert_eq!(c2.dimension, 2);
    }

    #[test]
    fn test_serde_cell_complex() {
        let cx = triangle_complex();
        let json = serde_json::to_string(&cx).unwrap();
        let cx2: CellComplex = serde_json::from_str(&json).unwrap();
        assert_eq!(cx2.num_cells(0), 3);
        assert_eq!(cx2.euler_characteristic(), 1);
    }

    #[test]
    fn test_serde_sheaf() {
        let cx = triangle_complex();
        let sheaf = constant_sheaf(&cx);
        let json = serde_json::to_string(&sheaf).unwrap();
        let sheaf2: CellularSheaf = serde_json::from_str(&json).unwrap();
        assert_eq!(sheaf2.stalk_dimension(0), 1);
        assert!(sheaf2.verify_functoriality());
    }

    #[test]
    fn test_serde_cohomology() {
        let cx = triangle_complex();
        let sheaf = constant_sheaf(&cx);
        let cohom = SheafCohomology::compute(&sheaf).unwrap();
        let json = serde_json::to_string(&cohom).unwrap();
        let cohom2: SheafCohomology = serde_json::from_str(&json).unwrap();
        assert_eq!(cohom2.h0_dimension, cohom.h0_dimension);
        assert_eq!(cohom2.h1_dimension, cohom.h1_dimension);
    }

    // ==================== Additional Theorem Verification ====================

    #[test]
    fn test_euler_characteristic_equals_alternating_betti_sum() {
        // Theorem: χ = Σ(-1)^k βₖ (for well-behaved spaces)
        let cx = tetrahedron_complex();
        let chi = cx.euler_characteristic();
        let betti = cx.betti_numbers().unwrap();
        let betti_sum: i32 = betti
            .iter()
            .enumerate()
            .map(|(k, &b)| if k % 2 == 0 { b as i32 } else { -(b as i32) })
            .sum();
        assert_eq!(
            chi, betti_sum,
            "Euler characteristic should equal alternating sum of Betti numbers"
        );
    }

    #[test]
    fn test_euler_characteristic_circle_equals_betti_sum() {
        let cx = circle_complex(6).unwrap();
        let chi = cx.euler_characteristic();
        let betti = cx.betti_numbers().unwrap();
        let betti_sum: i32 = betti
            .iter()
            .enumerate()
            .map(|(k, &b)| if k % 2 == 0 { b as i32 } else { -(b as i32) })
            .sum();
        assert_eq!(chi, betti_sum);
    }

    #[test]
    fn test_h0_equals_global_sections() {
        // Theorem: H⁰(F) = global sections
        let cx = triangle_complex();
        let sheaf = constant_sheaf(&cx);
        let cohom = SheafCohomology::compute(&sheaf).unwrap();
        let gs = cohom.global_sections();
        assert_eq!(cohom.h0_dimension, gs.len());

        // Verify each global section is actually in ker(L₀)
        let lap = cohom.sheaf_laplacian_0();
        for v in &gs {
            assert!(lap.is_harmonic(v));
        }
    }

    #[test]
    fn test_boundary_squared_zero() {
        // Theorem: ∂² = 0, i.e., ∂ₖ ∘ ∂ₖ₊₁ = 0
        let cx = tetrahedron_complex();
        // ∂₁ ∘ ∂₂ = 0 (the only meaningful composition for a 2-complex)
        let d1 = cx.boundary_matrix(1); // C₁ → C₀
        let d2 = cx.boundary_matrix(2); // C₂ → C₁
                                        // ∂₁∘∂₂: C₂→C₁→C₀, in matrix form: d1 * d2
        let d1_d2 = d1.multiply(&d2);
        for &v in d1_d2.entries.values() {
            assert!(v.abs() < 1e-10, "∂₁∘∂₂ should be 0, got {}", v);
        }
        // Also check for triangle
        let tri = triangle_complex();
        let td1 = tri.boundary_matrix(1);
        let td2 = tri.boundary_matrix(2);
        let td1_td2 = td1.multiply(&td2);
        for &v in td1_td2.entries.values() {
            assert!(v.abs() < 1e-10, "∂₁∘∂₂ should be 0 for triangle, got {}", v);
        }
    }

    #[test]
    fn test_constant_sheaf_different_circles() {
        // H⁰ = 1, H¹ = 1 for all circles regardless of size
        for n in [3, 4, 5, 10] {
            let cx = circle_complex(n).unwrap();
            let sheaf = constant_sheaf(&cx);
            let cohom = SheafCohomology::compute(&sheaf).unwrap();
            assert_eq!(cohom.h0_dimension, 1, "H⁰ = 1 for S¹ with {} vertices", n);
            assert_eq!(cohom.h1_dimension, 1, "H¹ = 1 for S¹ with {} vertices", n);
        }
    }

    #[test]
    fn test_higher_dimensional_stalks() {
        // Sheaf with 2-dimensional stalks on triangle
        let cx = triangle_complex();
        let mut sheaf = CellularSheaf::new(cx.clone());
        let id2 = DenseMatrix::identity(2);
        for cell in &cx.cells {
            sheaf.set_stalk(cell.id, 2);
        }
        for cell in &cx.cells {
            sheaf.set_restriction(cell.id, cell.id, id2.clone());
            for &face_id in &cell.faces {
                sheaf.set_restriction(face_id, cell.id, id2.clone());
            }
        }
        let cohom = SheafCohomology::compute(&sheaf).unwrap();
        // With 2-dim stalks and identity restrictions, H⁰ should be 2
        assert_eq!(
            cohom.h0_dimension, 2,
            "H⁰ should be 2 for ℝ²-valued constant sheaf"
        );
        assert_eq!(cohom.h1_dimension, 0, "H¹ should be 0");
    }

    #[test]
    fn test_zero_stalk_sheaf() {
        // Sheaf with zero-dimensional stalks should have trivial cohomology
        let cx = triangle_complex();
        let mut sheaf = CellularSheaf::new(cx.clone());
        for cell in &cx.cells {
            sheaf.set_stalk(cell.id, 0);
        }
        let cohom = SheafCohomology::compute(&sheaf).unwrap();
        assert_eq!(cohom.h0_dimension, 0);
        assert_eq!(cohom.h1_dimension, 0);
    }

    #[test]
    fn test_laplacian_symmetry() {
        // Sheaf Laplacian should be symmetric
        let cx = triangle_complex();
        let sheaf = constant_sheaf(&cx);
        let cohom = SheafCohomology::compute(&sheaf).unwrap();
        let l0 = cohom.laplacian_0();
        let l0t = l0.transpose();
        assert!(l0.approx_eq(&l0t, 1e-10), "Laplacian should be symmetric");
    }

    #[test]
    fn test_laplacian_1_symmetry() {
        let cx = circle_complex(4).unwrap();
        let sheaf = constant_sheaf(&cx);
        let cohom = SheafCohomology::compute(&sheaf).unwrap();
        let l1 = cohom.laplacian_1();
        let l1t = l1.transpose();
        assert!(l1.approx_eq(&l1t, 1e-10), "L₁ should be symmetric");
    }

    #[test]
    fn test_circle_euler_equals_betti() {
        let cx = circle_complex(7).unwrap();
        assert_eq!(cx.euler_characteristic(), 0);
        let betti = cx.betti_numbers().unwrap();
        let alt_sum: i32 = betti
            .iter()
            .enumerate()
            .map(|(k, &b)| if k % 2 == 0 { b as i32 } else { -(b as i32) })
            .sum();
        assert_eq!(cx.euler_characteristic(), alt_sum);
    }

    #[test]
    fn test_tetrahedron_laplacian_eigenvalues() {
        let cx = tetrahedron_complex();
        let sheaf = constant_sheaf(&cx);
        let cohom = SheafCohomology::compute(&sheaf).unwrap();
        let lap = cohom.sheaf_laplacian_0();
        let evals = lap.eigenvalues().unwrap();
        // One zero eigenvalue for S²
        let zero_count = evals.iter().filter(|&&e| e.abs() < 1e-8).count();
        assert_eq!(zero_count, 1);
        // All eigenvalues non-negative
        for &e in &evals {
            assert!(e >= -1e-10, "Eigenvalues should be non-negative");
        }
    }

    #[test]
    fn test_projection_sheaf() {
        // Non-trivial restriction maps: projection ℝ² → ℝ
        let cx = triangle_complex();
        let mut sheaf = CellularSheaf::new(cx.clone());
        // Vertices get ℝ, edges get ℝ²
        for cell in cx.cells_of_dimension(0) {
            sheaf.set_stalk(cell.id, 1);
        }
        for cell in cx.cells_of_dimension(1) {
            sheaf.set_stalk(cell.id, 2);
        }
        sheaf.set_stalk(6, 2); // triangle

        // Restriction: edge → vertex projects onto first coordinate
        let proj = DenseMatrix::from_vec(1, 2, vec![1.0, 0.0]);
        let id1 = DenseMatrix::identity(1);
        let id2 = DenseMatrix::identity(2);

        for cell in &cx.cells {
            sheaf.set_restriction(
                cell.id,
                cell.id,
                if cell.dimension == 0 {
                    id1.clone()
                } else {
                    id2.clone()
                },
            );
            for &face_id in &cell.faces {
                let face_dim = cx.cell(face_id).unwrap().dimension;
                if face_dim == 0 && cell.dimension == 1 {
                    sheaf.set_restriction(face_id, cell.id, proj.clone());
                } else if face_dim == 1 && cell.dimension == 2 {
                    sheaf.set_restriction(face_id, cell.id, id2.clone());
                }
            }
        }
        let cohom = SheafCohomology::compute(&sheaf).unwrap();
        // With projection, some compatibility constraints
        assert!(cohom.h0_dimension <= 3);
    }
}
