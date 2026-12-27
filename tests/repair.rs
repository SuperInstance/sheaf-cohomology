use sheaf_cohomology::*;

#[test]
fn functoriality_catches_two_paths_that_disagree() {
    let mut s = constant_sheaf(&triangle_complex());
    s.set_restriction(0, 3, DenseMatrix::from_vec(1, 1, vec![7.0]));
    assert!(!s.verify_functoriality());
}

#[test]
fn image_basis_spans_the_image() {
    let a = DenseMatrix::from_vec(2, 2, vec![0.0, 1.0, 0.0, 0.0]);
    assert_eq!(a.image_basis(), vec![vec![1.0, 0.0]]);
}

#[test]
fn an_edge_may_list_its_vertices_in_either_order() {
    let mut cx = CellComplex::new();
    for i in 0..3 {
        cx.add_cell(i, 0, vec![i], vec![]);
    }
    cx.add_cell(3, 1, vec![0, 1], vec![0, 1]);
    cx.add_cell(4, 1, vec![1, 2], vec![1, 2]);
    cx.add_cell(5, 1, vec![2, 0], vec![2, 0]);
    cx.add_cell(6, 2, vec![0, 1, 2], vec![3, 4, 5]);
    assert!(cx
        .boundary_matrix(1)
        .multiply(&cx.boundary_matrix(2))
        .entries
        .is_empty());
}

#[test]
fn a_missing_restriction_map_gives_no_answer() {
    let mut s = constant_sheaf(&circle_complex(4).unwrap());
    s.restriction_maps.remove(&(0, 4));
    assert!(SheafCohomology::compute(&s).is_err());
}

#[test]
fn eigenvalues_of_a_larger_matrix_have_converged() {
    let n = 150;
    let mut m = DenseMatrix::new(n, n);
    let mut x = 7u64;
    for i in 0..n {
        for j in i..n {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            let v = (x >> 33) as f64 / (1u64 << 31) as f64 - 0.5;
            m.data[i][j] = v;
            m.data[j][i] = v;
        }
    }
    let frob: f64 = m.data.iter().flatten().map(|v| v * v).sum();
    let eig: f64 = SheafLaplacian::new(m)
        .eigenvalues()
        .unwrap()
        .iter()
        .map(|v| v * v)
        .sum();
    assert!((frob - eig).abs() < 1e-8 * frob, "{frob} {eig}");
}

#[test]
fn rank_does_not_depend_on_the_scale() {
    assert_eq!(DenseMatrix::identity(3).scale(1e-13).rank(), 3);
}

/// Random twisted graphs: H0 and H1 against ranks worked out from the signs alone.
/// On a graph with maps +1 or -1, H0 is the number of components with no
/// cycle whose signs multiply to -1, and H1 = edges - vertices + H0.
#[test]
fn signed_graphs_match_a_direct_count() {
    let mut x = 11u64;
    let mut rand = |n: u64| {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
        (x >> 33) % n
    };
    for _ in 0..500 {
        let n = 2 + rand(5) as usize;
        let mut cx = CellComplex::new();
        for v in 0..n {
            cx.add_cell(v, 0, vec![v], vec![]);
        }
        let mut edges = Vec::new();
        for a in 0..n {
            for b in a + 1..n {
                if rand(2) == 0 {
                    let id = n + edges.len();
                    let (p, q) = if rand(2) == 0 { (a, b) } else { (b, a) };
                    cx.add_cell(id, 1, vec![p, q], vec![p, q]);
                    edges.push((id, a, b, if rand(3) == 0 { -1.0 } else { 1.0 }));
                }
            }
        }
        let mut s = constant_sheaf(&cx);
        for &(id, a, _, sign) in &edges {
            s.set_restriction(a, id, DenseMatrix::from_vec(1, 1, vec![sign]));
        }
        // A component is balanced if a +1/-1 labelling agrees with every edge.
        let mut label = vec![0.0f64; n];
        let mut h0 = 0;
        for start in 0..n {
            if label[start] != 0.0 {
                continue;
            }
            label[start] = 1.0;
            let (mut stack, mut balanced) = (vec![start], true);
            while let Some(v) = stack.pop() {
                for &(_, a, b, sign) in &edges {
                    if a != v && b != v {
                        continue;
                    }
                    let other = a + b - v;
                    let want = label[v] * sign;
                    if label[other] == 0.0 {
                        label[other] = want;
                        stack.push(other);
                    } else if label[other] != want {
                        balanced = false;
                    }
                }
            }
            h0 += usize::from(balanced);
        }
        let c = SheafCohomology::compute(&s).unwrap();
        assert_eq!((c.h0_dimension, c.h1_dimension), (h0, edges.len() + h0 - n));
    }
}

#[test]
fn bad_input_is_refused_and_does_not_panic() {
    assert!(circle_complex(2).is_err());
    let mut cx = CellComplex::new();
    cx.add_cell(0, 1, vec![0, 1], vec![7, 8]);
    assert!(cx.betti_numbers().is_err());
    assert!(!cx.is_connected() || cx.num_cells(0) == 0);
    let mut s = constant_sheaf(&circle_complex(3).unwrap());
    s.set_restriction(0, 3, DenseMatrix::new(2, 2));
    assert!(SheafCohomology::compute(&s).is_err());
    s.set_stalk(0, usize::MAX);
    assert!(s.coboundary_matrix(0).is_err());
    let text = r#"{"rows":2,"cols":2,"data":[[1.0]]}"#;
    assert!(serde_json::from_str::<DenseMatrix>(text).is_err());
    let text = r#"{"rows":1,"cols":1,"entries":[[[5,0],1.0]]}"#;
    assert!(serde_json::from_str::<SparseMatrix>(text).is_err());
    let nan = DenseMatrix::from_vec(1, 1, vec![f64::NAN]);
    assert!(SheafLaplacian::new(nan).eigenvalues().is_err());
}
