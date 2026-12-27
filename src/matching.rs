/// Dense row-major cost matrix (test oracle).
#[cfg(test)]
#[derive(Debug, Clone)]
pub(crate) struct CostMatrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

#[cfg(test)]
impl CostMatrix {
    #[must_use]
    pub fn new(rows: usize, cols: usize, data: Vec<f64>) -> Self {
        debug_assert_eq!(rows * cols, data.len());
        Self { rows, cols, data }
    }

    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rows == 0 || self.cols == 0
    }

    #[must_use]
    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }

    #[inline]
    pub fn get_mut(&mut self, r: usize, c: usize) -> &mut f64 {
        &mut self.data[r * self.cols + c]
    }
}

/// Result of linear assignment: matched `(row, col)` pairs, unmatched rows, unmatched cols.
#[derive(Debug, Default, Clone)]
pub struct Assignment {
    pub matches: Vec<(usize, usize)>,
    pub unmatched_a: Vec<usize>,
    pub unmatched_b: Vec<usize>,
}

impl Assignment {
    pub fn clear(&mut self) {
        self.matches.clear();
        self.unmatched_a.clear();
        self.unmatched_b.clear();
    }
}

/// Reusable scratch buffers for zero-allocation sparse + component LAPJV matching.
#[derive(Debug, Default, Clone)]
pub struct MatchingScratch {
    area_a: Vec<f64>,
    area_b: Vec<f64>,
    edges: Vec<(usize, usize, f64)>,
    row_deg: Vec<u32>,
    col_deg: Vec<u32>,
    row_last_col: Vec<usize>,
    col_last_row: Vec<usize>,
    row_done: Vec<bool>,
    col_done: Vec<bool>,
    // CSR adjacency for ambiguous subgraph
    row_offsets: Vec<usize>,
    row_adj: Vec<(usize, f64)>,
    col_offsets: Vec<usize>,
    col_adj: Vec<usize>,
    row_cursor: Vec<usize>,
    col_cursor: Vec<usize>,
    // Connected-component BFS + local remapping
    row_visited: Vec<bool>,
    col_visited: Vec<bool>,
    bfs_queue: Vec<(bool, usize)>,
    comp_rows: Vec<usize>,
    comp_cols: Vec<usize>,
    col_local: Vec<usize>,
    // Reusable LAPJV buffers
    b_order: Vec<usize>,
    ext_cost: Vec<f64>,
    u: Vec<f64>,
    v: Vec<f64>,
    p: Vec<usize>,
    way: Vec<usize>,
    minv: Vec<f64>,
    used: Vec<bool>,
    row_to_col: Vec<usize>,
}

/// Compute `IoU` between two `[x1, y1, x2, y2]` bounding boxes.
#[must_use]
#[inline]
pub fn box_iou(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let left = a[0].max(b[0]);
    let top = a[1].max(b[1]);
    let right = a[2].min(b[2]);
    let bottom = a[3].min(b[3]);

    let iw = (right - left).max(0.0);
    let ih = (bottom - top).max(0.0);
    if iw == 0.0 || ih == 0.0 {
        return 0.0;
    }

    let inter_area = iw * ih;
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union_area = area_a + area_b - inter_area;
    if union_area <= 0.0 {
        0.0
    } else {
        inter_area / union_area
    }
}

/// Compute `1.0 - IoU` distance matrix between two slices of `tlbr` boxes.
#[cfg(test)]
#[must_use]
pub(crate) fn iou_distance(atlbrs: &[[f64; 4]], btlbrs: &[[f64; 4]]) -> CostMatrix {
    let rows = atlbrs.len();
    let cols = btlbrs.len();
    let mut data = Vec::with_capacity(rows * cols);
    for a in atlbrs {
        for b in btlbrs {
            data.push(1.0 - box_iou(a, b));
        }
    }
    CostMatrix::new(rows, cols, data)
}

/// Fuse `IoU` distance matrix with detection confidence scores: `1 - (1 - dist) * score`.
#[cfg(test)]
pub(crate) fn fuse_score(cost_matrix: &mut CostMatrix, det_scores: &[f64]) {
    if cost_matrix.is_empty() {
        return;
    }
    debug_assert_eq!(cost_matrix.cols, det_scores.len());
    for r in 0..cost_matrix.rows {
        for (c, &score) in det_scores.iter().enumerate() {
            let cell = cost_matrix.get_mut(r, c);
            let iou_sim = 1.0 - *cell;
            *cell = 1.0 - iou_sim * score;
        }
    }
}

/// Solve rectangular linear assignment with `cost_limit = thresh`
/// (matching `lap.lapjv(..., extend_cost=True, cost_limit=thresh)`).
#[cfg(test)]
#[must_use]
pub(crate) fn linear_assignment(cost_matrix: &CostMatrix, thresh: f64) -> Assignment {
    let mut scratch = MatchingScratch::default();
    let mut out = Assignment::default();
    linear_assignment_with_scratch(cost_matrix, thresh, &mut scratch, &mut out);
    out
}

/// Solve dense `CostMatrix` using sparse pruning, 1-to-1 fast path, and component LAPJV.
#[cfg(test)]
pub(crate) fn linear_assignment_with_scratch(
    cost_matrix: &CostMatrix,
    thresh: f64,
    scratch: &mut MatchingScratch,
    out: &mut Assignment,
) {
    out.clear();
    let rows = cost_matrix.rows;
    let cols = cost_matrix.cols;
    if rows == 0 || cols == 0 {
        out.unmatched_a.extend(0..rows);
        out.unmatched_b.extend(0..cols);
        return;
    }

    prepare_sparse_buffers(scratch, rows, cols);
    for i in 0..rows {
        let base = i * cols;
        for j in 0..cols {
            let cost = cost_matrix.data[base + j];
            if cost.is_finite() && cost <= thresh {
                scratch.edges.push((i, j, cost));
                scratch.row_deg[i] += 1;
                scratch.col_deg[j] += 1;
                scratch.row_last_col[i] = j;
                scratch.col_last_row[j] = i;
            }
        }
    }

    solve_sparse_edges(rows, cols, thresh, scratch, out);
}

/// Directly compute thresholded `IoU` (with optional score fusion) and solve exact assignment
/// without materializing a dense `R x C` matrix.
#[allow(clippy::too_many_lines)]
// Sweep-and-prune and small-N IoU loops are kept inline for hot-loop auto-vectorization.
pub fn assign_iou_boxes(
    atlbrs: &[[f64; 4]],
    btlbrs: &[[f64; 4]],
    det_scores: Option<&[f64]>,
    thresh: f64,
    scratch: &mut MatchingScratch,
    out: &mut Assignment,
) {
    out.clear();
    let rows = atlbrs.len();
    let cols = btlbrs.len();
    if rows == 0 || cols == 0 {
        out.unmatched_a.extend(0..rows);
        out.unmatched_b.extend(0..cols);
        return;
    }

    prepare_sparse_buffers(scratch, rows, cols);

    scratch.area_a.clear();
    scratch.area_a.extend(
        atlbrs
            .iter()
            .map(|a| (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0)),
    );
    scratch.area_b.clear();
    scratch.area_b.extend(
        btlbrs
            .iter()
            .map(|b| (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0)),
    );

    let require_overlap = thresh < 1.0;

    if require_overlap && cols >= 16 {
        // Sweep-and-prune by bx1: once bx1 >= ax2, no remaining b box can overlap a.
        scratch.b_order.clear();
        scratch.b_order.extend(0..cols);
        scratch
            .b_order
            .sort_unstable_by(|&x, &y| btlbrs[x][0].total_cmp(&btlbrs[y][0]));

        for (i, a) in atlbrs.iter().enumerate() {
            let ax1 = a[0];
            let ay1 = a[1];
            let ax2 = a[2];
            let ay2 = a[3];
            let area_a = scratch.area_a[i];

            for &j in &scratch.b_order {
                let b = &btlbrs[j];
                let bx1 = b[0];
                if bx1 >= ax2 {
                    break;
                }
                let bx2 = b[2];
                let by1 = b[1];
                let by2 = b[3];
                if bx2 <= ax1 || ay2 <= by1 || by2 <= ay1 {
                    continue;
                }
                let iw = ax2.min(bx2) - ax1.max(bx1);
                let ih = ay2.min(by2) - ay1.max(by1);
                let inter = iw * ih;
                let union = area_a + scratch.area_b[j] - inter;
                let iou = if union > 0.0 { inter / union } else { 0.0 };

                let cost = match det_scores {
                    Some(scores) => 1.0 - iou * scores[j],
                    None => 1.0 - iou,
                };
                if cost <= thresh {
                    scratch.edges.push((i, j, cost));
                    scratch.row_deg[i] += 1;
                    scratch.col_deg[j] += 1;
                    scratch.row_last_col[i] = j;
                    scratch.col_last_row[j] = i;
                }
            }
        }
    } else {
        for (i, a) in atlbrs.iter().enumerate() {
            let ax1 = a[0];
            let ay1 = a[1];
            let ax2 = a[2];
            let ay2 = a[3];
            let area_a = scratch.area_a[i];

            for (j, b) in btlbrs.iter().enumerate() {
                let bx1 = b[0];
                let by1 = b[1];
                let bx2 = b[2];
                let by2 = b[3];

                let iou = if ax2 <= bx1 || bx2 <= ax1 || ay2 <= by1 || by2 <= ay1 {
                    if require_overlap {
                        continue;
                    }
                    0.0
                } else {
                    let iw = ax2.min(bx2) - ax1.max(bx1);
                    let ih = ay2.min(by2) - ay1.max(by1);
                    let inter = iw * ih;
                    let union = area_a + scratch.area_b[j] - inter;
                    if union > 0.0 {
                        inter / union
                    } else {
                        0.0
                    }
                };

                let cost = match det_scores {
                    Some(scores) => 1.0 - iou * scores[j],
                    None => 1.0 - iou,
                };

                if cost <= thresh {
                    scratch.edges.push((i, j, cost));
                    scratch.row_deg[i] += 1;
                    scratch.col_deg[j] += 1;
                    scratch.row_last_col[i] = j;
                    scratch.col_last_row[j] = i;
                }
            }
        }
    }

    solve_sparse_edges(rows, cols, thresh, scratch, out);
}

fn prepare_sparse_buffers(scratch: &mut MatchingScratch, rows: usize, cols: usize) {
    scratch.edges.clear();
    scratch.row_deg.clear();
    scratch.row_deg.resize(rows, 0);
    scratch.col_deg.clear();
    scratch.col_deg.resize(cols, 0);
    scratch.row_last_col.clear();
    scratch.row_last_col.resize(rows, 0);
    scratch.col_last_row.clear();
    scratch.col_last_row.resize(cols, 0);
    scratch.row_done.clear();
    scratch.row_done.resize(rows, false);
    scratch.col_done.clear();
    scratch.col_done.resize(cols, false);
}

#[allow(clippy::too_many_lines)]
// Exact 1-to-1 reduction + CSR connected-component decomposition + LAPJV in one flat pass.
fn solve_sparse_edges(
    rows: usize,
    cols: usize,
    thresh: f64,
    scratch: &mut MatchingScratch,
    out: &mut Assignment,
) {
    // 1. Resolve zero-degree and isolated 1-to-1 edges in O(R + C)
    let mut remaining_rows = 0_usize;
    for i in 0..rows {
        let deg = scratch.row_deg[i];
        if deg == 0 {
            scratch.row_done[i] = true;
            out.unmatched_a.push(i);
        } else if deg == 1 {
            let j = scratch.row_last_col[i];
            if scratch.col_deg[j] == 1 {
                scratch.row_done[i] = true;
                scratch.col_done[j] = true;
                out.matches.push((i, j));
            } else {
                remaining_rows += 1;
            }
        } else {
            remaining_rows += 1;
        }
    }
    for j in 0..cols {
        if scratch.col_deg[j] == 0 {
            scratch.col_done[j] = true;
            out.unmatched_b.push(j);
        }
    }

    if remaining_rows == 0 {
        return;
    }

    // 2. Build CSR adjacency for remaining ambiguous edges
    scratch.row_offsets.clear();
    scratch.row_offsets.resize(rows + 1, 0);
    scratch.col_offsets.clear();
    scratch.col_offsets.resize(cols + 1, 0);

    for &(i, j, _) in &scratch.edges {
        if !scratch.row_done[i] && !scratch.col_done[j] {
            scratch.row_offsets[i + 1] += 1;
            scratch.col_offsets[j + 1] += 1;
        }
    }
    for i in 0..rows {
        scratch.row_offsets[i + 1] += scratch.row_offsets[i];
    }
    for j in 0..cols {
        scratch.col_offsets[j + 1] += scratch.col_offsets[j];
    }

    let edge_count = scratch.row_offsets[rows];
    scratch.row_adj.clear();
    scratch.row_adj.resize(edge_count, (0, 0.0));
    scratch.col_adj.clear();
    scratch.col_adj.resize(edge_count, 0);

    scratch.row_cursor.clear();
    scratch
        .row_cursor
        .extend_from_slice(&scratch.row_offsets[..rows]);
    scratch.col_cursor.clear();
    scratch
        .col_cursor
        .extend_from_slice(&scratch.col_offsets[..cols]);

    for &(i, j, cost) in &scratch.edges {
        if !scratch.row_done[i] && !scratch.col_done[j] {
            let rp = scratch.row_cursor[i];
            scratch.row_adj[rp] = (j, cost);
            scratch.row_cursor[i] = rp + 1;

            let cp = scratch.col_cursor[j];
            scratch.col_adj[cp] = i;
            scratch.col_cursor[j] = cp + 1;
        }
    }

    // 3. Extract each connected component and solve independently via zero-alloc LAPJV
    scratch.row_visited.clear();
    scratch.row_visited.resize(rows, false);
    scratch.col_visited.clear();
    scratch.col_visited.resize(cols, false);
    scratch.col_local.clear();
    scratch.col_local.resize(cols, 0);

    for start_row in 0..rows {
        if scratch.row_done[start_row] || scratch.row_visited[start_row] {
            continue;
        }

        scratch.comp_rows.clear();
        scratch.comp_cols.clear();
        scratch.bfs_queue.clear();

        scratch.row_visited[start_row] = true;
        scratch.comp_rows.push(start_row);
        scratch.bfs_queue.push((true, start_row));

        let mut head = 0;
        while head < scratch.bfs_queue.len() {
            let (is_row, node) = scratch.bfs_queue[head];
            head += 1;
            if is_row {
                let start = scratch.row_offsets[node];
                let end = scratch.row_offsets[node + 1];
                for k in start..end {
                    let j = scratch.row_adj[k].0;
                    if !scratch.col_visited[j] {
                        scratch.col_visited[j] = true;
                        scratch.col_local[j] = scratch.comp_cols.len();
                        scratch.comp_cols.push(j);
                        scratch.bfs_queue.push((false, j));
                    }
                }
            } else {
                let start = scratch.col_offsets[node];
                let end = scratch.col_offsets[node + 1];
                for k in start..end {
                    let i = scratch.col_adj[k];
                    if !scratch.row_visited[i] {
                        scratch.row_visited[i] = true;
                        scratch.comp_rows.push(i);
                        scratch.bfs_queue.push((true, i));
                    }
                }
            }
        }

        let rc = scratch.comp_rows.len();
        let cc = scratch.comp_cols.len();
        let n = rc + cc;
        let half = thresh * 0.5;
        let forbidden = thresh + 1.0;

        scratch.ext_cost.clear();
        scratch.ext_cost.resize(n * n, 0.0);
        for r_loc in 0..rc {
            let base = r_loc * n;
            for c_loc in 0..cc {
                scratch.ext_cost[base + c_loc] = forbidden;
            }
            for c_loc in cc..n {
                scratch.ext_cost[base + c_loc] = half;
            }
            let orig_r = scratch.comp_rows[r_loc];
            let start = scratch.row_offsets[orig_r];
            let end = scratch.row_offsets[orig_r + 1];
            for k in start..end {
                let (orig_c, cost) = scratch.row_adj[k];
                let c_loc = scratch.col_local[orig_c];
                scratch.ext_cost[base + c_loc] = cost;
            }
        }
        for r_loc in rc..n {
            let base = r_loc * n;
            for c_loc in 0..cc {
                scratch.ext_cost[base + c_loc] = half;
            }
        }

        lapjv_square_into(n, scratch);

        for r_loc in 0..rc {
            let orig_r = scratch.comp_rows[r_loc];
            let c_loc = scratch.row_to_col[r_loc];
            if c_loc < cc && scratch.ext_cost[r_loc * n + c_loc] <= thresh {
                let orig_c = scratch.comp_cols[c_loc];
                scratch.col_done[orig_c] = true;
                out.matches.push((orig_r, orig_c));
            } else {
                out.unmatched_a.push(orig_r);
            }
        }
        for c_loc in 0..cc {
            let orig_c = scratch.comp_cols[c_loc];
            if !scratch.col_done[orig_c] {
                out.unmatched_b.push(orig_c);
            }
        }
    }
}

/// Zero-allocation Jonker-Volgenant / shortest-augmenting-path solver on `scratch.ext_cost` (`n x n`).
fn lapjv_square_into(n: usize, scratch: &mut MatchingScratch) {
    scratch.u.clear();
    scratch.u.resize(n + 1, 0.0);
    scratch.v.clear();
    scratch.v.resize(n + 1, 0.0);
    scratch.p.clear();
    scratch.p.resize(n + 1, 0);
    scratch.way.clear();
    scratch.way.resize(n + 1, 0);
    scratch.minv.resize(n + 1, f64::INFINITY);
    scratch.used.resize(n + 1, false);

    // Column reduction + greedy tight-edge warm start:
    // initialize dual potentials v[j] = min_i cost[i, j], then greedily match tight edges.
    for j in 1..=n {
        let mut min_c = f64::INFINITY;
        for i in 0..n {
            let val = scratch.ext_cost[i * n + (j - 1)];
            if val < min_c {
                min_c = val;
            }
        }
        scratch.v[j] = min_c;
    }

    scratch.row_to_col.clear();
    scratch.row_to_col.resize(n, usize::MAX);
    for i in 1..=n {
        let row_base = (i - 1) * n;
        let mut best_j = 0_usize;
        for j in 1..=n {
            if scratch.p[j] == 0 && (scratch.ext_cost[row_base + (j - 1)] - scratch.v[j]) <= 1e-12 {
                best_j = j;
                break;
            }
        }
        if best_j != 0 {
            scratch.p[best_j] = i;
            scratch.row_to_col[i - 1] = best_j - 1;
        }
    }

    for i in 1..=n {
        if scratch.row_to_col[i - 1] != usize::MAX {
            continue;
        }
        scratch.p[0] = i;
        let mut j0 = 0_usize;
        scratch.minv[..=n].fill(f64::INFINITY);
        scratch.used[..=n].fill(false);

        loop {
            scratch.used[j0] = true;
            let i0 = scratch.p[j0];
            let row_base = (i0 - 1) * n;
            let u_i0 = scratch.u[i0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0_usize;

            for j in 1..=n {
                if !scratch.used[j] {
                    let cur = scratch.ext_cost[row_base + (j - 1)] - u_i0 - scratch.v[j];
                    if cur < scratch.minv[j] {
                        scratch.minv[j] = cur;
                        scratch.way[j] = j0;
                    }
                    if scratch.minv[j] < delta {
                        delta = scratch.minv[j];
                        j1 = j;
                    }
                }
            }

            if j1 == 0 {
                break;
            }
            for j in 0..=n {
                if scratch.used[j] {
                    scratch.u[scratch.p[j]] += delta;
                    scratch.v[j] -= delta;
                } else {
                    scratch.minv[j] -= delta;
                }
            }

            j0 = j1;
            if scratch.p[j0] == 0 {
                break;
            }
        }

        loop {
            let j1 = scratch.way[j0];
            scratch.p[j0] = scratch.p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    scratch.row_to_col.clear();
    scratch.row_to_col.resize(n, 0);
    for j in 1..=n {
        let row = scratch.p[j];
        if row > 0 {
            scratch.row_to_col[row - 1] = j - 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_matrix_returns_all_unmatched() {
        let cm = CostMatrix::new(2, 0, vec![]);
        let res = linear_assignment(&cm, 0.8);
        assert_eq!(res.matches, Vec::new());
        assert_eq!(res.unmatched_a, vec![0, 1]);
        assert_eq!(res.unmatched_b, Vec::<usize>::new());
    }

    #[test]
    fn rectangular_matrix_respects_threshold() {
        let cm = CostMatrix::new(2, 3, vec![0.1, 0.9, 0.8, 0.95, 0.2, 0.9]);
        let res = linear_assignment(&cm, 0.5);
        assert_eq!(res.matches, vec![(0, 0), (1, 1)]);
        assert_eq!(res.unmatched_a, Vec::<usize>::new());
        assert_eq!(res.unmatched_b, vec![2]);
    }

    #[test]
    fn high_cost_pairs_rejected_above_threshold() {
        let cm = CostMatrix::new(2, 2, vec![0.9, 0.95, 0.85, 0.99]);
        let res = linear_assignment(&cm, 0.5);
        assert_eq!(res.matches, Vec::new());
        assert_eq!(res.unmatched_a, vec![0, 1]);
        assert_eq!(res.unmatched_b, vec![0, 1]);
    }

    #[test]
    fn iou_and_fuse_score_work() {
        let a = [[0.0, 0.0, 10.0, 10.0]];
        let b = [[0.0, 0.0, 10.0, 10.0], [5.0, 0.0, 15.0, 10.0]];
        let mut cm = iou_distance(&a, &b);
        assert!((cm.get(0, 0) - 0.0).abs() < 1e-12);
        assert!((cm.get(0, 1) - (2.0 / 3.0)).abs() < 1e-12);

        fuse_score(&mut cm, &[0.8, 0.9]);
        assert!((cm.get(0, 0) - 0.2).abs() < 1e-12);
        assert!((cm.get(0, 1) - (1.0 - (1.0 / 3.0) * 0.9)).abs() < 1e-12);
    }

    #[test]
    fn dense_overlapping_cluster_matches_optimal_cost() {
        // 3x3 overlapping cluster where greedy would pick (0,0)=0.2 + (1,1)=0.7 = 0.9,
        // while optimal picks (0,1)=0.3 + (1,0)=0.25 + (2,2)=0.1 = 0.65.
        let cm = CostMatrix::new(
            3,
            3,
            vec![0.20, 0.30, 0.95, 0.25, 0.70, 0.95, 0.95, 0.95, 0.10],
        );
        let res = linear_assignment(&cm, 0.8);
        assert_eq!(res.matches.len(), 3);
        let total: f64 = res.matches.iter().map(|&(i, j)| cm.get(i, j)).sum();
        assert!((total - 0.65).abs() < 1e-12);
    }

    #[test]
    fn assign_iou_boxes_matches_dense_pipeline() {
        let a = [
            [0.0, 0.0, 10.0, 10.0],
            [2.0, 0.0, 12.0, 10.0],
            [100.0, 100.0, 120.0, 120.0],
        ];
        let b = [
            [1.0, 0.0, 11.0, 10.0],
            [3.0, 0.0, 13.0, 10.0],
            [101.0, 100.0, 121.0, 120.0],
        ];
        let scores = [0.9, 0.85, 0.95];

        let mut cm = iou_distance(&a, &b);
        fuse_score(&mut cm, &scores);
        let dense = linear_assignment(&cm, 0.8);

        let mut scratch = MatchingScratch::default();
        let mut fast = Assignment::default();
        assign_iou_boxes(&a, &b, Some(&scores), 0.8, &mut scratch, &mut fast);

        let dense_cost: f64 = dense.matches.iter().map(|&(i, j)| cm.get(i, j)).sum();
        let fast_cost: f64 = fast.matches.iter().map(|&(i, j)| cm.get(i, j)).sum();
        assert_eq!(dense.matches.len(), fast.matches.len());
        assert!((dense_cost - fast_cost).abs() < 1e-12);
    }

    #[test]
    fn non_finite_costs_do_not_hang() {
        let cm = CostMatrix::new(2, 2, vec![f64::NAN, 0.2, f64::INFINITY, f64::NAN]);
        let res = linear_assignment(&cm, 0.5);
        assert_eq!(res.matches, vec![(0, 1)]);
        assert_eq!(res.unmatched_a, vec![1]);
        assert_eq!(res.unmatched_b, vec![0]);
    }

    #[test]
    fn sweep_and_prune_20_plus_boxes_matches_dense_pipeline() {
        // 24 tracks and 24 detections (>= 16 triggers sweep-and-prune) with overlapping clusters
        // and widely separated boxes, in unsorted x order.
        let mut a = Vec::with_capacity(24);
        let mut b = Vec::with_capacity(24);
        let mut scores = Vec::with_capacity(24);
        for k in 0..24_u32 {
            // 4 clusters of 3 overlapping boxes + 12 disjoint boxes, interleaved in reverse order.
            let x = if k < 12 {
                f64::from((k / 3) * 100 + (k % 3) * 4)
            } else {
                f64::from(500 + (24 - k) * 40)
            };
            let y = f64::from((k % 5) * 20);
            a.push([x, y, x + 20.0, y + 20.0]);
            b.push([x + 2.0, y + 1.0, x + 22.0, y + 21.0]);
            scores.push(0.6 + f64::from(k % 4) * 0.1);
        }
        // Reverse b so sweep-and-prune must actually reorder by bx1.
        b.reverse();
        scores.reverse();

        for det_scores in [Some(scores.as_slice()), None] {
            let mut cm = iou_distance(&a, &b);
            if let Some(s) = det_scores {
                fuse_score(&mut cm, s);
            }
            let dense = linear_assignment(&cm, 0.8);

            let mut scratch = MatchingScratch::default();
            let mut fast = Assignment::default();
            assign_iou_boxes(&a, &b, det_scores, 0.8, &mut scratch, &mut fast);

            let dense_cost: f64 = dense.matches.iter().map(|&(i, j)| cm.get(i, j)).sum();
            let fast_cost: f64 = fast.matches.iter().map(|&(i, j)| cm.get(i, j)).sum();
            assert_eq!(dense.matches.len(), fast.matches.len());
            assert!((dense_cost - fast_cost).abs() < 1e-12);
        }
    }
}
