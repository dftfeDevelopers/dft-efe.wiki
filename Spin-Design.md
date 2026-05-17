# MultiVectorProductSpace Architecture Plan

---

## 0. Memory Layout Reference

All layouts below use **row-major** (C order). Indices are listed slowest → fastest.
`S` = numSpaces, `N` = numOrbitals, `M` = local DOFs, `Q` = quad points per cell,
`C` = numCells, `d` = dofs per cell.

---

### 0.1 Eigenvectors (`MultiVectorProductSpace` / `MultiVectorProductSpaceBlocked`)

```
Global:   M  ×  S  ×  N       (M slowest, N fastest)
Flat:     data[i*S*N + s*N + n]
```

- `i` = local DOF index (0..M-1)
- `s` = space index (0..S-1)
- `n` = orbital index (0..N-1)

Two cell gather formats — selected by the multivector type passed to `copyFieldToCellWiseData`:

```
Collinear  (MultiVectorProductSpaceBlocked):
  numComponents = S*N,  cellLocalIds = spatial node indices (Σd_k entries)
  Output (C row-major): Σd_k × S*N   →  per cell: d_k × S*N
  BLAS:  S*N × d_k
  Spin-s block: ptr = xCell + s*N,  lda = S*N   (no copy, valid BLAS strided submatrix)

Non-collinear  (MultiVectorProductSpace):
  numComponents = N,  cellLocalIds = virtual spin-DOF indices i*S+s  (S*Σd_k entries)
  virtualId computed inline as spatialId * S + s — no separate spinAwareCellLocalIds array
  Output (C row-major): S*Σd_k × N  →  per cell: S*d_k × N
  BLAS:  N × S*d_k

Unpolarized  (MultiVector):
  numComponents = N,  cellLocalIds = spatial node indices (Σd_k entries)
  Output (C row-major): Σd_k × N   →  per cell: d_k × N
  BLAS:  N × d_k
```

---

### 0.2 Eigenvalues and Fractional Occupancy

Unified flat format for all cases:
```
std::vector<RealType> eigenValues           // size Nflattened = S*N
std::vector<RealType> fractionalOccupancy   // size Nflattened = S*N
Flat index: s*N + n
```

- **Unpolarized** (S=1): `Nflattened = N`, degenerates to existing format.
- **Collinear** (S=2): `eigenValues[s*N + n]` = eigenvalue of space-s orbital-n.
  Each spin channel has independent eigenvalues and occupancies:
  `fractionalOccupancy[0*N + n] ≠ fractionalOccupancy[1*N + n]` in general.
- **NonCollinear** (S=2): `eigenValues[s*N + n]` — only N are physically distinct
  (one eigenvalue per spinor). By construction `eigenValues[0*N+n] == eigenValues[1*N+n]`
  and `fractionalOccupancy[0*N+n] == fractionalOccupancy[1*N+n]` for all n.
  The flat `S*N` format is kept for uniformity; `FractionalOccupancyFunction` sets
  both s=0 and s=1 entries to the same value for non-collinear.

`RayleighRitzEigenSolver` blocked and coupled overloads both output flat
`std::vector<RealType>` of size `Nflattened` — no `std::vector<std::vector<RealType>>`.

---

### 0.3 Cell-wise Hamiltonian buffer

Owned by `KohnShamOperatorContextFE`. Same shape for Collinear and NonCollinear:

```
numCells × (S·d)²      row-major
```

Within one cell, the `(S·d) × (S·d)` block matrix is laid out as:

```
[ H_{00}  H_{01} ]     H_{s_in, s_out} occupies rows [s_in*d : (s_in+1)*d],
[ H_{10}  H_{11} ]                                    cols [s_out*d : (s_out+1)*d]

Flat offset of element (r, c) within cell k:
  k*(S*d)^2 + r*(S*d) + c

Leading dimension (lda/ldb) for BLAS calls: S*d   (shared for all three matrices X, H, Y)
```

Diagonal block `s` pointer arithmetic (for collinear GEMM):
```
H_s_ptr = H_cell_ptr + s*d*(S*d + 1)    // top-left of block (s,s)
ldb     = S*d                            // row stride — native BLAS lda parameter
```

Collinear: `H_{01} = H_{10} = 0`, only diagonal blocks `H_{00}`, `H_{11}` filled.
NonCollinear: all four blocks filled.
Unpolarized: `S=1`, degenerates to `numCells × d²` (existing layout, no change).

**Why not `numCells × S × S × d × d`?**
The spin-spin-outer layout would give flat offset `k*S²*d² + s_in*S*d² + s_out*d² + i*d + j`,
which is **not** a contiguous `(S·d)×(S·d)` matrix. The single non-collinear GEMM would
require a copy or a complex strided call. The `numCells × (S·d)²` layout avoids this —
both the full GEMM and the diagonal sub-GEMMs operate with the same `lda = S*d`.

---

### 0.4 Interpolated wavefunction (`QuadratureValuesContainer`)

After `FEBasisOperations::interpolate`, the QVC holds `Nflattened = S*N` components
per quadrature point. Layout within one cell (C contiguous cells):

```
numCells × Q × S × N      (numCells slowest, N fastest)
Flat: cell*Q*S*N + q*S*N + s*N + n
```

This matches the global eigenvector layout (`S` second-fastest, `N` fastest) so the
gather from `M × S × N` into the QVC is a contiguous block copy per cell.

---

### 0.5 Density

The `DensityCalculator` loop is the same for all cases — iterates over flat index
`sn = s*N + n` (0..Nflattened-1), reads `fractionalOccupancy[sn]` and the interpolated
wavefunction at `(cell, q, s, n)`. SpinMode controls only which output QVC components
are accumulated into.

**Collinear** — S scalar densities, one per spin channel:
```
QuadratureValuesContainer with S components per quad point
Layout: numCells × Q × S      (S fastest)
Flat:   cell*Q*S + q*S + s
ρ_s(cell, q) = Σ_n fractionalOccupancy[s*N+n] |ψ_{cell,q,s,n}|²
f_{0*N+n} ≠ f_{1*N+n} in general (independent spin channels)
```

**NonCollinear** — S×S density matrix per quad point:
```
QuadratureValuesContainer with S² components per quad point
Layout: numCells × Q × S × S      (s_col fastest)
Flat:   cell*Q*S² + q*S² + s_row*S + s_col
ρ_{s,s'}(cell, q) = Σ_n fractionalOccupancy[s*N+n] ψ*_{cell,q,s,n} ψ_{cell,q,s',n}
fractionalOccupancy[0*N+n] == fractionalOccupancy[1*N+n]  (same spinor occupancy)
```

**Unpolarized** — 1 scalar density (existing, unchanged):
```
QuadratureValuesContainer with 1 component per quad point
ρ(cell, q) = Σ_n fractionalOccupancy[n] |ψ_{cell,q,n}|²     (S=1)
```

---

### 0.6 Gradient of density

Same cell/quad structure as density, with an additional spatial dimension (3 Cartesian):

**Collinear:**
```
numCells × Q × S × 3      (3 fastest)
Flat: cell*Q*S*3 + q*S*3 + s*3 + alpha     (alpha = 0,1,2)
∇ρ_s(cell, q, alpha) = Σ_n f_n 2 Re[ψ*_{s,n} ∂_alpha ψ_{s,n}]
```

**NonCollinear:**
```
numCells × Q × S × S × 3      (3 fastest)
Flat: cell*Q*S²*3 + q*S²*3 + s_row*S*3 + s_col*3 + alpha
```

**Unpolarized** — existing layout, unchanged:
```
numCells × Q × 3
```

---

## 1. Goals and Constraints

Enable two storage patterns with **minimal forking**.

**Explicitly unchanged:**
- `ChebyshevFilteredEigenSolver` / `ChebyshevFilter` — internal batching logic untouched;
  correctness for spin is ensured by `KohnShamEigenSolver` passing `eigenVectorBatchSize=S*N`
- `FEBasisOperations::interpolate`
- `FEBasisOperations::computeCellWiseMatrices` — stays scalar-f, called multiple times by caller

**Modified (minimal changes only, existing logic untouched):**
- `LanczosExtremeEigenSolver` — `d_initialGuess` and constructor/`reinit` parameter changed
  from `Vector` to `MultiVector`; existing `Vector` callers unaffected (implicit upcast)
- `RayleighRitzEigenSolver` — existing `solve(MultiVector&)` extended with `dynamic_cast`
  dispatch internally; no new public overloads
- `KohnShamOperatorContextFE` — stores `d_spinMode`; owns H cell buffers; assembles via
  repeated scalar `computeCellWiseMatrices` calls; `apply` dispatches via `d_spinMode` switch
- `FECellWiseDataOperations` — typed overloads of `copyFieldToCellWiseData` /
  `addCellWiseDataToFieldData` as clean public API; separate named `computeAxCellWise*`
  functions called by ksdft based on `d_spinMode`
- `KohnShamDFT`, `DensityCalculator`, `ExchangeCorrelationFE`

**Dispatch design — three clear rules:**
1. **`ksdft/`** — `d_spinMode` is the sole dispatch mechanism in `apply`. No `dynamic_cast`,
   no `isBlockDiagonal` flag. `KohnShamOperatorContextFE` calls named functions directly
   based on `d_spinMode`.
2. **`linearAlgebra/`** — `dynamic_cast` on `eigenVectors` in `RayleighRitzEigenSolver::solve`.
   Works because `eigenVectors` is the original typed object passed by reference all the way
   down from `KohnShamEigenSolver`. `ChebyshevFilteredEigenSolver` is completely unchanged —
   its `d_XinBatch` is plain `MultiVector`; ksdft handles dispatch via `d_spinMode`.
3. **`basis/`** — spin-agnostic. `FEBasisOperations::interpolate` uses
   `numComponents = X.getNumberComponents() = S*N` — no `dynamic_cast`, no spin knowledge.
   `FECellWiseDataOperations` typed overloads exist as clean public API for callers with typed
   objects; they are not the dispatch mechanism in the `apply` hot path.

**Rule:** `linearAlgebra/` and `basis/` layers are physics-agnostic.

---

## 2. Class Hierarchy and Memory Layout

### 2.1 Class hierarchy

```
MultiVector
  └── MultiVectorProductSpace          (S=1: unpolarized, S=2: non-collinear)
        └── MultiVectorProductSpaceBlocked    (S=2: collinear)
```

- `MultiVectorProductSpace` with `S=1` covers the unpolarized case — no separate
  plain-`MultiVector` path needed for new code.
- `MultiVectorProductSpaceBlocked` inherits from `MultiVectorProductSpace` so the
  compiler picks the most-derived overload in `RayleighRitzEigenSolver::solve` and
  `MultiVectorOps::project` / `rotate`.

### 2.2 Unified memory layout

All classes use the **same axis order**:

```
M  (slowest)  ×  numSpaces  ×  numVectors  (fastest)
```

- `M`                  — `locallyOwnedSize()`, DOF count per MPI rank
- `numSpaces`          — product-space inner dimension (S=1 unpolarized, S=2 collinear/non-collinear)
- `numVectorsPerSpace` — number of vectors per space component (N)
- `Nflattened`         = `numSpaces × numVectorsPerSpace` ← what the base `MultiVector` sees as `numVectors()`

Data for DOF `i`, space `s`, vector `n` sits at flat offset `i*S*N + s*N + n`.

The **only difference** between the two classes is the RayleighRitz dispatch:
- `MultiVectorProductSpace`        — single ELPA call (unpolarized S=1, non-collinear S=2)
- `MultiVectorProductSpaceBlocked` — ELPA loop over S independent eigenproblems (collinear S=2)

H buffer shape (`numCells × (S·dofs)²`) is **identical** for both classes. `computeAxCellWise` is a single private method in `KohnShamOperatorContextFE` that dispatches on `d_spinMode` — the gather format and GEMM shape differ by spin mode (see §5). `RayleighRitz` dispatch differs: `MultiVectorProductSpaceBlocked` → ELPA loop; `MultiVectorProductSpace` → single ELPA.

---

## 3. New Classes in `src/linearAlgebra/`

### 3.1 `MultiVectorProductSpace`

Derives from `MultiVector` with `numVectors_base = numSpaces × numVectorsPerSpace`.
Covers unpolarized (S=1) and non-collinear (S=2).

```
Files to add:
  src/linearAlgebra/MultiVectorProductSpace.h
  src/linearAlgebra/MultiVectorProductSpace.t.cpp
```

```cpp
template <typename ValueType, utils::MemorySpace memorySpace>
class MultiVectorProductSpace : public MultiVector<ValueType, memorySpace>
{
public:
  MultiVectorProductSpace(
    std::shared_ptr<const utils::mpi::MPIPatternP2P<memorySpace>> mpiPatternP2P,
    std::shared_ptr<LinAlgOpContext<memorySpace>>                  linAlgOpContext,
    size_type                                                      numSpaces,          // S
    size_type                                                      numVectorsPerSpace, // N
    ValueType                                                      initVal = 0);

  size_type numSpaces()          const;   // S
  size_type numVectorsPerSpace() const;   // N
  // base numVectors() = S*N  (Nflattened)

private:
  size_type d_numSpaces;
  size_type d_numVectorsPerSpace;
};
```

### 3.2 `MultiVectorProductSpaceBlocked`

Derives from `MultiVectorProductSpace`. Identical layout and interface.
Differs only in that `RayleighRitzEigenSolver::solve` and `MultiVectorOps::project`
/ `rotate` pick the blocked overload (ELPA loop) via most-derived overload resolution.
Used for collinear (S=2).

```
Files to add:
  src/linearAlgebra/MultiVectorProductSpaceBlocked.h
  src/linearAlgebra/MultiVectorProductSpaceBlocked.t.cpp
```

```cpp
template <typename ValueType, utils::MemorySpace memorySpace>
class MultiVectorProductSpaceBlocked
  : public MultiVectorProductSpace<ValueType, memorySpace>
{
public:
  // Inherits constructor, numSpaces(), numVectorsPerSpace() unchanged.
  using MultiVectorProductSpace<ValueType, memorySpace>::MultiVectorProductSpace;
};
```

### 3.3 Inherited operations — no overrides needed

Both classes inherit all `MultiVector` operations operating on `Nflattened = S*N`
flat columns. No overrides are needed:

**`add`, `axpy`, scalar ops** — element-wise on all `Nflattened` entries.
Correct for both collinear and non-collinear as-is.

**`l2Norms()` / `lInfNorms()`** — returns `S*N` values, one per flat `(s,n)` column:
- Collinear: correct — S*N independent norms, one per spin-orbital.
- Non-collinear: returns per-spin-component norms, not per-spinor norm (true spinor
  norm = `sqrt(||ψ_{0,n}||² + ||ψ_{1,n}||²)`). However `ChebyshevFilter` uses these
  only for normalization/convergence checks — per-component norms are acceptable
  there and cause no correctness issue.

**`dot()`** — computes S*N independent dot products, one per flat column pair:
- Collinear: correct — S*N independent dot products.
- Non-collinear: the RayleighRitz projection requires
  `P_mn = Σ_s X[:,s*N+m]^H (HX)[:,s*N+n]` — a block-trace sum across s that the
  base `dot()` does NOT perform. This is why `MultiVectorOps::project` exists — it
  handles the coupled sum explicitly and is the only path used for the projection
  step. The base `dot()` is never called directly for RayleighRitz projection.

---

## 4. Unified H Buffer and Cell Gather

Both `MultiVectorProductSpace` and `MultiVectorProductSpaceBlocked` share:

**H cell buffer shape (owned by `KohnShamOperatorContextFE`):**
```
numCells × (S·dofs)²
```
Layout within one cell: `(S·dofs) × (S·dofs)` row-major, block-indexed as
`H_cell[s_in * dofs : (s_in+1)*dofs,  s_out * dofs : (s_out+1)*dofs]`.

**Cell gather → `N × (S·dofs)` (same for both classes):**
```
// X_cell[n, s*dofs + local_dof] = X_flat[global_dof * S*N + s*N + n]
// Gather: outer = n (0..N-1), middle = s (0..S-1), inner = local_dof (0..dofs-1)
// Output: N × (S·dofs) row-major buffer
```

**Cell scatter-back:** mirrors gather with `N × (S·dofs)` layout.

**H assembly in `KohnShamOperatorContextFE::reinit`:**

Each Hamiltonian component is constructed with `SpinMode` and encapsulates its own
spin structure. `getLocal()` always returns a `numCells × (S·dofs)²` buffer, fully
assembled. `KohnShamOperatorContextFE::reinit` is uniform — it just accumulates:

```cpp
std::fill(d_HCellBuffer.begin(), d_HCellBuffer.end(), 0);
for (auto& h : d_hamiltonianComponents)
  axpy(1.0, h.getLocal(), d_HCellBuffer);   // all same shape: numCells × (S·dofs)²
```

SpinMode is encapsulated inside each Hamiltonian component for H assembly. The operator
stores `d_spinMode` for the if/else dispatch in `computeAxCellWise` (collinear vs else-branch).

**What each component does internally in `getLocal()`:**

| Component | Spin structure | `computeCellWiseMatrices` (K) | Post-processing in `getLocal()` | Basis gather |
|---|---|---|---|---|
| `KineticFE`, `ElectrostaticLocalFE` | `d_potential` has no spin index — same for all s | K=1 → `numCells × dofs²` | Strided copy of `dofs×dofs` into each of the S diagonal blocks of `(S·dofs)²`; off-diagonal zero | 1 |
| `ExchangeCorrelationFE` (Collinear) | `d_potential` has S components per quad point | K=2 → `numCells × (S·dofs)²` fully assembled | None — output is already in final form | 1 |
| `ExchangeCorrelationFE` (NonCollinear) | `d_potential` has S² components per quad point | K=4 → `numCells × (S·dofs)²` fully assembled | None — output is already in final form | 1 |
| Any component (Unpolarized, S=1) | Degenerates: S=1 so `(S·dofs)²=dofs²` | K=1 → `numCells × dofs²` | None — diagonal copy is a no-op for S=1 | 1 |

### Unified `computeCellWiseMatrices` overload

`getBasisValuesInCellRange` is called inside `computeCellWiseMatrices` and is the
dominant cost shared across all spin blocks. The existing interface is extended to
accept a multi-component `QuadratureValuesContainer`. K (the number of QVC components)
fully encodes both the spin mode and the block layout — no extra parameters needed:

```cpp
// Single unified interface — K=1 recovers existing scalar behaviour:
// K=1 → unpolarized:   output numCells × dofs²,      lda=dofs,   offset 0
// K=2 → collinear:     output numCells × (2·dofs)²,  lda=2·dofs, diagonal blocks
// K=4 → non-collinear: output numCells × (2·dofs)²,  lda=2·dofs, all four blocks
void computeCellWiseMatrices(
    const QuadratureValuesContainer<f, MS>& fBatch,  // K components per quad point
    MemoryStorage<VT, MS>&                   cellMats); // size determined by K (see above)
```

Internal structure — S and all block offsets derived from K:
```
S = (K == 1) ? 1 : 2          // K=1 unpolarized, K=2 collinear, K=4 non-collinear
getBasisValuesInCellRange(...)  // once for all K blocks
for k in 0..K-1:
    // derive (s_in, s_out) from k:
    //   K=1: (0,0)
    //   K=2: s_in=s_out=k        (diagonal)
    //   K=4: s_in=k/2, s_out=k%2 (all blocks)
    offset = s_in * dofs * (S*dofs) + s_out * dofs
    gemm(basisVals, diag(fBatch_k), basisVals^T)
        → write into cellMats[cell] at offset, row-stride = S*dofs
```

**`fBatch` IS the V_xc QVC from `exc[ρ]` — same component layout, no reformatting.**
`ExchangeCorrelationFE::getLocal()` evaluates `exc[ρ]` → receives V_xc QVC from the
XC library → passes it directly as `fBatch`:

```
Unpolarized (K=1):
  density QVC:  numCells × Q × 1    [ρ]
  V_xc QVC:     numCells × Q × 1    [V_xc]              ← fBatch directly

Collinear (K=2):
  density QVC:  numCells × Q × 2    [ρ_↑, ρ_↓]
  V_xc QVC:     numCells × Q × 2    [V_xc^↑, V_xc^↓]   ← fBatch directly

NonCollinear (K=4):
  density QVC:  numCells × Q × 4    [ρ_↑↑, ρ_↑↓, ρ_↓↑, ρ_↓↓]
  V_xc QVC:     numCells × Q × 4    [V_xc^{↑↑}, …, V_xc^{↓↓}]  ← fBatch directly
```

The spin-block assembly is entirely inside `computeCellWiseMatrices` — `getLocal()`
just passes the V_xc QVC and receives the fully assembled `numCells × (S·dofs)²` buffer.

---

## 5. `FECellWiseDataOperations` — typed overloads replace raw pointer API

```
File modified:
  src/basis/FECellWiseDataOperations.h / .cpp / DeviceKernels
```

### Gather API — typed overloads, raw pointer implementations removed

`copyFieldToCellWiseData` and `addCellWiseDataToFieldData` are overloaded on the
multivector type. The type encodes gather strategy at compile time — no runtime
branching, no extra spin parameters, no `spinAwareCellLocalIds` array.

```cpp
// ── Unpolarized (MultiVector, S=1) ─────────────────────────────────────────
// Existing logic: numComponents=N, spatial node indices, totalCellDofs=Σd_k
// Output BLAS: N × d_k per cell
static void copyFieldToCellWiseData(
  const MultiVector<VT, MS>&  X,
  const size_type*             cellLocalIdsStartPtr,
  const size_type              totalCellDofs,
  VT*                          cellWiseStorage);

// ── Collinear (MultiVectorProductSpaceBlocked) ──────────────────────────────
// Spatial-flat gather: numComponents=S*N, spatial node indices, totalCellDofs=Σd_k
// Output BLAS: S*N × d_k per cell
// Spin-s block: ptr = xCell + s*N,  lda = S*N  (valid BLAS strided submatrix, no copy)
static void copyFieldToCellWiseData(
  const MultiVectorProductSpaceBlocked<VT, MS>&  X,
  const size_type*                                cellLocalIdsStartPtr,
  const size_type                                 totalCellDofs,        // Σd_k
  VT*                                             cellWiseStorage);

// ── Non-collinear (MultiVectorProductSpace) ─────────────────────────────────
// Spin-aware gather: numComponents=N, virtual DOF index i*S+s computed inline
// cellLocalIdsStartPtr unchanged (spatial indices); totalSpinDofs = S*Σd_k
// Output BLAS: N × S*d_k per cell
// No spinAwareCellLocalIds array — virtualId = spatialId * S + s computed per thread
static void copyFieldToCellWiseData(
  const MultiVectorProductSpace<VT, MS>&  X,
  const size_type*                         cellLocalIdsStartPtr,   // spatial, unchanged
  const size_type                          totalCellDofs,           // Σd_k (not S*Σd_k)
  VT*                                      cellWiseStorage);
```

Symmetric `addCellWiseDataToFieldData` overloads follow the same three signatures.

**All raw pointer overloads (the existing `(const ValueType* data, size_type numComponents, ...)`
signatures) are removed.** Every caller passes a typed multivector object.

### Internal kernel logic per overload

| Overload | `numComponents` | DOF loop iterations | Address formula |
|---|---|---|---|
| `MultiVector` | `N` | `Σd_k` | `data[spatialId * N + n]` |
| `MultiVectorProductSpaceBlocked` | `S*N` | `Σd_k` | `data[spatialId * S*N + comp]` |
| `MultiVectorProductSpace` | `N` | `S * Σd_k` (inner loop over s) | `data[(spatialId*S + s) * N + n]` |

The non-collinear kernel loops `s = 0..S-1` and writes rows `s*d_k...(s+1)*d_k - 1`
of the output. `S = X.numSpaces()` is extracted from the multivector object — no
separate parameter.

### `computeAxCellWise` — single private method in `KohnShamOperatorContextFE`, one if/else on `d_spinMode`

`computeAxCellWise` is a private method of `KohnShamOperatorContextFE`. It reads
`d_spinMode` directly — no spin parameter at the call site, no named forks.
`FECellWiseDataOperations` provides only the gather/scatter primitives.

Collinear is the only special case — it exploits block-diagonal H to avoid wasted FLOPs.
Unpolarized and non-collinear share the same else-branch: spin-aware gather with S=1
degenerates exactly to the existing spatial gather (`virtualId = spatialId*1+0 = spatialId`,
H_cell is `d_k × d_k`, GEMM is identical to the existing unpolarized path).

```cpp
// KohnShamOperatorContextFE::apply
computeAxCellWise(X, Y);   // no spin params — d_spinMode is a member

// KohnShamOperatorContextFE::computeAxCellWise (private)
void computeAxCellWise(const MultiVector<VT,MS>& X, MultiVector<VT,MS>& Y)
{
  if (d_spinMode == SpinMode::Collinear) {
    // spatial-flat gather: numComponents=S*N → xCell BLAS S*N × d_k
    // ONE gemmStridedVarBatched(S*numCells): exploit block-diagonal H, no wasted FLOPs
  }
  else {
    // spin-aware gather: numComponents=N, virtualId=spatialId*S+s → xCell BLAS N × S*d_k
    // ONE gemmStridedVarBatched(numCells): full S*d_k × S*d_k H
    // S=1 unpolarized: degenerates identically to existing path
    // S=2 non-collinear: full off-diagonal H blocks
  }
}
```

**else-branch (Unpolarized S=1 and NonCollinear S=2) — ONE `gemmStridedVarBatched(numCells)`:**

```
gemmStridedVarBatched(batchCount = numCells,
  m[k] = N,     n[k] = S*d_k,  k[k] = S*d_k,
  A[k] = xCell_k,   lda[k] = N,
  B[k] = H_cell_k,  ldb[k] = S*d_k,
  C[k] = yCell_k,   ldc[k] = N,
  alpha=1, beta=0)
```

S=1: `S*d_k = d_k`, H_cell is `d_k × d_k` — identical to existing unpolarized GEMM.
S=2: `S*d_k = 2*d_k`, full `2*d_k × 2*d_k` H — FLOPs: 8·N·d_k²

**Collinear branch — ONE `gemmStridedVarBatched(S×numCells)`:**

```
gemmStridedVarBatched(batchCount = S * numCells,
  m[b] = N,    n[b] = d_k,   k[b] = d_k,
  A[b] = xCell_flat_k + s*N,          lda[b] = S*N,
  B[b] = H_cell_k + s*d_k*(S*d_k+1),  ldb[b] = S*d_k,
  C[b] = yCell_flat_k + s*N,          ldc[b] = S*N,
  alpha=1, beta=0)
```

FLOPs per cell k: 4·N·d_k² (S=2) — diagonal H blocks only, no wasted FLOPs

---

## 5a. `computeAxCellWiseOptimized` — Non-Local PSP with Spin

`computeAxCellWiseOptimized` is a **separate private method** of `KohnShamOperatorContextFE`
with its own `if/else` on `d_spinMode` — it does not call `computeAxCellWise`. Both
routes share the same dispatch pattern but differ structurally: the optimized route
interleaves non-local PSP steps between the gather and the H_cell GEMM, so the gather
cannot be owned by the GEMM step.

The spatial-flat gather (step 1) is always done first — non-local PSP requires it
regardless of spin mode. The H_cell GEMM (step 5) then has its own if/else.

### Full flow in `computeAxCellWiseOptimized`

```
1. spatialFlatGather(X.data(), S*N, cellLocalIds, totalCellDofs, xCellValues_flat)
       → xCellValues_flat  BLAS S*N × d_k
       [always spatial-flat: C is spatial, S*N cols treated independently]

2. applyCconjtransOnX(cellRange, xCellValues_flat)
       → accumulates d_CX  (S*N × numProj)          [no change]

   [loop over cell blocks complete]

3. applyAllReduceOnCconjtransX()                    [no change]
4. applyVOnCconjtransX()                            [no change for non-SOC]

   [second cell loop]

5. H_cell GEMM — own if/else on d_spinMode:

   if (d_spinMode == SpinMode::Collinear):
     reuse xCellValues_flat from step 1 (lda=S*N offset per spin block)
     ONE gemmStridedVarBatched(S×numCells); m=N, n=d_k, k=d_k

   else (Unpolarized / NonCollinear):
     NonCollinear: additional spinAwareGather → xCellValues_spin BLAS N × S*d_k
     Unpolarized:  S=1 → spatial-flat = spin-aware; reuse xCellValues_flat directly
     ONE gemmStridedVarBatched(numCells); m=N, n=S*d_k, k=S*d_k

6. applyCOnVCconjtransX(cellRange, yCellValues_flat)
       → adds C*V*d_CX to yCellValues_flat          [no change]

7. spatialFlatScatter(yCellValues_flat, S*N, cellLocalIds, totalCellDofs, Y.data())
       [no change to kernel]
```

### Why `AtomCenterNonLocalOpContextFE` requires zero changes (non-SOC)

`cellWiseGEMM` always uses `mSizes = numVecs`. The projector `C_{p,j}` is purely
spatial — no spin index. Setting `numVecs = S*N` makes it treat all `S*N` spin-orbital
columns as independent vectors contracted against the same `C`. Spin channels never
couple through `C` or the diagonal `V`:

```
d_CX[p, s*N+n]  = Σ_j C_{p,j} * X[DOF_j, s, n]   // correct for all (s,n) simultaneously
V * d_CX         →  scalar multiply per projector    // same V for all s (non-SOC)
Y[DOF_j, s, n] += Σ_p C_{p,j} * V_p * d_CX[p, s*N+n]  // correct scatter
```

Only change in `computeAxCellWiseOptimized`: call `reinitCX(S*N)` instead of
`reinitCX(numVecs)` (where `numVecs` was previously N).

### Scratch buffer sizing

```cpp
xCellValues_flat:  cellBlockSize × S*N × d_max    // same as current xCellValues with numVecs=S*N
yCellValues_flat:  cellBlockSize × S*N × d_max    // same as current yCellValues with numVecs=S*N
```

No additional buffers. The two existing scratch buffers are sufficient — the H_cell
GEMM writes its result directly into `yCellValues_flat` via strided submatrix access.

### SOC extension (future)

Only `applyVOnCconjtransX` needs modification. `d_CX` is restructured as
`S × N × numProj` and V becomes a `S × S` matrix per projector:
```
d_CX_out[s, n, p] = Σ_{s'} V_{s, s', p} * d_CX[s', n, p]
```
Everything else (`applyCconjtransOnX`, `applyCOnVCconjtransX`, gather/scatter) is
unchanged even for SOC.

---

## 6. How `FEBasisOperations` Changes

### 6.1 `interpolate` — **no change, spin-agnostic**

Basis functions `φ_j(r)` carry no spin index — `interpolate` is a purely spatial operation.
`copyFieldToCellWiseData` is called with `numComponents = X.getNumberComponents() = S*N`,
treating all `S*N` orbital columns as independent. No `dynamic_cast`, no spin knowledge.
`QuadratureValuesContainer` allocated with `Nflattened = S*N` components at call site.
Works identically for unpolarized, collinear, and non-collinear — **zero changes**.

### 6.2 `computeCellWiseMatrices` — **one new unified overload** (see §4)

Existing scalar overload (K=1) unchanged. New unified overload accepts K-component
QVC (`K=1,2,4`), computes basis values once, writes all K spin-block results directly
into the `numCells × (S·dofs)²` output buffer. K encodes the spin mode internally —
no extra parameters. See §4 for full interface and block-offset derivation.

---

## 7. Rayleigh-Ritz for Product Spaces

`ChebyshevFilteredEigenSolver` is **not modified**. It calls `ChebyshevFilter` then
`RayleighRitzEigenSolver::solve(MultiVector&)` — the existing signature. Because the
static type at that call site is `MultiVector&`, compile-time overload resolution cannot
select derived-type overloads. Dispatch must therefore happen at **runtime** via
`dynamic_cast` inside `RayleighRitzEigenSolver::solve`.

### Call chain

```
KohnShamEigenSolver::solve(H, BInv, X, eigenValues, ...)
  → ChebyshevFilteredEigenSolver::solve(H, BInv, X, ...)   // unchanged, X seen as MultiVector&
      → ChebyshevFilter(H, BInv, X, ...)                   // unchanged, Nflattened cols
      → RayleighRitzEigenSolver::solve(H, eigenValues, X, ...)
          // same MultiVector& signature; dynamic_cast inside selects path:
          // MultiVectorProductSpaceBlocked* → blocked/collinear ELPA loop
          // MultiVectorProductSpace*        → coupled/non-collinear single ELPA
          // else                            → existing scalar path (plain MultiVector)
```

### `RayleighRitzEigenSolver::solve` — `dynamic_cast` dispatch, no new public overloads

The existing `solve(const OpContext&, std::vector<RealType>&, MultiVector<VT,MS>&, bool)`
signature is kept unchanged. No private helper methods (`d_solveBlocked`,
`d_solveCoupled`) are needed — after the `dynamic_cast`, the correctly-typed reference
is passed directly to `MultiVectorOps` static functions, which pick the right
specialisation at compile time. The branches are inline blocks inside `solve`:

```cpp
EigenSolverError solve(const OpContext& A, std::vector<RealType>& eigenValues,
                       MultiVector<VT,MS>& X, bool computeEigenVectors)
{
    // Check most-derived first (Blocked ⊂ ProductSpace ⊂ MultiVector)
    if (auto* Xb = dynamic_cast<MultiVectorProductSpaceBlocked<VT,MS>*>(&X)) {
        // compiler picks Blocked specialisation — ELPA loop over s=0..S-1
        std::vector<ScaLAPACKMatrix<VT>> Ps(Xb->numSpaces(), ...);
        MultiVectorOps::project(A, *Xb, Ps, *d_elpaScala,
                                *d_XinBatch, *d_XoutBatch, d_scratchSBlock,
                                d_eigenVecBatchSize);
        for (size_type s = 0; s < Xb->numSpaces(); ++s) {
            elpa_eigenvectors(..., Ps[s]..., eigenValues_s...);
            // fill eigenValues[s*N + n]
        }
        if (computeEigenVectors)
            MultiVectorOps::rotate(*Xb, Qs, *d_elpaScala,
                                   d_scratchRotBlock, d_scratchRotMatBlock);
        return success;
    }

    if (auto* Xp = dynamic_cast<MultiVectorProductSpace<VT,MS>*>(&X)) {
        // compiler picks ProductSpace specialisation — single ELPA call
        ScaLAPACKMatrix<VT> P(...);
        MultiVectorOps::project(A, *Xp, P, *d_elpaScala,
                                *d_XinBatch, *d_XoutBatch, d_scratchSBlock,
                                d_eigenVecBatchSize);
        elpa_eigenvectors(..., P..., eigenValues...);
        if (computeEigenVectors)
            MultiVectorOps::rotate(*Xp, Q, *d_elpaScala,
                                   d_scratchRotBlock, d_scratchRotMatBlock);
        return success;
    }

    // existing scalar path — plain MultiVector, entirely unchanged
    ...
}
```

`dynamic_cast` cost is negligible — called once per SCF RayleighRitz step.

**No copy for spin-s block access (collinear):** Inside `MultiVectorOps::project`
(Blocked specialisation), spin-s columns are at positions `[s*N, (s+1)*N)`.
`computeXTransOpX` receives a raw pointer with explicit `lda`:

```cpp
ValueType* Xs_ptr = Xb.data() + s * Xb.numVectorsPerSpace();
size_type  lda    = Xb.numVectors();   // = S*N, true row stride — NOT N
// computeXTransOpX(Xs_ptr, M, N, lda, ...) — no copy into contiguous temp
```

---

## 8. MultiVectorOps `src/linearAlgebra/`

### Motivation: consolidate existing scattered functions

`project`, `rotate`, and `orthonormalize` are not written from scratch. They already exist
as private / internal functions, split across three files:

| Existing function | Lives in | What it does |
|---|---|---|
| `computeXTransOpX` | `RayleighRitzEigenSolver.t.cpp` | `project`: X^H Op X, batched |
| `fillParallelOverlapMatrix` | `ElpaScalapackOperations.t.cpp` | `project` overlap (no Op) |
| `subspaceRotation` | `ElpaScalapackOperations.t.cpp` | `rotate`: X ← X·Q |
| orthonormalization body | `OrthonormalizationFunctions.t.cpp` | `orthonormalize` |

Move these into `MultiVectorOps` as the canonical location. `RayleighRitzEigenSolver`,
`OrthonormalizationFunctions`, and the new blocked overloads all call the same
`MultiVectorOps` implementations — no logic duplication.

**The one required modification** to `subspaceRotation` and `computeXTransOpX`:
add an explicit `lda` parameter (defaulting to `N`). Currently both hardcode `lda = N`
(e.g., `X + idof * N` in `subspaceRotation`; `numVec` as the GEMM `lda` in
`computeXTransOpX`). With an explicit `lda`, the blocked overload passes `lda = S*N`
and accesses only the spin-s columns — no copy, same kernel.

```
Files to add:
  src/linearAlgebra/MultiVectorOps.h
  src/linearAlgebra/MultiVectorOps.t.cpp

Files modified (existing logic moved, not rewritten):
  src/linearAlgebra/ElpaScalapackOperations.t.cpp
    ← subspaceRotation: add lda parameter (default N); body unchanged
    ← fillParallelOverlapMatrix: add lda parameter (default N); body unchanged
  src/linearAlgebra/RayleighRitzEigenSolver.t.cpp
    ← computeXTransOpX: add lda parameter (default numVec); body unchanged
    ← solve(): replace internal calls with MultiVectorOps::project / rotate
  src/linearAlgebra/OrthonormalizationFunctions.t.cpp
    ← body moved to MultiVectorOps::orthonormalize; thin wrapper remains
```

`MultiVectorOps` is a **stateless class of static functions**. All scratch is owned
by the caller (`RayleighRitzEigenSolver` already manages scratch via `MultivectorScratch`)
and passed in explicitly — no internal allocation, consistent with the `blasLapack`
pattern. Dispatch is **compile-time via template specialisation** on the multivector type.
`dynamic_cast` is NOT inside `MultiVectorOps` — it is done once in
`RayleighRitzEigenSolver::solve` to unlock the type; after that, the correctly-typed
reference is passed to the static functions.

```cpp
class MultiVectorOps {
public:
    // ---------- project ----------

    // Blocked specialisation (collinear): S independent N×N projected matrices.
    // Loop s=0..S-1: Xs_ptr = X.data()+s*N, lda=S*N → computeXTransOpX, no copy.
    template <typename VTO, typename VTOp, utils::MemorySpace MS>
    static void project(
      const OperatorContext<VTO,VTOp,MS>&                              Op,
      MultiVectorProductSpaceBlocked<VTOp,MS>&                         X,
      std::vector<ScaLAPACKMatrix<scalar_type<VTO,VTOp>>>&             Ps,   // S N×N matrices
      const ElpaScalapackManager&                                      elpa,
      MultiVector<VTOp,MS>&                                            scratchXin,
      MultiVector<VTOp,MS>&                                            scratchXout,
      MemoryStorage<scalar_type<VTO,VTOp>,MS>&                         scratchSBlock,
      size_type                                                         batchSize = 0);

    // Coupled specialisation (non-collinear / unpolarized): single S*N×S*N matrix.
    // computeXTransOpX(X.data(), M, S*N, lda=S*N, Op, P) — no copy.
    template <typename VTO, typename VTOp, utils::MemorySpace MS>
    static void project(
      const OperatorContext<VTO,VTOp,MS>&               Op,
      MultiVectorProductSpace<VTOp,MS>&                 X,
      ScaLAPACKMatrix<scalar_type<VTO,VTOp>>&           P,    // single S*N×S*N matrix
      const ElpaScalapackManager&                       elpa,
      MultiVector<VTOp,MS>&                             scratchXin,
      MultiVector<VTOp,MS>&                             scratchXout,
      MemoryStorage<scalar_type<VTO,VTOp>,MS>&          scratchSBlock,
      size_type                                         batchSize = 0);

    // Base (plain MultiVector): existing scalar path unchanged.
    template <typename VTO, typename VTOp, utils::MemorySpace MS>
    static void project(
      const OperatorContext<VTO,VTOp,MS>&               Op,
      MultiVector<VTOp,MS>&                             X,
      ScaLAPACKMatrix<scalar_type<VTO,VTOp>>&           P,
      const ElpaScalapackManager&                       elpa,
      MultiVector<VTOp,MS>&                             scratchXin,
      MultiVector<VTOp,MS>&                             scratchXout,
      MemoryStorage<scalar_type<VTO,VTOp>,MS>&          scratchSBlock,
      size_type                                         batchSize = 0);

    // ---------- rotate ----------

    // Blocked: loop s, subspaceRotation(X.data()+s*N, M, N, lda=S*N, Qs[s]).
    // Scratch temp is M×N only, reused across s — S× smaller than coupled.
    template <typename VT, utils::MemorySpace MS>
    static void rotate(
      MultiVectorProductSpaceBlocked<VT,MS>&            X,
      const std::vector<ScaLAPACKMatrix<VT>>&           Qs,   // S N×N matrices
      const ElpaScalapackManager&                       elpa,
      MemoryStorage<VT,MS>&                             scratchRotBlock,   // M×N temp
      MemoryStorage<VT,MS>&                             scratchRotMatBlock);

    // Coupled: subspaceRotation(X.data(), M, S*N, lda=S*N, Q).
    // One M×S*N scratch temp (unavoidable — in-place X=X*Q always needs output buffer).
    template <typename VT, utils::MemorySpace MS>
    static void rotate(
      MultiVectorProductSpace<VT,MS>&                   X,
      const ScaLAPACKMatrix<VT>&                        Q,
      const ElpaScalapackManager&                       elpa,
      MemoryStorage<VT,MS>&                             scratchRotBlock,   // M×S*N temp
      MemoryStorage<VT,MS>&                             scratchRotMatBlock);

    // Base: existing scalar path unchanged.
    template <typename VT, utils::MemorySpace MS>
    static void rotate(
      MultiVector<VT,MS>&                               X,
      const ScaLAPACKMatrix<VT>&                        Q,
      const ElpaScalapackManager&                       elpa,
      MemoryStorage<VT,MS>&                             scratchRotBlock,
      MemoryStorage<VT,MS>&                             scratchRotMatBlock);

    // ---------- orthonormalize ----------

    // Same three specialisations (Blocked / ProductSpace / MultiVector).
    // Scratch: overlap ScaLAPACKMatrix + Cholesky temp — all passed in by caller.
    template <typename VT, utils::MemorySpace MS>
    static void orthonormalize(
      MultiVectorProductSpaceBlocked<VT,MS>&            X,
      const ElpaScalapackManager&                       elpa,
      /* scratch: */ ScaLAPACKMatrix<VT>&               scratchOverlap,
      MemoryStorage<VT,MS>&                             scratchSBlock);

    template <typename VT, utils::MemorySpace MS>
    static void orthonormalize(
      MultiVectorProductSpace<VT,MS>&                   X,
      const ElpaScalapackManager&                       elpa,
      ScaLAPACKMatrix<VT>&                              scratchOverlap,
      MemoryStorage<VT,MS>&                             scratchSBlock);

    template <typename VT, utils::MemorySpace MS>
    static void orthonormalize(
      MultiVector<VT,MS>&                               X,
      const ElpaScalapackManager&                       elpa,
      ScaLAPACKMatrix<VT>&                              scratchOverlap,
      MemoryStorage<VT,MS>&                             scratchSBlock);
};
```

**Call flow from `RayleighRitzEigenSolver`:**

```cpp
// ONE dynamic_cast in solve() — inline branches, no helper methods
if (auto* Xb = dynamic_cast<MultiVectorProductSpaceBlocked<VT,MS>*>(&X)) {
    // compiler picks Blocked specialisation at compile time
    MultiVectorOps::project(Op, *Xb, Ps, elpa,
                            d_scratchXin, d_scratchXout, d_scratchSBlock);
    MultiVectorOps::rotate (*Xb, Qs, elpa,
                            d_scratchRotBlock, d_scratchRotMatBlock);
}
if (auto* Xp = dynamic_cast<MultiVectorProductSpace<VT,MS>*>(&X)) {
    // compiler picks ProductSpace specialisation at compile time
    MultiVectorOps::project(Op, *Xp, P, elpa,
                            d_scratchXin, d_scratchXout, d_scratchSBlock);
    MultiVectorOps::rotate (*Xp, Q, elpa,
                            d_scratchRotBlock, d_scratchRotMatBlock);
}
```

`RayleighRitzEigenSolver` owns all scratch (as it already does via `MultivectorScratch`)
and passes it through. `MultiVectorOps` is entirely stateless — no allocations.

---

## 8a. No-Copy Audit — All Data Movement Points

Every place where spin-block data is accessed is classified below.
Goal: no intermediate contiguous copy of a spin-s block; pointer arithmetic + explicit `lda` throughout.

| Location | Copy needed? | Reason / mechanism |
|---|---|---|
| **`MultiVectorOps::project` blocked** | No | Static specialisation; blocked loop uses `Xs_ptr=data+s*N, lda=S*N` — valid BLAS strided submatrix; scratch passed by caller |
| **`MultiVectorOps::project` coupled/scalar** | No | Full M×S*N buffer; scratch passed by caller |
| **`MultiVectorOps::rotate` coupled/scalar** | One M×S*N temp (unavoidable) | In-place X=X*Q always needs output buffer; passed as `scratchRotBlock` |
| **`MultiVectorOps::rotate` blocked** | One M×N temp, reused across s | S× smaller than coupled; same `scratchRotBlock` reused each s iteration |
| **Orthonormalization** (all specialisations) | No | Blocked: `Xs_ptr + lda` trick; all scratch passed by caller |
| **`ChebyshevFilter` scratch** | No | `eigenVectorBatchSize=S*N` → batch IS the full spin-coupled multivector; `stridedBlockCopy` copies all S*N columns in one shot; H applied via `d_spinMode` switch in `KohnShamOperatorContextFE::apply` — no spin-block extraction, no type inspection of batch buffer |
| **`computeAxCellWise` collinear branch** | No | `gemmStridedVarBatched` reads X_s via `ptr+s*N, lda=S*N` — pointer arithmetic within the cell buffer |
| **`computeAxCellWise` else-branch (unpolarized/non-collinear)** | No | Single GEMM on full N×S*d_k cell buffer; S=1 degenerates to existing |
| **Cell gather (`vectorToCell`) collinear** | Necessary layout transform | M×S×N → S*N×d_k (BLAS); spatial-flat, `copyFieldToCellWiseData(Blocked)` |
| **Cell gather (`vectorToCell`) non-collinear** | Necessary layout transform | M×S×N → N×S*d_k (BLAS); spin-aware, `copyFieldToCellWiseData(ProductSpace)`, virtualId=spatialId*S+s inline |
| **Cell scatter (`cellToVector`)** | Necessary layout transform | Mirrors gather; typed `addCellWiseDataToFieldData` overload |
| **`getLocal()` spin-independent (KineticFE etc.)** | No intermediate | `dofs×dofs` result placed into diagonal block via strided block-copy: `dst_ptr = H_cell + s*dofs*(S*dofs+1)`, `ldb=S*dofs` |
| **`getLocal()` XC non-collinear** | No intermediate | Each `dofs×dofs` block placed at `H_cell + s_in*dofs*(S*dofs) + s_out*dofs`, `ldb=S*dofs` |
| **`distributeParentToChild/Child`** | No | Takes `MultiVector&`; blockSize=S*N; flat buffer — no spin-block extraction |
| **`interpolate`** | No | Works on full Nflattened=S*N columns; each DOF's S*N values contiguous |
| **`LanczosExtremeEigenSolver`** | No | Initial guess is `MultiVectorProductSpace(S, N=1)`; Lanczos applies H to S-column multivector without spin-block extraction |

**Rule encoded in `MultiVectorOps` blocked overloads:**
```cpp
// Spin-s block: pointer into X without copy.
// lda = X.numVectors() (= S*N), NOT X.numVectorsPerSpace() (= N).
const VT* Xs = X.data() + s * X.numVectorsPerSpace();
size_type lda = X.numVectors();
```
Any future use of spin-s subblock data should follow this pattern.

---

## 9. `KohnShamEigenSolver` — product-space dispatch

`KohnShamEigenSolver` constructs the right multivector type based on `SpinMode` and
constructs `ChebyshevFilteredEigenSolver` with `eigenVectorBatchSize = S*N` for spin
cases. The type of `X` drives all downstream dispatch automatically.

```cpp
// Unpolarized (S=1):
const size_type S = 1;
MultiVectorProductSpace<VT, MS> X(mpiPattern, ctx, /*numSpaces=*/S, N);
// batchSize = N for unpolarized — existing behaviour unchanged
auto chebyshevSolver = ChebyshevFilteredEigenSolver(..., /*eigenVectorBatchSize=*/N, ...);
chebyshevSolver.solve(H, BInv, X, eigenValues, ...);   // → RayleighRitz coupled overload

// NonCollinear (S=2):
const size_type S = 2;
MultiVectorProductSpace<VT, MS> X(mpiPattern, ctx, /*numSpaces=*/S, N);
// batchSize = S*N: full spin-coupled vector processed at once by ChebyshevFilter
auto chebyshevSolver = ChebyshevFilteredEigenSolver(..., /*eigenVectorBatchSize=*/S*N, ...);
chebyshevSolver.solve(H, BInv, X, eigenValues, ...);   // → RayleighRitz coupled overload

// Collinear (S=2):
const size_type S = 2;
MultiVectorProductSpaceBlocked<VT, MS> X(mpiPattern, ctx, /*numSpaces=*/S, N);
// batchSize = S*N: same reason — operator must see both spin channels to select H_ss block
auto chebyshevSolver = ChebyshevFilteredEigenSolver(..., /*eigenVectorBatchSize=*/S*N, ...);
chebyshevSolver.solve(H, BInv, X, eigenValues, ...);   // → RayleighRitz blocked overload (ELPA loop)
```

### Why `eigenVectorBatchSize = S*N` is required for spin

`ChebyshevFilter` calls `A.apply(X_batch, Y_batch)` where `X_batch` is the batch buffer
(`d_XinBatch`), a plain `MultiVector` allocated with `eigenVectorBatchSize` columns.
`stridedBlockCopy` itself is mechanically correct — it copies the right columns.
The problem is downstream:

- **Non-collinear**: H has off-diagonal spin blocks coupling spin-0 and spin-1 columns.
  A batch with fewer than `S*N` columns is missing one spin channel → filtered vector
  is wrong.
- **Collinear**: H is block-diagonal. `d_XinBatch` is a plain `MultiVector` — but
  `KohnShamOperatorContextFE::apply` dispatches via `d_spinMode`, not by inspecting X.
  With `eigenVectorBatchSize = S*N` the full spin-coupled vector is always passed, so
  the collinear path correctly applies both H_00 and H_11 blocks.

Setting `eigenVectorBatchSize = S*N` makes the "batch" exactly the full spin-coupled
multivector — `stridedBlockCopy` copies all S*N columns in one shot (trivially correct),
and `A.apply` receives a vector where the spin structure is preserved.

**`ChebyshevFilteredEigenSolver` is not modified.** Only `KohnShamEigenSolver` changes
the `eigenVectorBatchSize` argument passed at construction time.

No spin logic, no explicit ELPA calls, no `MultiVectorOps` calls in `KohnShamEigenSolver`
— everything is driven by the multivector type.

---

## 10. Summary Table

| Aspect | Unpolarized | Collinear | NonCollinear |
|---|---|---|---|
| MultiVector type | `MultiVectorProductSpace` (S=1) | `MultiVectorProductSpaceBlocked` (S=2) | `MultiVectorProductSpace` (S=2) |
| H buffer shape | `numCells × dofs²` | `numCells × (S·dofs)²` (off-diag zero) | `numCells × (S·dofs)²` (full) |
| `computeCellWiseMatrices` calls | 1 | S | S² |
| Cell gather format (BLAS) | `N × d_k` | `S*N × d_k` (spatial-flat) | `N × S*d_k` (spin-aware, virtual DOF `i*S+s`) |
| Cell GEMM path | else-branch of `computeAxCellWise` (numCells batched) | if-branch of `computeAxCellWise` (S×numCells batched) | else-branch of `computeAxCellWise` (numCells batched) |
| FLOPs per cell (S=2) | `N·dofs²` (S=1 degenerate) | `2·N·dofs²` (diag blocks only) | `4·N·dofs²` (full H) |
| Dispatch in `apply` | `d_spinMode` if/else (else-branch) | `d_spinMode` if/else (if-branch) | `d_spinMode` if/else (else-branch) |
| Dispatch in RayleighRitz | `dynamic_cast` on `eigenVectors` | `dynamic_cast` on `eigenVectors` | `dynamic_cast` on `eigenVectors` |
| `interpolate` | spin-agnostic, numComponents=S*N | spin-agnostic, numComponents=S*N | spin-agnostic, numComponents=S*N |
| ELPA calls per SCF | 1 | S (loop) | 1 |

---

## 11. Complete File Inventory

### New files

```
src/linearAlgebra/
  MultiVectorProductSpace.h
  MultiVectorProductSpace.t.cpp
  MultiVectorProductSpaceBlocked.h
  MultiVectorProductSpaceBlocked.t.cpp
  MultiVectorOps.h
  MultiVectorOps.t.cpp
```

No `MultiVectorOpsKernels` needed — `MultiVectorOps` is a thin static wrapper over
existing functions (`computeXTransOpX`, `subspaceRotation`, existing `blasLapack`
routines) with only the `lda` parameter addition. New kernels are in
`FECellWiseDataOperations` (gather/scatter) and Hamiltonian components (`getLocal`
block-copy), not in `linearAlgebra/`.

### Files modified (additions only, existing logic untouched)

```
src/basis/FEBasisOperations.h / .t.cpp
  ← computeCellWiseMatrices: new batched overload (K f components, writes directly
    into numCells×(S·dofs)² buffer at blockOffsets[k]; basis values gathered once)
  ← existing scalar overload unchanged

src/basis/FECellWiseDataOperations.h / .cpp / DeviceKernels
  ← raw pointer overloads of copyFieldToCellWiseData / addCellWiseDataToFieldData REMOVED
  ← three typed overloads added as clean public API: MultiVector (unchanged logic),
    MultiVectorProductSpaceBlocked (spatial-flat, numComponents=S*N),
    MultiVectorProductSpace (spin-aware, numComponents=N, virtualId=spatialId*S+s inline)
  ← gather/scatter primitives only (typed public overloads + internal spatialFlatGather /
    spinAwareGather helpers); no computeAxCellWise* functions here

src/ksdft/KohnShamOperatorContextFE.h / .t.cpp
  ← SpinMode enum; stores d_spinMode, d_S, d_N at construction
  ← unified numCells×(S·dofs)² H buffer
  ← reinit: zero-fills H buffer then axpy-accumulates fully-assembled numCells×(S·dofs)²
    buffers returned by each component's getLocal() (block-copy lives inside getLocal())
  ← apply calls single private computeAxCellWise(X, Y); one if/else on d_spinMode:
      if Collinear   → spatial-flat gather + S×numCells GEMM (diag H blocks)
      else           → spin-aware gather + numCells GEMM (full H; S=1 degenerates to existing)
  ← no named spin forks, no isBlockDiagonal parameter anywhere

src/ksdft/KohnShamEigenSolver.h / .t.cpp
  ← SpinMode dispatch: unpolarized (existing RayleighRitz), collinear (ELPA loop via blocked overloads), non-collinear (single ELPA via coupled overloads)

src/ksdft/KohnShamDFT.h / .t.cpp
  ← SpinMode propagation

src/ksdft/KineticFE.h / .t.cpp
  ← constructed with SpinMode; getLocal() returns numCells×(S·dofs)²
  ← computes dofs×dofs once (cached), copies into diagonal blocks; off-diagonal zero

src/ksdft/ElectrostaticLocalFE.h / .t.cpp
src/ksdft/ElectrostaticExcFE.h / .t.cpp
  ← same pattern as KineticFE (spin-independent; single compute, diagonal copy)

src/ksdft/ExchangeCorrelationFE.h / .t.cpp
  ← constructed with SpinMode; getLocal() returns numCells×(S·dofs)²
  ← Collinear: S diagonal blocks from per-spin XC potentials
  ← NonCollinear: all S² blocks from full spin-matrix XC potential
  ← per-space density inputs to XC functional

src/ksdft/DensityCalculator.h / .t.cpp
  ← per-space density accumulation from Nflattened QVC
```

### Explicitly unchanged

```
src/linearAlgebra/MultiVector.*            (base class, not modified)
src/linearAlgebra/ChebyshevFilteredEigenSolver.*   (unchanged; caller controls batchSize)
src/linearAlgebra/ChebyshevFilter.*
src/ksdft/KohnShamEigenSolver.*            (constructs right type; passes eigenVectorBatchSize=S*N for spin)
src/basis/FEBasisOperations::interpolate
src/basis/EFEConstraintsLocalDealii.*      (see §11.1 below)
src/basis/CFEConstraintsLocalDealii.*
src/basis/ConstraintsInternal.*
```

#### §11.1 — FE Constraints and `distributeParentToChild` / `distributeChildToParent`

`EFEConstraintsLocalDealii::distributeParentToChild` and `distributeChildToParent` both have
the signature:

```cpp
void distributeParentToChild(
    linearAlgebra::MultiVector<ValueTypeBasisCoeff, memorySpace>& vectorData,
    size_type blockSize) const;
```

Since `MultiVectorProductSpace` IS-A `MultiVector` (public inheritance), the product-space
multivectors bind to this parameter directly — **no overload or template specialisation needed**.

The only change is at the **call site** (inside `KohnShamOperatorContextFE` or wherever
constraints are applied): pass `blockSize = Nflattened = S * numVectorsPerSpace` instead of the scalar `numVectorsPerSpace`.

**Why this is correct:**

In the `M × S × N` memory layout, all `S*N` values for DOF `i` sit contiguously at byte
offset `i * S * N * sizeof(ValueType)`. The `ConstraintsInternal` kernel processes each
constrained DOF by copying `blockSize` contiguous values from the master DOF, weighted by
the constraint coefficient. With `blockSize = S*N` it applies the same geometric constraint
coefficient to every component at that DOF — which is physically correct because FE
hanging-node / periodicity constraints are purely spatial.

```
Constrained DOF i → master DOFs j₀, j₁, … with coefficients c₀, c₁, …
For each master DOF jₖ:
  for sn in 0..S*N-1:           // blockSize = S*N iterations, handled inside kernel
    data[i*S*N + sn] += cₖ * data[jₖ*S*N + sn]
```

This degenerates to the existing scalar case when `S=1` (same `blockSize = numVectorsPerSpace`).

**Summary:** no changes to `EFEConstraintsLocalDealii`, `CFEConstraintsLocalDealii`, or
`ConstraintsInternal`. Only the caller changes `blockSize` from `N` to `S*N`.

### Modified (minimal changes only, existing logic untouched)

```
src/linearAlgebra/LanczosExtremeEigenSolver.h / .t.cpp
  ← d_initialGuess: Vector → MultiVector
  ← constructor/reinit parameter: const Vector& → const MultiVector&
  ← existing Vector callers unaffected (Vector IS-A MultiVector, implicit upcast)
  ← spin callers pass MultiVectorProductSpace(mpiPattern, ctx, S, /*numVectorsPerSpace=*/1) as initial guess

src/linearAlgebra/RayleighRitzEigenSolver.h / .t.cpp
  ← existing solve(MultiVector&) extended: two inline dynamic_cast branches added;
    no new public overloads, no private helper methods
  ← Blocked branch calls MultiVectorOps::project/rotate with *Xb (Blocked specialisation)
  ← ProductSpace branch calls MultiVectorOps::project/rotate with *Xp (ProductSpace specialisation)
  ← computeXTransOpX: add lda parameter (default = numVec); body unchanged

src/linearAlgebra/ElpaScalapackOperations.h / .t.cpp
  ← subspaceRotation: add lda parameter (default = N); body unchanged — lda replaces hardcoded N in X+idof*N
  ← fillParallelOverlapMatrix: add lda parameter (default = N); body unchanged

src/linearAlgebra/OrthonormalizationFunctions.h / .t.cpp
  ← body of orthonormalization moved to MultiVectorOps::orthonormalize
  ← thin wrapper remains calling MultiVectorOps::orthonormalize with lda = X.numVectors()
```

---

## 12. Implementation Phases

| Phase | Work |
|---|---|
| 1 | `MultiVectorProductSpace` — derives from `MultiVector`; constructor, `numSpaces()`, `numVectorsPerSpace()`. |
| 2 | `MultiVectorProductSpaceBlocked` — derives from `MultiVectorProductSpace`; inherits constructor via `using`. |
| 3 | `MultiVectorOps`: static class wrapping `computeXTransOpX` / `subspaceRotation` with `lda` param; three specialisations per function. |
| 4 | `MultiVectorOps::project` — coupled overload (single S*N×S*N) and blocked overload (S independent N×N). |
| 5 | `MultiVectorOps::rotate` — coupled overload (same Q) and blocked overload (S independent Q_s). |
| 6 | `FECellWiseDataOperations`: remove raw pointer overloads; add three typed overloads of `copyFieldToCellWiseData` / `addCellWiseDataToFieldData` (`MultiVector`, `MultiVectorProductSpaceBlocked` spatial-flat, `MultiVectorProductSpace` spin-aware with inline virtual DOF `spatialId*S+s`). |
| 7 | `KohnShamOperatorContextFE` — `SpinMode` enum; store `d_spinMode`, `d_S`, `d_N` at construction; unified `numCells×(S·dofs)²` H buffer; `reinit`: zero H buffer + axpy over each component's `getLocal()` (block-copy into `(S·dofs)²` lives inside each component's `getLocal()`); private `computeAxCellWise` with one if/else on `d_spinMode` (collinear: spatial-flat gather + `S×numCells` GEMM; else: spin-aware gather + `numCells` GEMM, S=1 degenerates to existing); private `computeAxCellWiseOptimized` with own if/else on `d_spinMode`. |
| 8 | `RayleighRitzEigenSolver` — extend existing `solve(MultiVector&)` with two inline `dynamic_cast` branches; `Blocked` → `MultiVectorOps::project/rotate` blocked overloads (ELPA loop); `ProductSpace` → coupled overloads (single ELPA). |
| 9 | `LanczosExtremeEigenSolver` — change `d_initialGuess` and constructor/reinit param from `Vector` to `MultiVector`. |
| 10 | `DensityCalculator` and `ExchangeCorrelationFE` — per-space density accumulation and XC potential assembly. |

---

## 13. Open Decisions

1. **Uniform `numOrbitals` per space.** Both classes assume the same `N` for every
   space index. Different `N_s` per block would require a partitioned layout.

2. **`ElpaScalapackManager` sharing.** All `MultiVectorOps::project` blocked-overload
   calls produce `N×N` matrices of equal size; they share one `ProcessGrid`.

3. **Orthogonalisation for product spaces.** The Cholesky-GS overlap matrix (B overlap)
   also needs product-space-aware projection. `MultiVectorOps::project` (blocked and
   ProductSpace overloads) handle B as well as H — just pass B as the operator.

4. **Runtime dispatch in `apply` — resolved.** `d_spinMode` (enum stored in
   `KohnShamOperatorContextFE`) is the sole dispatch mechanism. No `isBlockDiagonal`
   flag. No compile-time template branching — `computeAxCellWise` is a single private
   method with one if/else on `d_spinMode`.

5. **H block-copy helper in `getLocal()`.** Each Hamiltonian component's `getLocal()`
   calls `computeCellWiseMatrices` to produce `dofs×dofs` blocks and places them at
   `(s_in·dofs, s_out·dofs)` offsets inside the `(S·dofs)×(S·dofs)` per-cell buffer
   via a small strided block-copy kernel. `getLocal()` returns the fully assembled
   `numCells×(S·dofs)²` buffer. `KohnShamOperatorContextFE::reinit` only accumulates
   these already-assembled buffers with `axpy`.
