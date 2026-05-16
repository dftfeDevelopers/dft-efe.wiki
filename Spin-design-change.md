# BlockMultiVector: Pure Linear Algebra Abstraction for Spin-Structured Vectors

## Motivation

The `CollinearSpinorMultiVector` and `NonCollinearSpinorMultiVector` from the previous design
are not fundamentally spin objects — they are **block-structured linear algebra objects** whose
spin interpretation is imposed by the physics layer. Stripping away "spin" entirely:

- **Collinear**: a `2M × N` matrix with two non-zero diagonal blocks of size `M × (N/2)` — a
  block-diagonal sparse matrix
- **Non-collinear**: a `2M × N` matrix stored as two `M × N` row blocks — a fully coupled block
  matrix

These are pure **blocked MultiVector** structures. The linear algebra lives in `linearAlgebra/`;
the spin interpretation lives in a thin `ksdft/` wrapper.

---

## What Goes in `linearAlgebra/`

### New files

```
linearAlgebra/
  BlockSparsityPattern.h               ← which (rowBlock, colBlock) pairs are non-zero
  BlockMultiVector.h                   ← nBlocks MultiVectors, same spatial MPI pattern
  BlockOperatorContext.h               ← abstract operator on BlockMultiVector
  BlockDiagonalOperatorContext.h       ← drives each diagonal block independently
  BlockHermitianIterativeEigenSolver.h ← drives existing HermitianIterativeEigenSolver per block
  [blockInnerProduct, blockRotate,
   blockDiagonalize free functions]    ← efficient block-aware LA operations

  [EXISTING — completely unchanged]
  MultiVector.h
  OperatorContext.h
  HermitianIterativeEigenSolver.h
  ChebyshevFilteredEigenSolver.h
  RayleighRitzEigenSolver.h
```

---

### `BlockSparsityPattern` — Encodes Coupling Without Physics

```cpp
// linearAlgebra/BlockSparsityPattern.h
namespace dftefe { namespace linearAlgebra {

class BlockSparsityPattern {
public:
    BlockSparsityPattern(size_type nBlocks,
                         std::vector<std::pair<size_type,size_type>> nonzeroPairs);

    bool      isNonZero(size_type rowBlock, size_type colBlock) const;
    size_type numBlocks() const;

    // Factory methods — no physics knowledge, just structure
    static BlockSparsityPattern diagonal(size_type n);  // only (i,i) blocks
    static BlockSparsityPattern full(size_type n);      // all (i,j) blocks

private:
    size_type                    d_n;
    std::vector<std::vector<bool>> d_mask;  // d_mask[i][j]
};

}} // namespace
```

Collinear is `BlockSparsityPattern::diagonal(2)`.
Non-collinear is `BlockSparsityPattern::full(2)`.
Neither word "spin", "collinear", or "Kohn-Sham" appears.

---

### `BlockStorageMode` — How Column Bands Are Distributed

```cpp
// linearAlgebra/BlockMultiVector.h
enum class BlockStorageMode {
    COLUMN_PARTITIONED,  // collinear:     each band belongs to exactly one row block
    ROW_PARTITIONED      // non-collinear: all bands appear in all row blocks
};
```

This is the key structural difference between the two cases:

| | `COLUMN_PARTITIONED` | `ROW_PARTITIONED` |
|---|---|---|
| Band ownership | Band `i` is in exactly one block | Band `i` is in all blocks |
| `numVectorsInBlock` | `{N/2, N/2}` | `{N, N}` |
| `numBands()` | `N` (= N/2 + N/2) | `N` (not 2N) |
| Column offsets per block | `{0, N/2, N}` | `{0, 0}` (same column 0) |
| Inner product result | block-diagonal N×N | dense N×N |

---

### `BlockMultiVector` — The Unified LA Primitive

```cpp
// linearAlgebra/BlockMultiVector.h
namespace dftefe { namespace linearAlgebra {

template <typename ValueType, utils::MemorySpace memorySpace>
class BlockMultiVector {
public:
    // All blocks share the same spatial MPI pattern — no doubled pattern needed.
    // numVectorsPerBlock[s]: physical columns stored in block s
    //   Collinear:     {N/2, N/2}
    //   Non-collinear: {N, N}
    // numBands: logical number of distinct bands
    //   Both cases:    N
    BlockMultiVector(
        std::shared_ptr<const utils::MPIPatternP2P<memorySpace>> mpiPattern,
        const std::vector<size_type>&  numVectorsPerBlock,
        size_type                      numBands,
        BlockStorageMode               mode,
        const BlockSparsityPattern&    coupling,
        std::shared_ptr<LinAlgOpContext<memorySpace>> linAlgOpContext,
        ValueType initVal = 0);

    size_type numBlocks()                      const;
    size_type numVectorsInBlock(size_type s)   const;
    size_type numBands()                       const;  // logical N
    BlockStorageMode          storageMode()    const;
    const BlockSparsityPattern& sparsityPattern() const;

    MultiVector<ValueType, memorySpace>&       block(size_type s);
    const MultiVector<ValueType, memorySpace>& block(size_type s) const;

    BlockMultiVector cloneZero() const;
    void axpby(ValueType alpha, ValueType beta, const BlockMultiVector& rhs);
    void setValue(ValueType val);

private:
    std::vector<MultiVector<ValueType, memorySpace>> d_blocks;
    size_type            d_numBands;
    BlockStorageMode     d_mode;
    BlockSparsityPattern d_coupling;
};

}} // namespace
```

---

### Block-Aware Free Functions

```cpp
// linearAlgebra/BlockMultiVectorOperations.h

// Inner product: result is (numBands × numBands)
// COLUMN_PARTITIONED + diagonal: two (N/2 × N/2) DGEMMs — never touches zero blocks
// COLUMN_PARTITIONED + full:     four (N/2 × N/2) DGEMMs
// ROW_PARTITIONED + full:        two (N × N) DGEMMs accumulated into same result
template <typename ValueType, utils::MemorySpace memorySpace>
void blockInnerProduct(
    const BlockMultiVector<ValueType, memorySpace>& X,
    const BlockMultiVector<ValueType, memorySpace>& Y,
    utils::MemoryStorage<ValueType, memorySpace>&   result);

// Rotation: X ← X * Z  where Z is (numBands × numBands)
// COLUMN_PARTITIONED: Z is block-diagonal — two small DGEMMs at block offsets
// ROW_PARTITIONED:    same full Z applied to each row block independently
template <typename ValueType, utils::MemorySpace memorySpace>
void blockRotate(
    BlockMultiVector<ValueType, memorySpace>&            X,
    const utils::MemoryStorage<ValueType, memorySpace>& Z);

// Subspace diagonalization of the (numBands × numBands) projected matrix
// COLUMN_PARTITIONED + diagonal: two independent LAPACK calls on (N/2 × N/2) → 4× cheaper
// ROW_PARTITIONED + full:        one LAPACK call on (N × N)
template <typename ValueType, utils::MemorySpace memorySpace>
void blockDiagonalize(
    utils::MemoryStorage<ValueType, memorySpace>&          subspaceMatrix,
    const BlockSparsityPattern&                             coupling,
    BlockStorageMode                                        mode,
    std::vector<blasLapack::real_type<ValueType>>&         eigenValues);
```

---

### `BlockOperatorContext` — Abstract Operator on BlockMultiVector

```cpp
// linearAlgebra/BlockOperatorContext.h
template <typename ValueTypeOp,
          typename ValueTypeOperand,
          utils::MemorySpace memorySpace>
class BlockOperatorContext {
public:
    using SingleOpContext = OperatorContext<ValueTypeOp, ValueTypeOperand, memorySpace>;
    using ValueType = blasLapack::scalar_type<ValueTypeOp, ValueTypeOperand>;

    // Y[i] = Σ_{j: sparsity(i,j)} H[i][j] * X[j]
    virtual void apply(
        BlockMultiVector<ValueTypeOperand, memorySpace>& X,
        BlockMultiVector<ValueType, memorySpace>&        Y,
        bool updateGhostX = false,
        bool updateGhostY = false) const = 0;

    virtual const SingleOpContext& diagonalBlock(size_type s) const = 0;
    virtual bool hasCrossBlock(size_type i, size_type j)      const = 0;

    virtual ~BlockOperatorContext() = default;
};

// Concrete: block-diagonal operator — each diagonal block acts independently.
// Stores nBlocks OperatorContext pointers; existing apply() is driven per block.
template <...>
class BlockDiagonalOperatorContext final : public BlockOperatorContext<...> {
    std::vector<const SingleOpContext*> d_diagBlocks;

    void apply(BlockMultiVector& X, BlockMultiVector& Y, ...) const override {
        for (size_type s = 0; s < d_diagBlocks.size(); ++s)
            d_diagBlocks[s]->apply(X.block(s), Y.block(s), ...);
    }
    const SingleOpContext& diagonalBlock(size_type s) const override
    { return *d_diagBlocks[s]; }
    bool hasCrossBlock(size_type, size_type) const override { return false; }
};
```

---

### `BlockHermitianIterativeEigenSolver` — Drives the Spin Loop

```cpp
// linearAlgebra/BlockHermitianIterativeEigenSolver.h
template <typename ValueTypeOp,
          typename ValueTypeOperand,
          utils::MemorySpace memorySpace>
class BlockHermitianIterativeEigenSolver {
public:
    using SingleSolver = HermitianIterativeEigenSolver<ValueTypeOp,
                                                       ValueTypeOperand,
                                                       memorySpace>;
    using ValueType = blasLapack::scalar_type<ValueTypeOp, ValueTypeOperand>;
    using RealType  = blasLapack::real_type<ValueType>;

    // One solver per diagonal block:
    //   Collinear:     2 solvers, each operating on an M × (N/2) block
    //   Non-collinear: 1 solver, operating on the full coupled problem
    BlockHermitianIterativeEigenSolver(
        std::vector<std::shared_ptr<SingleSolver>> solvers,
        const BlockSparsityPattern&                coupling);

    EigenSolverError solve(
        const BlockOperatorContext<ValueTypeOp, ValueTypeOperand, memorySpace>& A,
        std::vector<std::vector<RealType>>&                                      eigenValues,
        BlockMultiVector<ValueType, memorySpace>&                                eigenVectors,
        bool computeEigenVectors = true,
        const BlockOperatorContext<ValueTypeOp, ValueTypeOperand, memorySpace>&  B
            = BlockIdentityOperatorContext<...>(),
        const BlockOperatorContext<ValueTypeOp, ValueTypeOperand, memorySpace>&  BInv
            = BlockIdentityOperatorContext<...>())
    {
        eigenValues.resize(d_solvers.size());

        if (d_coupling == BlockSparsityPattern::diagonal(d_solvers.size())) {
            // Collinear: two independent solves.
            // Each existing HermitianIterativeEigenSolver sees only a plain
            // MultiVector and a plain OperatorContext — completely unchanged.
            for (size_type s = 0; s < d_solvers.size(); ++s)
                d_solvers[s]->solve(
                    A.diagonalBlock(s),      // OperatorContext — unchanged
                    eigenValues[s],
                    eigenVectors.block(s),   // MultiVector — unchanged
                    computeEigenVectors,
                    B.diagonalBlock(s),
                    BInv.diagonalBlock(s));
        } else {
            // Non-collinear: single solve; BlockOperatorContext couples all blocks.
            // BlockOperatorContext derives from OperatorContext so the existing
            // eigensolver interface is used without modification.
            d_solvers[0]->solve(A, eigenValues[0],
                                eigenVectors.block(0), computeEigenVectors,
                                B, BInv);
        }
    }

private:
    std::vector<std::shared_ptr<SingleSolver>> d_solvers;
    BlockSparsityPattern                        d_coupling;
};
```

---

## What Remains in `ksdft/` — Now Very Thin

```cpp
// ksdft/SpinorMultiVector.h
// A BlockMultiVector with exactly 2 blocks (↑ and ↓) plus spin density computation.
// Everything else is inherited LA.
template <typename ValueType, utils::MemorySpace memorySpace>
class SpinorMultiVector
    : public linearAlgebra::BlockMultiVector<ValueType, memorySpace>
{
public:
    // Collinear:
    //   numVectorsPerBlock = {N/2, N/2}
    //   mode    = COLUMN_PARTITIONED
    //   coupling = BlockSparsityPattern::diagonal(2)
    // Non-collinear:
    //   numVectorsPerBlock = {N, N}
    //   mode    = ROW_PARTITIONED
    //   coupling = BlockSparsityPattern::full(2)
    SpinorMultiVector(
        std::shared_ptr<const utils::MPIPatternP2P<memorySpace>> spatialPattern,
        size_type N, bool isNonCollinear,
        std::shared_ptr<LinAlgOpContext<memorySpace>> linAlgOpContext);

    // The ONLY ksdft-specific method — everything else is inherited LA.
    // Always fills 4 Pauli components [n, mz, mx, my].
    // Collinear:     uses DensityCalculator::computeRho twice; mx=my=0 from structure.
    // Non-collinear: same plus cross term; fills all 4 components.
    void computeSpinDensity(
        const std::vector<double>& occupation,
        quadrature::QuadratureValuesContainer<double, memorySpaceHost>& rho) const;
};

// ksdft/SpinorHamiltonian.h
template <...>
class SpinorHamiltonian : public linearAlgebra::BlockOperatorContext<...> {
    void update(const QuadratureValuesContainer<double>& rho);
    // apply() from BlockOperatorContext — uses KohnShamOperatorContextFE internally
};

// ksdft/SpinorKohnShamDFT.h
template <...>
class SpinorKohnShamDFT {
    SpinorMultiVector<ValueType, memorySpace> d_waveFunctions; // unified
    SpinorHamiltonian<...>                   d_H, d_S, d_SInv;
    BlockHermitianIterativeEigenSolver<...>  d_solver;         // in linearAlgebra/

    void solve() {
        for (int scf = 0; scf < d_maxIter; ++scf) {
            d_solver.solve(d_H, d_eigenValues, d_waveFunctions, true, d_S, d_SInv);
            d_waveFunctions.computeSpinDensity(d_occ, d_rho); // only DFT-specific line
            d_mixing.mix(d_rho);
            d_H.update(d_rho);
        }
    }
};
```

---

## Why `CollinearSpinorMultiVector` and `NonCollinearSpinorMultiVector` Disappear

They were never two classes — they were one class with two **parameterizations** of
`BlockMultiVector`:

| Parameter | Collinear | Non-collinear |
|---|---|---|
| `numVectorsPerBlock` | `{N/2, N/2}` | `{N, N}` |
| `numBands` | `N` | `N` |
| `storageMode` | `COLUMN_PARTITIONED` | `ROW_PARTITIONED` |
| `coupling` | `diagonal(2)` | `full(2)` |

`blockInnerProduct`, `blockRotate`, and `blockDiagonalize` inspect `storageMode` and
`sparsityPattern` from the vector itself — **no branching in the caller**. The collinear case
runs 4× fewer LAPACK/DGEMM operations because the sparsity pattern eliminates those calls at
the operation level.

---

## Complete Module Map

```
linearAlgebra/
  BlockSparsityPattern.h               diagonal(n), full(n), isNonZero(i,j)
  BlockMultiVector.h                   nBlocks MultiVectors + storageMode + sparsity
  BlockOperatorContext.h               abstract, block-aware apply()
  BlockDiagonalOperatorContext.h       drives existing OperatorContext per block
  BlockHermitianIterativeEigenSolver.h drives existing HermitianIterativeEigenSolver per block
  blockInnerProduct (free function)    efficient block-aware inner product
  blockRotate       (free function)    efficient block-aware rotation
  blockDiagonalize  (free function)    efficient block-aware subspace diagonalization

  [EXISTING — completely unchanged]
  MultiVector.h, OperatorContext.h
  HermitianIterativeEigenSolver.h, ChebyshevFilteredEigenSolver.h
  RayleighRitzEigenSolver.h

ksdft/
  SpinorMultiVector.h                  BlockMultiVector<2 blocks> + computeSpinDensity
  SpinorHamiltonian.h                  BlockOperatorContext + update(rho)
  SpinorKohnShamDFT.h                  SCF driver (one DFT line, rest is LA)

  [EXISTING — completely unchanged]
  KohnShamOperatorContextFE.h, KohnShamEigenSolver.h
  DensityCalculator.h, MixingScheme.h
  Hamiltonian.h, KineticFE.h, ElectrostaticFE.h, ...
```

---

---

# `blockInnerProduct`: Diagonal and Full Coupling Explained

## Setup

Use M = 2 (spatial DOFs per block), N = 4 total bands.

- **Collinear** (diagonal coupling): `numVectorsPerBlock = {2, 2}`, `mode = COLUMN_PARTITIONED`
- **Non-collinear** (full coupling): `numVectorsPerBlock = {4, 4}`, `mode = ROW_PARTITIONED`

The `MultiVector` storage is row-major with **vector index fastest**:

```
block(s) of shape M × numVectorsInBlock(s):

row 0 (DOF 1): [band_0,  band_1, ...]
row 1 (DOF 2): [band_0,  band_1, ...]
```

---

## Case 1: Diagonal Coupling (Collinear, `COLUMN_PARTITIONED`)

**Physical storage** — two `2 × 2` MultiVectors:

```
X.block(0)  [2×2, bands 0..1, ↑]:     X.block(1)  [2×2, bands 2..3, ↓]:
┌───────────┐                          ┌───────────┐
│ 1   2     │  ← DOF 1                │ 5   6     │  ← DOF 1
│ 3   4     │  ← DOF 2                │ 7   8     │  ← DOF 2
└───────────┘                          └───────────┘

Y.block(0)  [2×2, bands 0..1, ↑]:     Y.block(1)  [2×2, bands 2..3, ↓]:
┌───────────┐                          ┌───────────┐
│ a   b     │                          │ e   f     │
│ c   d     │                          │ g   h     │
└───────────┘                          └───────────┘
```

**Logical view** — the `2M × N = 4 × 4` matrix (columns = bands, rows = spinor DOFs):

```
           band 0  band 1  band 2  band 3
DOF 1, ↑:  [ 1      2      0      0  ]
DOF 2, ↑:  [ 3      4      0      0  ]
DOF 1, ↓:  [ 0      0      5      6  ]
DOF 2, ↓:  [ 0      0      7      8  ]
```

The zero blocks are the physics — collinear ↑ eigenstates have no ↓ component.

**Computing X†Y (4 × 4)**:

Because X has disjoint column ranges per block, the product decomposes exactly:

```
X†Y = [X↑†  0  ] [Y↑  0 ]  =  [X↑†Y↑     0    ]
      [ 0   X↓†] [ 0  Y↓]     [  0     X↓†Y↓ ]
```

Only two `2 × 2` DGEMMs, placed at their block offsets in the `4 × 4` result:

```
DGEMM 1:  X.block(0)† · Y.block(0)  →  result[rows 0..1, cols 0..1]
          [1  3] [a  b]   [1a+3c   1b+3d]
          [2  4] [c  d] = [2a+4c   2b+4d]

DGEMM 2:  X.block(1)† · Y.block(1)  →  result[rows 2..3, cols 2..3]
          [5  7] [e  f]   [5e+7g   5f+7h]
          [6  8] [g  h] = [6e+8g   6f+8h]
```

**Result (4 × 4)**:

```
         band 0     band 1     band 2     band 3
band 0: [1a+3c      1b+3d      0          0     ]
band 1: [2a+4c      2b+4d      0          0     ]
band 2: [0          0          5e+7g      5f+7h ]
band 3: [0          0          6e+8g      6f+8h ]
```

The two off-diagonal `2 × 2` blocks are **exactly zero** — not computed, not stored.

---

## Case 2: Full Coupling (Non-Collinear, `ROW_PARTITIONED`)

**Physical storage** — two `2 × 4` MultiVectors, each holding all 4 spinor bands:

```
X.block(0)  [2×4, ↑ components of bands 0..3]:
┌──────────────────┐
│ 1   2   3   4    │  ← DOF 1
│ 5   6   7   8    │  ← DOF 2
└──────────────────┘

X.block(1)  [2×4, ↓ components of bands 0..3]:
┌──────────────────┐
│ a   b   c   d    │  ← DOF 1
│ e   f   g   h    │  ← DOF 2
└──────────────────┘

Y.block(0), Y.block(1) same shape, entries A..H and α..θ
```

**Logical view** — the `2M × N = 4 × 4` matrix:

```
           band 0  band 1  band 2  band 3
DOF 1, ↑:  [ 1      2      3      4  ]
DOF 2, ↑:  [ 5      6      7      8  ]
DOF 1, ↓:  [ a      b      c      d  ]
DOF 2, ↓:  [ e      f      g      h  ]
```

Every column has non-zero entries in both the ↑ and ↓ rows — each column is a full spinor.

**Computing X†Y (N × N = 4 × 4)**:

```
X†Y = [X↑†  X↓†] [Y↑]  =  X↑†Y↑  +  X↓†Y↓
                  [Y↓]
```

Two `4 × 4` DGEMMs **accumulate into the same result matrix**:

```
DGEMM 1 (β=0):  X.block(0)† · Y.block(0)  →  result   (write)
                [1  5]ᵀ [A  B  C  D]   [1A+5E   1B+5F   1C+5G   1D+5H]
                [2  6]  [E  F  G  H] = [2A+6E   2B+6F   2C+6G   2D+6H]
                [3  7]                  [3A+7E   3B+7F   3C+7G   3D+7H]
                [4  8]                  [4A+8E   4B+8F   4C+8G   4D+8H]

DGEMM 2 (β=1):  X.block(1)† · Y.block(1)  →  result   (accumulate)
                [a  e]ᵀ [α  β  γ  δ]   [aα+eε   aβ+eζ   aγ+eη   aδ+eθ]
                [b  f]  [ε  ζ  η  θ] + [bα+fε   bβ+fζ   bγ+fη   bδ+fθ]
                [c  g]                  [cα+gε   cβ+gζ   cγ+gη   cδ+gθ]
                [d  h]                  [dα+hε   dβ+hζ   dγ+hη   dδ+hθ]
```

**Result (4 × 4)**: the sum — a fully dense matrix where every entry involves contributions
from both spin components.

---

## Why the Column Offset Is the Key Structural Difference

```
Collinear (COLUMN_PARTITIONED):          Non-collinear (ROW_PARTITIONED):

block(0) owns bands {0, 1}               block(0) spans bands {0, 1, 2, 3}
block(1) owns bands {2, 3}               block(1) spans bands {0, 1, 2, 3}
colOffset = [0,  2,  4]                  colOffset = [0,  0,  —]
               ↑   ↑                                   ↑   ↑
           block0 block1                     both blocks → same column 0
```

For collinear, each DGEMM writes to a *different region* of the result.
For non-collinear, both DGEMMs write to *the same `N × N` region* with `beta=1` accumulation.

---

## The `blockInnerProduct` Implementation

```cpp
template <typename ValueType, utils::MemorySpace memorySpace>
void blockInnerProduct(
    const BlockMultiVector<ValueType, memorySpace>& X,
    const BlockMultiVector<ValueType, memorySpace>& Y,
    utils::MemoryStorage<ValueType, memorySpace>&   result)
{
    const size_type N = X.numBands();  // logical bands: 4 in both examples
    result.resize(N * N, ValueType(0));

    if (X.storageMode() == BlockStorageMode::COLUMN_PARTITIONED) {
        // Collinear: each block owns a distinct column range in the result.
        // Only (s,t) pairs in the sparsity pattern are computed.
        size_type colS = 0;
        for (size_type s = 0; s < X.numBlocks(); ++s) {
            size_type colT = 0;
            for (size_type t = 0; t < Y.numBlocks(); ++t) {
                if (X.sparsityPattern().isNonZero(s, t))
                    // Writes to result[colS : colS+Ns, colT : colT+Nt]
                    blasLapack::gemm<ConjTrans, NoTrans>(
                        X.block(s), Y.block(t),
                        result.data() + colS * N + colT,
                        /*ldC=*/N, /*beta=*/1.0);
                colT += Y.numVectorsInBlock(t);
            }
            colS += X.numVectorsInBlock(s);
        }
    }
    else {  // ROW_PARTITIONED — non-collinear
        // All blocks contribute to the SAME N×N result, summing spin components.
        for (size_type s = 0; s < X.numBlocks(); ++s)
            blasLapack::gemm<ConjTrans, NoTrans>(
                X.block(s), Y.block(s),
                result.data(),          // always column offset 0
                /*ldC=*/N,
                /*beta=*/(s == 0 ? 0.0 : 1.0));  // write first, accumulate rest
    }
}
```

---

## Side-by-Side Summary

```
                    Collinear                    Non-collinear
                  (diagonal coupling)            (full coupling)
                  COLUMN_PARTITIONED             ROW_PARTITIONED
──────────────────────────────────────────────────────────────────
numVectorsPerBlock  {2, 2}                       {4, 4}
numBands (N)        4                            4
result shape        4×4                          4×4
result structure    block-diagonal               dense

DGEMM 1             block(0)† · block_Y(0)       block(0)† · block_Y(0)
                    → result[0:2, 0:2]           → result[0:4, 0:4]  (write)

DGEMM 2             block(1)† · block_Y(1)       block(1)† · block_Y(1)
                    → result[2:4, 2:4]           → result[0:4, 0:4]  (accumulate)

DGEMMs skipped      2 off-diagonal               0

DGEMM size          2×2×2 = 8 mults each         4×4×2 = 32 mults each
Total multiplications  16                          64   (4× more)
```

The 4× cost ratio is the unavoidable physics cost of non-collinear DFT — the spinor coupling
forces the full inner product. The diagonal case achieves the theoretical minimum by skipping
exactly the blocks that are structurally zero.




MultiVectorBlockedSpace(mpiPatterznP2P, isProductSpace, numSpaces, numVectors (total vectors that belong to the blocked space(defined by mpiPatterznP2P, isProductSpace, numSpaces))) and is a derived class of  MultiVector. 

IsProductSpace==True (non - collinear)
numFlattenedComponents=numSpaces(second fstsenst) * numVectors (fastest)

IsProductSpace==False (colinear , unolarized)
numFlattenedComponents=numSpaces (second fstsenst) * (numVectors/numSpaces) (fastest) =numVectors
 
numSpacesDirectSum = mvbs.isProductSpace ? 1: mvbs.getBlockSize()

MultivectorOps - (inputs , outputs )
1. FECellWise (DiscontDataOps) Multivector -> Memstrorage (M slowest , Nfattened fastest )
2. Rotation (Y = XD) (Multivector , numSpacesDirectSum * Scalapacks -> Multivector)
3. Projection X^T Op X , (OperatorContext , Multivector ->  numSpacesDirectSum * Scalapack)
4. StridedBatchedCopy 

P2C , C2P - Use Multivector.sparsity

BlockedOperator :: 

numSpacesDirectProduct (fastest), M (second fastest), numSpacesDirectSum (slowest) (different read head) std::vector<Memorystorage> for Veff

# BlockMultiVector: Pure Linear Algebra Abstraction for Spin-Structured Vectors

## Motivation

The `CollinearSpinorMultiVector` and `NonCollinearSpinorMultiVector` from the previous design
are not fundamentally spin objects — they are **block-structured linear algebra objects** whose
spin interpretation is imposed by the physics layer. Stripping away "spin" entirely:

- **Collinear**: a `2M × N` matrix with two non-zero diagonal blocks of size `M × (N/2)` — a
  block-diagonal sparse matrix
- **Non-collinear**: a `2M × N` matrix stored as two `M × N` row blocks — a fully coupled block
  matrix

These are pure **blocked MultiVector** structures. The linear algebra lives in `linearAlgebra/`;
the spin interpretation lives in a thin `ksdft/` wrapper.

---

## What Goes in `linearAlgebra/`

### New files

```
linearAlgebra/
  BlockSparsityPattern.h               ← which (rowBlock, colBlock) pairs are non-zero
  BlockMultiVector.h                   ← nBlocks MultiVectors, same spatial MPI pattern
  BlockOperatorContext.h               ← abstract operator on BlockMultiVector
  BlockDiagonalOperatorContext.h       ← drives each diagonal block independently
  BlockHermitianIterativeEigenSolver.h ← drives existing HermitianIterativeEigenSolver per block
  [blockInnerProduct, blockRotate,
   blockDiagonalize free functions]    ← efficient block-aware LA operations

  [EXISTING — completely unchanged]
  MultiVector.h
  OperatorContext.h
  HermitianIterativeEigenSolver.h
  ChebyshevFilteredEigenSolver.h
  RayleighRitzEigenSolver.h
```

---

### `BlockSparsityPattern` — Encodes Coupling Without Physics

```cpp
// linearAlgebra/BlockSparsityPattern.h
namespace dftefe { namespace linearAlgebra {

class BlockSparsityPattern {
public:
    BlockSparsityPattern(size_type nBlocks,
                         std::vector<std::pair<size_type,size_type>> nonzeroPairs);

    bool      isNonZero(size_type rowBlock, size_type colBlock) const;
    size_type numBlocks() const;

    // Factory methods — no physics knowledge, just structure
    static BlockSparsityPattern diagonal(size_type n);  // only (i,i) blocks
    static BlockSparsityPattern full(size_type n);      // all (i,j) blocks

private:
    size_type                    d_n;
    std::vector<std::vector<bool>> d_mask;  // d_mask[i][j]
};

}} // namespace
```

Collinear is `BlockSparsityPattern::diagonal(2)`.
Non-collinear is `BlockSparsityPattern::full(2)`.
Neither word "spin", "collinear", or "Kohn-Sham" appears.

---

### `BlockStorageMode` — How Column Bands Are Distributed

```cpp
// linearAlgebra/BlockMultiVector.h
enum class BlockStorageMode {
    COLUMN_PARTITIONED,  // collinear:     each band belongs to exactly one row block
    ROW_PARTITIONED      // non-collinear: all bands appear in all row blocks
};
```

This is the key structural difference between the two cases:

| | `COLUMN_PARTITIONED` | `ROW_PARTITIONED` |
|---|---|---|
| Band ownership | Band `i` is in exactly one block | Band `i` is in all blocks |
| `numVectorsInBlock` | `{N/2, N/2}` | `{N, N}` |
| `numBands()` | `N` (= N/2 + N/2) | `N` (not 2N) |
| Column offsets per block | `{0, N/2, N}` | `{0, 0}` (same column 0) |
| Inner product result | block-diagonal N×N | dense N×N |

---

### `BlockMultiVector` — The Unified LA Primitive

```cpp
// linearAlgebra/BlockMultiVector.h
namespace dftefe { namespace linearAlgebra {

template <typename ValueType, utils::MemorySpace memorySpace>
class BlockMultiVector {
public:
    // All blocks share the same spatial MPI pattern — no doubled pattern needed.
    // numVectorsPerBlock[s]: physical columns stored in block s
    //   Collinear:     {N/2, N/2}
    //   Non-collinear: {N, N}
    // numBands: logical number of distinct bands
    //   Both cases:    N
    BlockMultiVector(
        std::shared_ptr<const utils::MPIPatternP2P<memorySpace>> mpiPattern,
        const std::vector<size_type>&  numVectorsPerBlock,
        size_type                      numBands,
        BlockStorageMode               mode,
        const BlockSparsityPattern&    coupling,
        std::shared_ptr<LinAlgOpContext<memorySpace>> linAlgOpContext,
        ValueType initVal = 0);

    size_type numBlocks()                      const;
    size_type numVectorsInBlock(size_type s)   const;
    size_type numBands()                       const;  // logical N
    BlockStorageMode          storageMode()    const;
    const BlockSparsityPattern& sparsityPattern() const;

    MultiVector<ValueType, memorySpace>&       block(size_type s);
    const MultiVector<ValueType, memorySpace>& block(size_type s) const;

    BlockMultiVector cloneZero() const;
    void axpby(ValueType alpha, ValueType beta, const BlockMultiVector& rhs);
    void setValue(ValueType val);

private:
    std::vector<MultiVector<ValueType, memorySpace>> d_blocks;
    size_type            d_numBands;
    BlockStorageMode     d_mode;
    BlockSparsityPattern d_coupling;
};

}} // namespace
```

---

### Block-Aware Free Functions

```cpp
// linearAlgebra/BlockMultiVectorOperations.h

// Inner product: result is (numBands × numBands)
// COLUMN_PARTITIONED + diagonal: two (N/2 × N/2) DGEMMs — never touches zero blocks
// COLUMN_PARTITIONED + full:     four (N/2 × N/2) DGEMMs
// ROW_PARTITIONED + full:        two (N × N) DGEMMs accumulated into same result
template <typename ValueType, utils::MemorySpace memorySpace>
void blockInnerProduct(
    const BlockMultiVector<ValueType, memorySpace>& X,
    const BlockMultiVector<ValueType, memorySpace>& Y,
    utils::MemoryStorage<ValueType, memorySpace>&   result);

// Rotation: X ← X * Z  where Z is (numBands × numBands)
// COLUMN_PARTITIONED: Z is block-diagonal — two small DGEMMs at block offsets
// ROW_PARTITIONED:    same full Z applied to each row block independently
template <typename ValueType, utils::MemorySpace memorySpace>
void blockRotate(
    BlockMultiVector<ValueType, memorySpace>&            X,
    const utils::MemoryStorage<ValueType, memorySpace>& Z);

// Subspace diagonalization of the (numBands × numBands) projected matrix
// COLUMN_PARTITIONED + diagonal: two independent LAPACK calls on (N/2 × N/2) → 4× cheaper
// ROW_PARTITIONED + full:        one LAPACK call on (N × N)
template <typename ValueType, utils::MemorySpace memorySpace>
void blockDiagonalize(
    utils::MemoryStorage<ValueType, memorySpace>&          subspaceMatrix,
    const BlockSparsityPattern&                             coupling,
    BlockStorageMode                                        mode,
    std::vector<blasLapack::real_type<ValueType>>&         eigenValues);
```

---

### `BlockOperatorContext` — Abstract Operator on BlockMultiVector

```cpp
// linearAlgebra/BlockOperatorContext.h
template <typename ValueTypeOp,
          typename ValueTypeOperand,
          utils::MemorySpace memorySpace>
class BlockOperatorContext {
public:
    using SingleOpContext = OperatorContext<ValueTypeOp, ValueTypeOperand, memorySpace>;
    using ValueType = blasLapack::scalar_type<ValueTypeOp, ValueTypeOperand>;

    // Y[i] = Σ_{j: sparsity(i,j)} H[i][j] * X[j]
    virtual void apply(
        BlockMultiVector<ValueTypeOperand, memorySpace>& X,
        BlockMultiVector<ValueType, memorySpace>&        Y,
        bool updateGhostX = false,
        bool updateGhostY = false) const = 0;

    virtual const SingleOpContext& diagonalBlock(size_type s) const = 0;
    virtual bool hasCrossBlock(size_type i, size_type j)      const = 0;

    virtual ~BlockOperatorContext() = default;
};

// Concrete: block-diagonal operator — each diagonal block acts independently.
// Stores nBlocks OperatorContext pointers; existing apply() is driven per block.
template <...>
class BlockDiagonalOperatorContext final : public BlockOperatorContext<...> {
    std::vector<const SingleOpContext*> d_diagBlocks;

    void apply(BlockMultiVector& X, BlockMultiVector& Y, ...) const override {
        for (size_type s = 0; s < d_diagBlocks.size(); ++s)
            d_diagBlocks[s]->apply(X.block(s), Y.block(s), ...);
    }
    const SingleOpContext& diagonalBlock(size_type s) const override
    { return *d_diagBlocks[s]; }
    bool hasCrossBlock(size_type, size_type) const override { return false; }
};
```

---

### `BlockHermitianIterativeEigenSolver` — Drives the Spin Loop

```cpp
// linearAlgebra/BlockHermitianIterativeEigenSolver.h
template <typename ValueTypeOp,
          typename ValueTypeOperand,
          utils::MemorySpace memorySpace>
class BlockHermitianIterativeEigenSolver {
public:
    using SingleSolver = HermitianIterativeEigenSolver<ValueTypeOp,
                                                       ValueTypeOperand,
                                                       memorySpace>;
    using ValueType = blasLapack::scalar_type<ValueTypeOp, ValueTypeOperand>;
    using RealType  = blasLapack::real_type<ValueType>;

    // One solver per diagonal block:
    //   Collinear:     2 solvers, each operating on an M × (N/2) block
    //   Non-collinear: 1 solver, operating on the full coupled problem
    BlockHermitianIterativeEigenSolver(
        std::vector<std::shared_ptr<SingleSolver>> solvers,
        const BlockSparsityPattern&                coupling);

    EigenSolverError solve(
        const BlockOperatorContext<ValueTypeOp, ValueTypeOperand, memorySpace>& A,
        std::vector<std::vector<RealType>>&                                      eigenValues,
        BlockMultiVector<ValueType, memorySpace>&                                eigenVectors,
        bool computeEigenVectors = true,
        const BlockOperatorContext<ValueTypeOp, ValueTypeOperand, memorySpace>&  B
            = BlockIdentityOperatorContext<...>(),
        const BlockOperatorContext<ValueTypeOp, ValueTypeOperand, memorySpace>&  BInv
            = BlockIdentityOperatorContext<...>())
    {
        eigenValues.resize(d_solvers.size());

        if (d_coupling == BlockSparsityPattern::diagonal(d_solvers.size())) {
            // Collinear: two independent solves.
            // Each existing HermitianIterativeEigenSolver sees only a plain
            // MultiVector and a plain OperatorContext — completely unchanged.
            for (size_type s = 0; s < d_solvers.size(); ++s)
                d_solvers[s]->solve(
                    A.diagonalBlock(s),      // OperatorContext — unchanged
                    eigenValues[s],
                    eigenVectors.block(s),   // MultiVector — unchanged
                    computeEigenVectors,
                    B.diagonalBlock(s),
                    BInv.diagonalBlock(s));
        } else {
            // Non-collinear: single solve; BlockOperatorContext couples all blocks.
            // BlockOperatorContext derives from OperatorContext so the existing
            // eigensolver interface is used without modification.
            d_solvers[0]->solve(A, eigenValues[0],
                                eigenVectors.block(0), computeEigenVectors,
                                B, BInv);
        }
    }

private:
    std::vector<std::shared_ptr<SingleSolver>> d_solvers;
    BlockSparsityPattern                        d_coupling;
};
```

---

## What Remains in `ksdft/` — Now Very Thin

```cpp
// ksdft/SpinorMultiVector.h
// A BlockMultiVector with exactly 2 blocks (↑ and ↓) plus spin density computation.
// Everything else is inherited LA.
template <typename ValueType, utils::MemorySpace memorySpace>
class SpinorMultiVector
    : public linearAlgebra::BlockMultiVector<ValueType, memorySpace>
{
public:
    // Collinear:
    //   numVectorsPerBlock = {N/2, N/2}
    //   mode    = COLUMN_PARTITIONED
    //   coupling = BlockSparsityPattern::diagonal(2)
    // Non-collinear:
    //   numVectorsPerBlock = {N, N}
    //   mode    = ROW_PARTITIONED
    //   coupling = BlockSparsityPattern::full(2)
    SpinorMultiVector(
        std::shared_ptr<const utils::MPIPatternP2P<memorySpace>> spatialPattern,
        size_type N, bool isNonCollinear,
        std::shared_ptr<LinAlgOpContext<memorySpace>> linAlgOpContext);

    // The ONLY ksdft-specific method — everything else is inherited LA.
    // Always fills 4 Pauli components [n, mz, mx, my].
    // Collinear:     uses DensityCalculator::computeRho twice; mx=my=0 from structure.
    // Non-collinear: same plus cross term; fills all 4 components.
    void computeSpinDensity(
        const std::vector<double>& occupation,
        quadrature::QuadratureValuesContainer<double, memorySpaceHost>& rho) const;
};

// ksdft/SpinorHamiltonian.h
template <...>
class SpinorHamiltonian : public linearAlgebra::BlockOperatorContext<...> {
    void update(const QuadratureValuesContainer<double>& rho);
    // apply() from BlockOperatorContext — uses KohnShamOperatorContextFE internally
};

// ksdft/SpinorKohnShamDFT.h
template <...>
class SpinorKohnShamDFT {
    SpinorMultiVector<ValueType, memorySpace> d_waveFunctions; // unified
    SpinorHamiltonian<...>                   d_H, d_S, d_SInv;
    BlockHermitianIterativeEigenSolver<...>  d_solver;         // in linearAlgebra/

    void solve() {
        for (int scf = 0; scf < d_maxIter; ++scf) {
            d_solver.solve(d_H, d_eigenValues, d_waveFunctions, true, d_S, d_SInv);
            d_waveFunctions.computeSpinDensity(d_occ, d_rho); // only DFT-specific line
            d_mixing.mix(d_rho);
            d_H.update(d_rho);
        }
    }
};
```

---

## Why `CollinearSpinorMultiVector` and `NonCollinearSpinorMultiVector` Disappear

They were never two classes — they were one class with two **parameterizations** of
`BlockMultiVector`:

| Parameter | Collinear | Non-collinear |
|---|---|---|
| `numVectorsPerBlock` | `{N/2, N/2}` | `{N, N}` |
| `numBands` | `N` | `N` |
| `storageMode` | `COLUMN_PARTITIONED` | `ROW_PARTITIONED` |
| `coupling` | `diagonal(2)` | `full(2)` |

`blockInnerProduct`, `blockRotate`, and `blockDiagonalize` inspect `storageMode` and
`sparsityPattern` from the vector itself — **no branching in the caller**. The collinear case
runs 4× fewer LAPACK/DGEMM operations because the sparsity pattern eliminates those calls at
the operation level.

---

## Complete Module Map

```
linearAlgebra/
  BlockSparsityPattern.h               diagonal(n), full(n), isNonZero(i,j)
  BlockMultiVector.h                   nBlocks MultiVectors + storageMode + sparsity
  BlockOperatorContext.h               abstract, block-aware apply()
  BlockDiagonalOperatorContext.h       drives existing OperatorContext per block
  BlockHermitianIterativeEigenSolver.h drives existing HermitianIterativeEigenSolver per block
  blockInnerProduct (free function)    efficient block-aware inner product
  blockRotate       (free function)    efficient block-aware rotation
  blockDiagonalize  (free function)    efficient block-aware subspace diagonalization

  [EXISTING — completely unchanged]
  MultiVector.h, OperatorContext.h
  HermitianIterativeEigenSolver.h, ChebyshevFilteredEigenSolver.h
  RayleighRitzEigenSolver.h

ksdft/
  SpinorMultiVector.h                  BlockMultiVector<2 blocks> + computeSpinDensity
  SpinorHamiltonian.h                  BlockOperatorContext + update(rho)
  SpinorKohnShamDFT.h                  SCF driver (one DFT line, rest is LA)

  [EXISTING — completely unchanged]
  KohnShamOperatorContextFE.h, KohnShamEigenSolver.h
  DensityCalculator.h, MixingScheme.h
  Hamiltonian.h, KineticFE.h, ElectrostaticFE.h, ...
```

---

---

# `blockInnerProduct`: Diagonal and Full Coupling Explained

## Setup

Use M = 2 (spatial DOFs per block), N = 4 total bands.

- **Collinear** (diagonal coupling): `numVectorsPerBlock = {2, 2}`, `mode = COLUMN_PARTITIONED`
- **Non-collinear** (full coupling): `numVectorsPerBlock = {4, 4}`, `mode = ROW_PARTITIONED`

The `MultiVector` storage is row-major with **vector index fastest**:

```
block(s) of shape M × numVectorsInBlock(s):

row 0 (DOF 1): [band_0,  band_1, ...]
row 1 (DOF 2): [band_0,  band_1, ...]
```

---

## Case 1: Diagonal Coupling (Collinear, `COLUMN_PARTITIONED`)

**Physical storage** — two `2 × 2` MultiVectors:

```
X.block(0)  [2×2, bands 0..1, ↑]:     X.block(1)  [2×2, bands 2..3, ↓]:
┌───────────┐                          ┌───────────┐
│ 1   2     │  ← DOF 1                │ 5   6     │  ← DOF 1
│ 3   4     │  ← DOF 2                │ 7   8     │  ← DOF 2
└───────────┘                          └───────────┘

Y.block(0)  [2×2, bands 0..1, ↑]:     Y.block(1)  [2×2, bands 2..3, ↓]:
┌───────────┐                          ┌───────────┐
│ a   b     │                          │ e   f     │
│ c   d     │                          │ g   h     │
└───────────┘                          └───────────┘
```

**Logical view** — the `2M × N = 4 × 4` matrix (columns = bands, rows = spinor DOFs):

```
           band 0  band 1  band 2  band 3
DOF 1, ↑:  [ 1      2      0      0  ]
DOF 2, ↑:  [ 3      4      0      0  ]
DOF 1, ↓:  [ 0      0      5      6  ]
DOF 2, ↓:  [ 0      0      7      8  ]
```

The zero blocks are the physics — collinear ↑ eigenstates have no ↓ component.

**Computing X†Y (4 × 4)**:

Because X has disjoint column ranges per block, the product decomposes exactly:

```
X†Y = [X↑†  0  ] [Y↑  0 ]  =  [X↑†Y↑     0    ]
      [ 0   X↓†] [ 0  Y↓]     [  0     X↓†Y↓ ]
```

Only two `2 × 2` DGEMMs, placed at their block offsets in the `4 × 4` result:

```
DGEMM 1:  X.block(0)† · Y.block(0)  →  result[rows 0..1, cols 0..1]
          [1  3] [a  b]   [1a+3c   1b+3d]
          [2  4] [c  d] = [2a+4c   2b+4d]

DGEMM 2:  X.block(1)† · Y.block(1)  →  result[rows 2..3, cols 2..3]
          [5  7] [e  f]   [5e+7g   5f+7h]
          [6  8] [g  h] = [6e+8g   6f+8h]
```

**Result (4 × 4)**:

```
         band 0     band 1     band 2     band 3
band 0: [1a+3c      1b+3d      0          0     ]
band 1: [2a+4c      2b+4d      0          0     ]
band 2: [0          0          5e+7g      5f+7h ]
band 3: [0          0          6e+8g      6f+8h ]
```

The two off-diagonal `2 × 2` blocks are **exactly zero** — not computed, not stored.

---

## Case 2: Full Coupling (Non-Collinear, `ROW_PARTITIONED`)

**Physical storage** — two `2 × 4` MultiVectors, each holding all 4 spinor bands:

```
X.block(0)  [2×4, ↑ components of bands 0..3]:
┌──────────────────┐
│ 1   2   3   4    │  ← DOF 1
│ 5   6   7   8    │  ← DOF 2
└──────────────────┘

X.block(1)  [2×4, ↓ components of bands 0..3]:
┌──────────────────┐
│ a   b   c   d    │  ← DOF 1
│ e   f   g   h    │  ← DOF 2
└──────────────────┘

Y.block(0), Y.block(1) same shape, entries A..H and α..θ
```

**Logical view** — the `2M × N = 4 × 4` matrix:

```
           band 0  band 1  band 2  band 3
DOF 1, ↑:  [ 1      2      3      4  ]
DOF 2, ↑:  [ 5      6      7      8  ]
DOF 1, ↓:  [ a      b      c      d  ]
DOF 2, ↓:  [ e      f      g      h  ]
```

Every column has non-zero entries in both the ↑ and ↓ rows — each column is a full spinor.

**Computing X†Y (N × N = 4 × 4)**:

```
X†Y = [X↑†  X↓†] [Y↑]  =  X↑†Y↑  +  X↓†Y↓
                  [Y↓]
```

Two `4 × 4` DGEMMs **accumulate into the same result matrix**:

```
DGEMM 1 (β=0):  X.block(0)† · Y.block(0)  →  result   (write)
                [1  5]ᵀ [A  B  C  D]   [1A+5E   1B+5F   1C+5G   1D+5H]
                [2  6]  [E  F  G  H] = [2A+6E   2B+6F   2C+6G   2D+6H]
                [3  7]                  [3A+7E   3B+7F   3C+7G   3D+7H]
                [4  8]                  [4A+8E   4B+8F   4C+8G   4D+8H]

DGEMM 2 (β=1):  X.block(1)† · Y.block(1)  →  result   (accumulate)
                [a  e]ᵀ [α  β  γ  δ]   [aα+eε   aβ+eζ   aγ+eη   aδ+eθ]
                [b  f]  [ε  ζ  η  θ] + [bα+fε   bβ+fζ   bγ+fη   bδ+fθ]
                [c  g]                  [cα+gε   cβ+gζ   cγ+gη   cδ+gθ]
                [d  h]                  [dα+hε   dβ+hζ   dγ+hη   dδ+hθ]
```

**Result (4 × 4)**: the sum — a fully dense matrix where every entry involves contributions
from both spin components.

---

## Why the Column Offset Is the Key Structural Difference

```
Collinear (COLUMN_PARTITIONED):          Non-collinear (ROW_PARTITIONED):

block(0) owns bands {0, 1}               block(0) spans bands {0, 1, 2, 3}
block(1) owns bands {2, 3}               block(1) spans bands {0, 1, 2, 3}
colOffset = [0,  2,  4]                  colOffset = [0,  0,  —]
               ↑   ↑                                   ↑   ↑
           block0 block1                     both blocks → same column 0
```

For collinear, each DGEMM writes to a *different region* of the result.
For non-collinear, both DGEMMs write to *the same `N × N` region* with `beta=1` accumulation.

---

## The `blockInnerProduct` Implementation

```cpp
template <typename ValueType, utils::MemorySpace memorySpace>
void blockInnerProduct(
    const BlockMultiVector<ValueType, memorySpace>& X,
    const BlockMultiVector<ValueType, memorySpace>& Y,
    utils::MemoryStorage<ValueType, memorySpace>&   result)
{
    const size_type N = X.numBands();  // logical bands: 4 in both examples
    result.resize(N * N, ValueType(0));

    if (X.storageMode() == BlockStorageMode::COLUMN_PARTITIONED) {
        // Collinear: each block owns a distinct column range in the result.
        // Only (s,t) pairs in the sparsity pattern are computed.
        size_type colS = 0;
        for (size_type s = 0; s < X.numBlocks(); ++s) {
            size_type colT = 0;
            for (size_type t = 0; t < Y.numBlocks(); ++t) {
                if (X.sparsityPattern().isNonZero(s, t))
                    // Writes to result[colS : colS+Ns, colT : colT+Nt]
                    blasLapack::gemm<ConjTrans, NoTrans>(
                        X.block(s), Y.block(t),
                        result.data() + colS * N + colT,
                        /*ldC=*/N, /*beta=*/1.0);
                colT += Y.numVectorsInBlock(t);
            }
            colS += X.numVectorsInBlock(s);
        }
    }
    else {  // ROW_PARTITIONED — non-collinear
        // All blocks contribute to the SAME N×N result, summing spin components.
        for (size_type s = 0; s < X.numBlocks(); ++s)
            blasLapack::gemm<ConjTrans, NoTrans>(
                X.block(s), Y.block(s),
                result.data(),          // always column offset 0
                /*ldC=*/N,
                /*beta=*/(s == 0 ? 0.0 : 1.0));  // write first, accumulate rest
    }
}
```

---

## Side-by-Side Summary

```
                    Collinear                    Non-collinear
                  (diagonal coupling)            (full coupling)
                  COLUMN_PARTITIONED             ROW_PARTITIONED
──────────────────────────────────────────────────────────────────
numVectorsPerBlock  {2, 2}                       {4, 4}
numBands (N)        4                            4
result shape        4×4                          4×4
result structure    block-diagonal               dense

DGEMM 1             block(0)† · block_Y(0)       block(0)† · block_Y(0)
                    → result[0:2, 0:2]           → result[0:4, 0:4]  (write)

DGEMM 2             block(1)† · block_Y(1)       block(1)† · block_Y(1)
                    → result[2:4, 2:4]           → result[0:4, 0:4]  (accumulate)

DGEMMs skipped      2 off-diagonal               0

DGEMM size          2×2×2 = 8 mults each         4×4×2 = 32 mults each
Total multiplications  16                          64   (4× more)
```

The 4× cost ratio is the unavoidable physics cost of non-collinear DFT — the spinor coupling
forces the full inner product. The diagonal case achieves the theoretical minimum by skipping
exactly the blocks that are structurally zero.




MultiVectorBlockedSpace(mpiPatterznP2P, isProductSpace, numSpaces, numVectors (total vectors that belong to the blocked space(defined by mpiPatterznP2P, isProductSpace, numSpaces))) and is a derived class of  MultiVector. 

IsProductSpace==True (non - collinear)
numFlattenedComponents=numSpaces(second fstsenst) * numVectors (fastest)

IsProductSpace==False (colinear , unolarized)
numFlattenedComponents=numSpaces (second fstsenst) * (numVectors/numSpaces) (fastest) =numVectors
 
numSpacesDirectSum = mvbs.isProductSpace ? 1: mvbs.getBlockSize()

MultivectorOps - (inputs , outputs )
1. FECellWise (DiscontDataOps) Multivector -> Memstrorage (M slowest , Nfattened fastest )
2. Rotation (Y = XD) (Multivector , numSpacesDirectSum * Scalapacks -> Multivector)
3. Projection X^T Op X , (OperatorContext , Multivector ->  numSpacesDirectSum * Scalapack)
4. StridedBatchedCopy 

P2C , C2P - Use Multivector.sparsity

BlockedOperator :: 

numSpacesDirectProduct (fastest), M (second fastest), numSpacesDirectSum (slowest) (different read head) std::vector<Memorystorage> for Veff


I think mathematically, we do not have a direct sum space in the collinear case. It's still a product space, but with trivial zeros for one of the two spaces in the products. So, our class should actually be called MultiVectorProductSpace. In fact, we need not have the same dimension for each of the spaces in the product space. For instance, we can have v \in R^M1 x R^M2 x R^M3 x ..... For our case, we have just product of two spaces as well as M1=M2. We should keep MultiVectorProductSpace as generic (allow for M1 != M2 != M3 ...). It will require more bookkeeping, so for now we can keep MultiVectorProductSpace as a pure virtual or have it throw  NotImplemented. We can just implement something called MultiVectorProductSpaceTiled which derives from MultiVectorProductSpace and will have M1 = M2 = M3 = .... (and hence will take in just one MPIPatternP2P).

Also, I realized that the sparsity of MultiVectorProductSpaceTiled in the case of collinear is not a property of the product space but of the form of the operator acting on it (the block diagonal form of the Hamiltonian). In that sense, we are making the mistake of putting an operator's property inside a vector