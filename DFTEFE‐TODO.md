### Atoms
1. No need to read, store m values (QNumber[2]) as, in a given l, m is fixed from -l to l with same f_nl(r). This will reduce some flops.
### LinearAlgebra

1. Add LinAlgOpContextContainer.h which contains std::map<MemorySpace, std::variant<LinearAlgOpContextBase>>.
1. Modify the lapackpp device calls of BlasLapack.h. (Currently implemented via the lapckpp host calls.).
1. BlasLapack.h assumes using `LapackInt = int64_t` for lapackpp function input parameters requiring pointers e.g. pivot array in LU decomposition (lapack::getri)
1. Implement MultiPassCholesky with efficient way to calculate minimum eigenValue of overlap matrix.
1. Extend the multivector constructor to generate random multivector using utils::RandNumGen
1. Exception case is wrong (check other exceptions here)? [this](https://github.com/dftfeDevelopers/dft-efe/blob/8a64cdd98171d36ad876551aac14112abdbb5132/src/linearAlgebra/BlasLapack.t.cpp#L21)
1. Implement Batched CHFSI implementation.

### Utils
1. Extend the RandNumGenerator to normal distribution and add memoryspace template. Write GPU kernel for rand num generator.

### Basis
1. Remove dealii exposure from BasisDataStorage derived classes. This will be done by having an evaluate function in DofHandler like
`evaluateFEValues(list of parameteric points,`
`range of cell Ids,`
`list of evaluate flags,`
`list/map of MemoryStorage to store the values)`
In the above, list of evaluate flags can be enums or bools to determine what all quantities to evaluate (values, gradients, Hessian, Jacobian or its inverse etc).
1. Forking of the getBasisFunctionGrad(cell range in std::pair, std::vector<strides>) and  getBasisFunctionValue(cell range in std::pair, std::vector<strides>) in BasisDataStorage depending on how the basis data is stored (i.e. for grad data, classical dofs with cellwise inverseJacobian storage and enrichment dofs, direct evaluation of the enrichment function gradients)
1. Compute MInv for enrichment ids using overlap of enrichment functions in atoms which are local to the processor. This is a more efficient (without MPI) and approximate MInv.
1. Compute diagonal of <N_i|N_j> for hanging node constraint case more accurately. i.e. instead of adding the diagonal entries , take the <N_i_parent|N_j_child> entries also. 
1. Divide the AtomIdsPartition into:
    * AtomIdsPartition(std::vector<std::pair<(std::vector<double>)atomCoords, (std::string)atomSymbols>>, std::unordered_map<(std::string)atomSymbol, (double)cutoffRadius>>) where based on the cutoffRadius one can store the locallyOwned and Ghost atomIds. 
    * Then have AtomIdsRenumber(AtomIdsPartition) that does the renumbering of the atom ids with the currently implemented AtomIdsPartitioner. (Reminder: Renumbering of atom is important for numbering of enrichment ids because the MPIPatternP2P takes a contiguous set of locallyOwnedIds.)
    * This will optimize the adaptive quadrature where only some enrichment fns (with enrichment fn cutoff is used) will be evaluated based on atomcoordinates. This will also optimize in all functions in in electrostaticfe in ksdft (where smeared charge cutoff is used) and other classes where atomcoordinatesvec are taken as input. 
1. Implement R-tree algorithm for the EnrichmentIdsPartition and new AtomidsPartition for checking whether a spherically symmetric enrichment dof is inside a bounding box or not.
1. Check for non periodic case that enrichment functions do not spill to boundary.
1. Edit [this](https://github.com/dftfeDevelopers/dft-efe/blob/8a64cdd98171d36ad876551aac14112abdbb5132/src/basis/EFEBasisDataStorageDealii.t.cpp#L395) after making changes in linalgopcontext before gpu compilation.
1. Change maxCellTimesBlockVec to maxCellBlock in FEBasisOpertions.t.cpp input
1. Change FeBasisOperations::ComputeFEMatrices to take L1Op1 f L2Op2 and L1 Op L2 cases generally.
1. Modify EnrichmentIdsPartition if the domain has non-orthogonal domainVectors.
1. Periodic implementation of basis: EnrichmentIdsPartition will change as enrichment fns can spill and come from other side of domain. (note: proper checks for periodic , non-periodic combined case of the bounding domain)
1. In EFEBasisDataStorage and OverlapOperator , remove the if else in clasical and enrichment dof cell loops, and use for loops to vectorize the loops. [this](https://github.com/dftfeDevelopers/dft-efe/blob/8a64cdd98171d36ad876551aac14112abdbb5132/src/basis/EFEBasisDataStorageDealii.t.cpp#L533)

### Electrostatics

1. Do the construction of the Laplacian and the Jacobi preconditioner only once i.e. implement the reinit. (As rho is input in every scf). For the PoissonProblem

### Ksdft

1. Add bisection method for getting initial guess of newton raphson solve
1. Edit [this](https://github.com/dftfeDevelopers/dft-efe/blob/b509805b514314692d7772017b4f4509deca64da/src/ksdft/MixingScheme.t.cpp#L206) after making changes in linalgopcontext before gpu compilation.
1. KSDFT classes and the individual Hamiltonian should take in quadRuleContainer (not feBasisDataStorage) as inputs. The FEBD should be created within the functional. Have appropriate getter functions for post-processing and force calculations.
1. Make waveFnInitialGuess and eigenVector as the same memory.
1. Currently using KSDFTDefaults::MAX_KINENG_WAVEFN_BATCH_SIZE in defaults because KE evalustion blows up peak memory. Remove it.

### General Optimizations/Concerns
1. Check for ThrowException and replace with asserts.
1. Enrichment function evaluations may be optimized by getting values for std::vector of points.
1. Are we doing std::vector::push_back() properly at all places.