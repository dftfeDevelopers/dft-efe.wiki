### LinearAlgebra

1. Add LinAlgOpContextContainer.h which contains std::map<MemorySpace, std::variant<LinearAlgOpContextBase>>.
1. Modify the lapackpp device calls of BlasLapack.h. (Currently implemented via the lapckpp host calls.).
1. BlasLapack.h assumes using `LapackInt = int64_t` for lapackpp function input parameters requiring pointers e.g. pivot array in LU decomposition (lapack::getri)