1. Add LinAlgOpContextContainer.h which contains std::map<MemorySpace, std::variant<LinearAlgOpContextBase>>
1. Modify the lapackpp device calls of BlasLapack.h. (Currently implemented via the lapckpp host calls.)
1. BlasLapack `using LapackInt = int64_t` 