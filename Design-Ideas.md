There are three different ways which ifdef DFTEFE_WITH_DEVICE can come for CPU-GPU code:

Class store Device data members and uses them to call device kernels internally - Templating the class solves the issue.

Example : 
void
### # # #       DensityCalculator<memorySpace> :: computeRho(
### # # #         const std::vector<RealType> &occupation,
### # # #         const linearAlgebra::MultiVector<ValueTypeBasisCoeff, memorySpace>
### # # #           &                                                           waveFunc,
### # # #         quadrature::QuadratureValuesContainer<RealType, memorySpaceHost> &rho);
### # # # {
### # # # // uses computeRhoInBatch internally
### # # # }

### # # # One can create templated computeRhoInBatch which can do the job , 
### # # #     template <typename ValueType,
### # # #                 typename RealType, 
### # # #                 utils::MemorySpace memorySpace>
### # # #     class DensityCalculatorKernels
### # # #     {
### # # #     public:
### # # #       static void
### # # #       computeRhoInBatch(
### # # #         const utils::MemoryStorage<RealType, memorySpace> &occupationInBatch,
### # # #         quadrature::QuadratureValuesContainer<ValueType, memorySpace>
### # # #           &psiBatchQuad,
### # # #         quadrature::QuadratureValuesContainer<RealType, memorySpace>
### # # #           &modPsiSqBatchQuad,
### # # #         std::shared_ptr<const quadrature::QuadratureRuleContainer>
### # # #           quadRuleContainer,
### # # #         quadrature::QuadratureValuesContainer<RealType, memorySpace> &rhoBatch,
### # # #         linearAlgebra::LinAlgOpContext<memorySpace> &linAlgOpContext);
### # # #     }; 


### # # # #ifdef DFTEFE_WITH_DEVICE
### # # #     template <typename ValueType, typename RealType>
### # # #     class DensityCalculatorKernels<ValueType, RealType,
### # # #                                    utils::MemorySpace::DEVICE>
### # # #     {
### # # #     public:
### # # #       static void
### # # #       computeRhoInBatch(
### # # #         const utils::MemoryStorage<RealType, utils::MemorySpace::DEVICE> &occupationInBatch,
### # # #         quadrature::QuadratureValuesContainer<ValueType, utils::MemorySpace::DEVICE>
### # # #           &psiBatchQuad,
### # # #         quadrature::QuadratureValuesContainer<RealType, utils::MemorySpace::DEVICE>
### # # #           &modPsiSqBatchQuad,
### # # #         std::shared_ptr<const quadrature::QuadratureRuleContainer>
### # # #           quadRuleContainer,
### # # #         quadrature::QuadratureValuesContainer<RealType, utils::MemorySpace::DEVICE> &rhoBatch,
### # # #         linearAlgebra::LinAlgOpContext<utils::MemorySpace::DEVICE> &linAlgOpContext);
### # # #     }; // end of class DensityCalculatorKernels
### # # # #endif


### # # # Base Class Host member functions compute in Device internally or host internally in derived class based on host member function template in the base class.

### # # # Example: ScalarSpatialFunctionObj.eval<memorySpace>(const size_type numPoints, const double *t, Q *q)

### # # # //Base class
### # # #     class ScalarSpatialFunction
### # # #     {
### # # #       template <MemorySpace memorySpace>
### # # #       void
### # # #       eval(const size_type numPoints, const double *t, Q *q) const
### # # #       {
### # # #         if constexpr (memorySpace == MemorySpace::DEVICE)
### # # #           {
### # # # #ifdef DFTEFE_WITH_DEVICE
### # # #             evalDevice(numPoints, t, q);
### # # # #else
### # # #             utils::throwException(
### # # #               false,
### # # #               "eval<DEVICE>() called but DEVICE support not compiled.");
### # # # #endif
### # # #           }
### # # #         else
### # # #           {
### # # #             evalHost(numPoints, t, q);
### # # #           }
### # # #       }
### # # #     protected:
### # # #       virtual void
### # # #       evalHost(size_type numPoints, const double *t, Q *q) const
### # # #       {
### # # #         utils::throwException(
### # # #           false,
### # # #           "evalHost() not implemented for this ScalarSpatialFunction.");
### # # #       }

### # # # #ifdef DFTEFE_WITH_DEVICE
### # # #       virtual void
### # # #       evalDevice(size_type numPoints, const double *t, Q *q) const
### # # #       {
### # # #         utils::throwException(
### # # #           false,
### # # #           "evalDevice() not implemented for this ScalarSpatialFunction.");
### # # #       }
### # # # #endif
### # # # }

### # # # //Derived class
### # # #     class SmearChargePotentialFunction : public ScalarSpatialFunctionReal
### # # #     {
### # # #     protected:
### # # #       void
### # # #       evalHost(size_type      numPoints,
### # # #                const double * t,
### # # #                double *       q) const override; 

### # # # #ifdef DFTEFE_WITH_DEVICE
### # # #       void
### # # #       evalDevice(size_type      numPoints,
### # # #                  const double * t,
### # # #                  double *       q) const override;
### # # # #endif
### # # # }
### # # #  Also templating the class solves the issue. But that will require more changes. So this is an alternative path. 


Class has Device member functions  which can be used inside device kernels - requires ifdef in current DFTEFE design ( also not very easy for base -derived type class member functions. Also hostClassObj->memberFunction  doesn’t work. One needs to transfer the hostClassObjPtr   to deviceClassObjPtr first.