# There are three different ways which ifdef DFTEFE_WITH_DEVICE can come for CPU-GPU code:

## Class store Device data members and uses them to call device kernels internally - Templating the class solves the issue.

Example : 
`void`
       `DensityCalculator<memorySpace>:: computeRho(`
         `const std::vector<RealType> &occupation,`
         `const linearAlgebra::MultiVector<ValueTypeBasisCoeff, memorySpace>`
           `&                                                           waveFunc,`
         `quadrature::QuadratureValuesContainer<RealType, memorySpaceHost> &rho);`
 `{`
 `// uses computeRhoInBatch internally`
 `}`

 One can create templated computeRhoInBatch which can do the job , 
 `    template <typename ValueType,`
                 `typename RealType, `
                 `utils::MemorySpace memorySpace>`
     `class DensityCalculatorKernels`
     `{`
     `public:`
       `static void`
       `computeRhoInBatch(`
         `const utils::MemoryStorage<RealType, memorySpace> &occupationInBatch,`
         `quadrature::QuadratureValuesContainer<ValueType, memorySpace>`
           `&psiBatchQuad,`
         `quadrature::QuadratureValuesContainer<RealType, memorySpace>`
           `&modPsiSqBatchQuad,`
         `std::shared_ptr<const quadrature::QuadratureRuleContainer>`
           `quadRuleContainer,`
         `quadrature::QuadratureValuesContainer<RealType, memorySpace> &rhoBatch,`
         `linearAlgebra::LinAlgOpContext<memorySpace> &linAlgOpContext);`
     `}; `


 `#ifdef DFTEFE_WITH_DEVICE`
     `template <typename ValueType, typename RealType>`
     `class DensityCalculatorKernels<ValueType, RealType,`
                                    `utils::MemorySpace::DEVICE>`
     `{`
     `public:`
       `static void`
       `computeRhoInBatch(`
         `const utils::MemoryStorage<RealType, utils::MemorySpace::DEVICE> &occupationInBatch,`
         `quadrature::QuadratureValuesContainer<ValueType, utils::MemorySpace::DEVICE>`
           `&psiBatchQuad,`
         `quadrature::QuadratureValuesContainer<RealType, utils::MemorySpace::DEVICE>`
           `&modPsiSqBatchQuad,`
         `std::shared_ptr<const quadrature::QuadratureRuleContainer>`
           `quadRuleContainer,`
         `quadrature::QuadratureValuesContainer<RealType, utils::MemorySpace::DEVICE> &rhoBatch,`
         `linearAlgebra::LinAlgOpContext<utils::MemorySpace::DEVICE> &linAlgOpContext);`
     `}; // end of class DensityCalculatorKernels`
 `#endif`


## Base Class Host member functions compute in Device internally or host internally in derived class based on host member function template in the base class.

 Example: `ScalarSpatialFunctionObj.eval<memorySpace>(const size_type numPoints, const double *t, Q *q)`

 //Base class
  `   class ScalarSpatialFunction`
     `{`
       `template <MemorySpace memorySpace>`
       `void`
       `eval(const size_type numPoints, const double *t, Q *q) const`
       `{`
         `if constexpr (memorySpace == MemorySpace::DEVICE)`
           `{`
 `#ifdef DFTEFE_WITH_DEVICE`
             `evalDevice(numPoints, t, q);`
 `#else`
             `utils::throwException(`
               `false,`
               `"eval<DEVICE>() called but DEVICE support not compiled.");`
 `#endif`
           `}`
         `else`
           `{`
             `evalHost(numPoints, t, q);`
           `}`
       `}`
     `protected:`
       `virtual void`
       `evalHost(size_type numPoints, const double *t, Q *q) const`
       `{`
         `utils::throwException(`
           `false,`
           `"evalHost() not implemented for this ScalarSpatialFunction.");`
       `}`

 `#ifdef DFTEFE_WITH_DEVICE`
       `virtual void`
       `evalDevice(size_type numPoints, const double *t, Q *q) const`
       `{`
         `utils::throwException(`
           `false,`
           `"evalDevice() not implemented for this ScalarSpatialFunction.");`
       `}`
 `#endif`
 `}`

 //Derived class
 `    class SmearChargePotentialFunction : public ScalarSpatialFunctionReal`
     `{`
     `protected:`
       `void`
       `evalHost(size_type      numPoints,`
                `const double * t,`
                `double *       q) const override; `

 `#ifdef DFTEFE_WITH_DEVICE`
       `void`
       `evalDevice(size_type      numPoints,`
                  `const double * t,`
                  `double *       q) const override;`
 `#endif`
 `}`
  Also templating the class solves the issue. But that will require more changes. So this is an alternative path. Also restrict this to just utils functions.


## Class has Device member functions  which can be used inside device kernels - requires ifdef in current DFTEFE design ( also not very easy for base - derived type class member functions. Also hostClassObj->memberFunction  doesn’t work. One needs to transfer the hostClassObjPtr   to deviceClassObjPtr first.

I dont know how to do. Claude suggested for the Derived class DeviceView which exposes the internal datamembers. But this does not have the polymorphism. 

//In SphericalDataNumerical.h

namespace dftefe
{
  namespace atoms
  {
    class SphericalDataNumerical : public SphericalData
    {

      struct DeviceView
      {
        utils::SplineDeviceView radialSpline;
        int    l, m, mEff;
        double constant;
        double cutoff;
        double smoothness;
        double polarAngleTolerance;

        DFTEFE_DEVICE_FUNC double
        getValueDevice(const double *point, const double *origin) const;
      };

      DeviceView
      getDeviceView() const;

      DFTEFE_DEVICE_FUNC double
      getValueDevice(const double *point, const double *origin) const;
#endif             
#ifdef DFTEFE_WITH_DEVICE

private:
#ifdef DFTEFE_WITH_DEVICE
      DeviceView d_deviceView;
#endif

//In SphericalDataNumerical.cpp

#ifdef DFTEFE_WITH_DEVICE
      d_deviceView = getDeviceView();

    SphericalDataNumerical::DeviceView
    SphericalDataNumerical::getDeviceView() const
    {
      const int  l = d_qNumbers[1];
      const int  m = d_qNumbers[2];
      DeviceView v;
      v.radialSpline        = d_spline->getDeviceView();
      v.l                   = l;
      v.m                   = m;
      v.mEff                = std::abs(m);
      v.constant            = Clm(l, m) * Dm(m);
      v.cutoff              = d_cutoff;
      v.smoothness          = d_smoothness;
      v.polarAngleTolerance = d_polarAngleTolerance;
      return v;
    }
#endif

// In SphericalDataNumericalDeviceKernels.h
   DFTEFE_DEVICE_FUNC double
    SphericalDataNumerical::DeviceView::getValueDevice(
      const double *point,
      const double *origin) const
    {
      double shifted[3] = {point[0] - origin[0],
                           point[1] - origin[1],
                           point[2] - origin[2]};

      double r, theta, phi;
      deviceCartesianToSpherical(shifted, r, theta, phi, polarAngleTolerance);

      if (r > cutoff + cutoff / smoothness)
        return 0.0;

      const double radialValue  = utils::SplineEvalDevice(radialSpline, r);
      const double cutoffValue  = smoothCutoffValueDevice(r, cutoff, smoothness);
      const double plm          = devicePlm(l, mEff, cos(theta));
      const double qm           = deviceQm(m, phi);

      return radialValue * cutoffValue * constant * plm * qm;
    }

    // SphericalDataNumerical::getValueDevice
    // Device method on the class itself — delegates to d_deviceView.
    // Requires the SphericalDataNumerical object to be in managed/unified memory.
    DFTEFE_DEVICE_FUNC double
    SphericalDataNumerical::getValueDevice(const double *point,
                                           const double *origin) const
    {
      return d_deviceView.getValueDevice(point, origin);
    }

  } // namespace atoms
} // namespace dftefe
