# CPU–GPU `#ifdef DFTEFE_WITH_DEVICE` Design Patterns in DFTEFE

There are three distinct ways `#ifdef DFTEFE_WITH_DEVICE` appears in DFTEFE.

---

# 1. Class stores device data members and launches device kernels internally

**Preferred approach:** template the class on `MemorySpace`.

This is the cleanest design when the class owns memory-space-specific data.

## Example

```cpp
template <utils::MemorySpace memorySpace>
class DensityCalculator
{
public:
  void computeRho(
    const std::vector<RealType> &occupation,
    const linearAlgebra::MultiVector<ValueTypeBasisCoeff, memorySpace>
      &waveFunc,
    quadrature::QuadratureValuesContainer<RealType,
                                          utils::MemorySpace::HOST> &rho);
};
```

Implementation:

```cpp
template <utils::MemorySpace memorySpace>
void DensityCalculator<memorySpace>::computeRho(
  const std::vector<RealType> &occupation,
  const linearAlgebra::MultiVector<ValueTypeBasisCoeff, memorySpace>
    &waveFunc,
  quadrature::QuadratureValuesContainer<RealType,
                                        utils::MemorySpace::HOST> &rho)
{
  // internally calls computeRhoInBatch(...)
}
```

## Kernel dispatch helper

```cpp
template <
  typename ValueType,
  typename RealType,
  utils::MemorySpace memorySpace>
class DensityCalculatorKernels
{
public:
  static void computeRhoInBatch(
    const utils::MemoryStorage<RealType, memorySpace> &occupationInBatch,
    quadrature::QuadratureValuesContainer<ValueType, memorySpace>
      &psiBatchQuad,
    quadrature::QuadratureValuesContainer<RealType, memorySpace>
      &modPsiSqBatchQuad,
    std::shared_ptr<const quadrature::QuadratureRuleContainer>
      quadRuleContainer,
    quadrature::QuadratureValuesContainer<RealType, memorySpace>
      &rhoBatch,
    linearAlgebra::LinAlgOpContext<memorySpace>
      &linAlgOpContext);
};
```

## Device specialization

```cpp
#ifdef DFTEFE_WITH_DEVICE

template <typename ValueType, typename RealType>
class DensityCalculatorKernels<
  ValueType,
  RealType,
  utils::MemorySpace::DEVICE>
{
public:
  static void computeRhoInBatch(
    const utils::MemoryStorage<
      RealType,
      utils::MemorySpace::DEVICE> &occupationInBatch,

    quadrature::QuadratureValuesContainer<
      ValueType,
      utils::MemorySpace::DEVICE> &psiBatchQuad,

    quadrature::QuadratureValuesContainer<
      RealType,
      utils::MemorySpace::DEVICE> &modPsiSqBatchQuad,

    std::shared_ptr<const quadrature::QuadratureRuleContainer>
      quadRuleContainer,

    quadrature::QuadratureValuesContainer<
      RealType,
      utils::MemorySpace::DEVICE> &rhoBatch,

    linearAlgebra::LinAlgOpContext<
      utils::MemorySpace::DEVICE> &linAlgOpContext);
};

#endif
```

### Why this works

The memory space is resolved at compile time, so no runtime branching is needed.

---

# 2. Base class exposes host API and internally dispatches to host/device implementations

**Alternative when templating the class would require large refactoring.**

This pattern keeps the external interface unchanged.

## Base class

```cpp
class ScalarSpatialFunction
{
public:
  template <utils::MemorySpace memorySpace>
  void eval(
    const size_type numPoints,
    const double   *t,
    Q              *q) const
  {
    if constexpr (memorySpace == utils::MemorySpace::DEVICE)
    {
#ifdef DFTEFE_WITH_DEVICE
      evalDevice(numPoints, t, q);
#else
      utils::throwException(
        false,
        "eval<DEVICE>() called but DEVICE support not compiled.");
#endif
    }
    else
    {
      evalHost(numPoints, t, q);
    }
  }

protected:
  virtual void evalHost(
    size_type      numPoints,
    const double  *t,
    Q             *q) const
  {
    utils::throwException(
      false,
      "evalHost() not implemented.");
  }

#ifdef DFTEFE_WITH_DEVICE
  virtual void evalDevice(
    size_type      numPoints,
    const double  *t,
    Q             *q) const
  {
    utils::throwException(
      false,
      "evalDevice() not implemented.");
  }
#endif
};
```

## Derived class

```cpp
class SmearChargePotentialFunction
  : public ScalarSpatialFunctionReal
{
protected:
  void evalHost(
    size_type      numPoints,
    const double  *t,
    double        *q) const override;

#ifdef DFTEFE_WITH_DEVICE
  void evalDevice(
    size_type      numPoints,
    const double  *t,
    double        *q) const override;
#endif
};
```

### Advantages

* Minimal API disruption
* No class-wide templating
* Preserves polymorphism

### Limitations

Best restricted to utility-style evaluation functions.

If many data members become memory-space dependent, class templating becomes cleaner.

---

# 3. Class member functions callable inside device kernels

This is the hardest case in the current DFTEFE design.

This happens when a class member function itself must execute inside a CUDA/HIP kernel.

Example:

```cpp
obj->getValueDevice(...)
```

This is problematic because:

* Host objects cannot generally be dereferenced on device
* Virtual dispatch on device is difficult
* Host object pointers must be transferred to device
* Polymorphism does not map cleanly

## Recommended solution: `DeviceView`

Expose a lightweight POD-like device representation.

---

## Header: `SphericalDataNumerical.h`

```cpp
namespace dftefe
{
namespace atoms
{

class SphericalDataNumerical : public SphericalData
{
public:

#ifdef DFTEFE_WITH_DEVICE

  struct DeviceView
  {
    utils::SplineDeviceView radialSpline;

    int l;
    int m;
    int mEff;

    double constant;
    double cutoff;
    double smoothness;
    double polarAngleTolerance;

    DFTEFE_DEVICE_FUNC
    double getValueDevice(
      const double *point,
      const double *origin) const;
  };

  DeviceView getDeviceView() const;

  DFTEFE_DEVICE_FUNC
  double getValueDevice(
    const double *point,
    const double *origin) const;

#endif

private:

#ifdef DFTEFE_WITH_DEVICE
  DeviceView d_deviceView;
#endif
};

} // namespace atoms
} // namespace dftefe
```

---

## Implementation: `SphericalDataNumerical.cpp`

```cpp
#ifdef DFTEFE_WITH_DEVICE

d_deviceView = getDeviceView();

SphericalDataNumerical::DeviceView
SphericalDataNumerical::getDeviceView() const
{
  DeviceView v;

  v.radialSpline = d_spline->getDeviceView();

  v.l    = d_qNumbers[1];
  v.m    = d_qNumbers[2];
  v.mEff = std::abs(v.m);

  v.constant            = Clm(v.l, v.m) * Dm(v.m);
  v.cutoff              = d_cutoff;
  v.smoothness          = d_smoothness;
  v.polarAngleTolerance = d_polarAngleTolerance;

  return v;
}

#endif
```

---

## Device kernels: `SphericalDataNumericalDeviceKernels.h`

### DeviceView implementation

```cpp
DFTEFE_DEVICE_FUNC
double
SphericalDataNumerical::DeviceView::getValueDevice(
  const double *point,
  const double *origin) const
{
  double shifted[3] =
  {
    point[0] - origin[0],
    point[1] - origin[1],
    point[2] - origin[2]
  };

  double r, theta, phi;

  deviceCartesianToSpherical(
    shifted,
    r,
    theta,
    phi,
    polarAngleTolerance);

  if (r > cutoff + cutoff / smoothness)
    return 0.0;

  const double radialValue =
    utils::SplineEvalDevice(radialSpline, r);

  const double cutoffValue =
    smoothCutoffValueDevice(r, cutoff, smoothness);

  const double plm =
    devicePlm(l, mEff, cos(theta));

  const double qm =
    deviceQm(m, phi);

  return radialValue * cutoffValue * constant * plm * qm;
}
```

### Delegating class method

```cpp
DFTEFE_DEVICE_FUNC
double
SphericalDataNumerical::getValueDevice(
  const double *point,
  const double *origin) const
{
  return d_deviceView.getValueDevice(point, origin);
}
```

### Important note

This requires the enclosing `SphericalDataNumerical` object to be device-accessible:

* unified/managed memory, or
* explicit device copy

---

# Design tradeoffs

## Pattern 1: Class templating

**Best when:**

* memory-space-dependent storage exists
* kernels are internal implementation details

**Pros**

* clean compile-time dispatch
* zero runtime branching

---

## Pattern 2: Host API + internal dispatch

**Best when:**

* preserving polymorphic interface matters
* minimal refactoring desired

**Pros**

* preserves existing API
* easy incremental migration

---

## Pattern 3: DeviceView

**Best when:**

* methods must be callable directly inside kernels

**Pros**

* avoids copying full polymorphic host objects
* explicit device-safe representation

**Cons**

* duplicates state
* loses polymorphism
* requires synchronization between host object and device view

---

# DFTEFE decision tree

```text
Need memory-space-dependent storage?
    -> Pattern 1

Need polymorphic host interface only?
    -> Pattern 2

Need callable methods inside kernels?
    -> Pattern 3 (DeviceView)
```
