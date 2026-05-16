# Step-1: Create a View for Storage

```cpp
// The StorageView is something which does not have any constructor
// or destructor of the Storage.
// I have hardcoded it for double for illustration.
// You can do it for T *

template <utils::MemorySpace memSpace>
struct StorageView
{
  double* d_x;  // raw pointer, no ownership
  int     n;

  DFTEFE_HOST_DEVICE
  double* data() const { return d_x; }

  DFTEFE_HOST_DEVICE
  int size() const { return n; }
};

template <utils::MemorySpace memSpace>
class Storage
{
public:
  // usual Storage implementation

  // additional part to return a view of the Storage

  // Produce a non-owning view safe to pass into kernels
  StorageView<memSpace> view() const { return {d_x, n}; }

private:
  double* d_x;
  int     n;
};
```

---

# Step-2: Create a View for MyClass (placeholder for Spline class) which also has the eval()

```cpp
// MyClass.h

template <utils::MemorySpace MemSpace>
struct MyClassView
{
  StorageView<MemSpace> d_storageview;

  DFTEFE_HOST_DEVICE
  void eval(double * x) const
  {
    // operate on d_storageview.data, d_storageview.n and x
  }
};

template <utils::MemorySpace MemSpace>
class MyClass
{
public:
  MyClass(int n) : d_storage(n) {}

  void eval(double * x)
  {
    // first get a MyClassView object (which is cheap to construct)
    // and then call eval() using it. This is to avoid implementing
    // eval() in both MyClass and MyClassView

    view().eval(x);
  }

  // Produce a non-owning view
  MyClassView<MemSpace> view() const { return {d_storage.view()}; }

private:
  Storage<MemSpace> d_storage;
};
```

---

# Step-3: Define the Policy using MyClassView

```cpp
template <utils::MemorySpace memSpace>
struct TestPolicy
{
  MyClassView<memSpace> obj;  // non-owning, safe to copy into kernel

  DFTEFE_HOST_DEVICE
  void operator()(double * x) const
  {
    obj.foo(x);
  }
};
```

---

# Usage

```cpp
// Owning objects live on the host
MyClass<utils::MemorySpace::DEVICE> myObj(n);

// Views are cheap to produce and safe to copy
TestPolicy<utils::MemorySpace::DEVICE> policy{myObj.view()};

// double * xhost allocated allocated on device
// double * xdev allocated on host

// Same launch infrastructure as before, nothing changes

DFTEFE_CREATE_KERNEL(
  void,
  test,
  {
    if (globalThreadId < n)
      policy(x);
  },
  TestPolicy policy,
  int n,
  double * x
);

launch<utils::MemorySpace::DEVICE>(test, policy, n, xdev);
launch<utils::MemorySpace::HOST>(test, policy, n, xhost);
```