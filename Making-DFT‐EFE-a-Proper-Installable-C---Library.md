Bikash - I was doing some CMake-level modifications in DFT-EFE and some cosmetic restructuring so that it can be used cleanly as a library by external consumer codes — similar to how we use deal.II.

The goal is that a consumer code should only need:

```cmake
find_package(DFTFE REQUIRED)
target_link_libraries(mycode PRIVATE DFTFE::dftfe)
```

and everything (includes, compile definitions, linkage, etc.) should work automatically.

Claude helped me prototype most of this in ~2–3 hours, so this is definitely feasible and worth doing at some point.

---

# 1. Restructure Public Headers into an `include/` Tree

Move all public `.h` and `.t.cpp` files into:

```text
<parent-dir>/include/<project-name>/<sub-folder-name>/
```

For example:

```text
include/
└── dftfe/
    ├── utils/
    │   ├── MemoryStorage.h
    │   └── MemoryStorage.t.cpp
    ├── basis/
    ├── linearAlgebra/
    └── ...
```

This makes installation/export much cleaner and matches standard C++ library layouts.

---

# 2. Use Fully Qualified Includes Everywhere

Convert all includes like:

```cpp
#include "foo.h"
#include <foo.h>
```

to:

```cpp
#include <dftfe/utils/foo.h>
```

This avoids include-path ambiguity and allows external installation cleanly.

Example:

```cpp
#include <dftfe/utils/MemoryStorage.h>
```

instead of:

```cpp
#include "MemoryStorage.h"
```

---

# 3. Introduce a Generated `config.h`

Create:

```text
include/dftfe/config.h.in
```

and let CMake generate:

```text
include/dftfe/config.h
```

during configure/build time.

This header should contain all compile-time feature flags:

- `DFTFE_WITH_DEVICE`
- `DFTFE_WITH_COMPLEX`
- `DFTFE_WITH_MPI`
- etc.

Every public header that depends on compile-time flags should include:

```cpp
#include <dftfe/config.h>
```

before using any preprocessor flags.

---

## Why This is Necessary

### Current Scenario (Incorrect)

```cpp
// foo.h

#ifdef DFTFE_WITH_COMPLEX
using number = std::complex<double>;
#else
using number = double;
#endif
```

### Problem

Suppose DFT-EFE was compiled with:

```bash
-DDFTFE_WITH_COMPLEX=ON
```

Internally, DFT-EFE correctly uses:

```cpp
std::complex<double>
```

But now an external consumer includes:

```cpp
#include <dftfe/foo.h>
```

The compiler preprocesses `foo.h` inside the consumer compilation unit.

If the consumer compiler does **not** see:

```cpp
DFTFE_WITH_COMPLEX
```

then it silently becomes:

```cpp
using number = double;
```

which is incorrect and dangerous.

---

## Correct Approach

```cpp
// foo.h

#include <dftfe/config.h>

#ifdef DFTFE_WITH_COMPLEX
using number = std::complex<double>;
#else
using number = double;
#endif
```

Now every consumer automatically sees the same compile configuration as the DFT-EFE build.

---

# 4. Centralize Feature Flag Logic in CMake

Instead of using:

```cmake
add_definitions(...)
```

move all feature configuration logic into something like:

```text
cmake/dftfeCreateConfig.cmake
```

Example:

```cmake
option(USE_GPU "Enable GPU support" ON)

if(USE_GPU)
    set(DFTFE_WITH_DEVICE ON)
endif()

configure_file(
    include/dftfe/config.h.in
    include/dftfe/config.h
)
```

Then in `config.h.in`:

```cpp
#cmakedefine DFTFE_WITH_DEVICE
#cmakedefine DFTFE_WITH_COMPLEX
```

This is much cleaner and scales better.

---

# 5. Use Proper Build + Install Stages

The workflow should become:

## Build

```bash
make -j<N>
```

## Install

```bash
make install --prefix=/path/to/install
```

---

# 6. Desired Install Layout

Example install tree:

```text
/opt/dftefe/
├── bin/
│   └── dftefe
│
├── lib/
│   ├── libdftefe.so
│   └── cmake/dftefe/
│       ├── dftfeConfig.cmake
│       ├── dftfeConfigVersion.cmake
│       ├── dftfeTargets.cmake
│       └── FindELPA.cmake
│
├── include/
│   └── dftfe/
│       ├── config.h
│       ├── utils/
│       │   ├── MemoryStorage.h
│       │   └── MemoryStorage.t.cpp
│       ├── basis/
│       ├── linearAlgebra/
│       └── ...
│
└── share/
    └── dftfe/
        └── data/
```

---

# 7. Export Proper CMake Targets

Consumer code should be able to do:

```cmake
find_package(DFTFE REQUIRED)

target_link_libraries(mycode PRIVATE DFTFE::dftfe)
```

and automatically inherit:

- include directories
- compile definitions
- MPI linkage
- CUDA linkage
- deal.II linkage
- ELPA linkage
- etc.

---

# 8. Current Public Linkage Problem

Right now we are forced to use PUBLIC linkage for libraries like:

- deal.II
- ELPA
- etc.

because our public headers expose those dependencies directly.

Example:

```cpp
// dftfe/bar.h

#include <deal.II/foo.h>
```

Then any code including:

```cpp
#include <dftfe/bar.h>
```

must also see:

```cpp
deal.II/foo.h
```

which forces:

```cmake
target_link_libraries(dftfe PUBLIC deal.II)
```

---

# 9. Long-Term Cleanup: Reduce Public Dependency Exposure

A cleaner design is to hide implementation dependencies from public headers.

Instead of:

```cpp
#include <deal.II/foo.h>
```

use:

- forward declarations
- pointers/references
- PIMPL-style patterns

Example:

```cpp
namespace dealii {
class Foo;
}

class MyClass
{
    std::unique_ptr<dealii::Foo> d_foo;
};
```

This removes the need for including heavy external headers in public interfaces.

Benefits:

- smaller compile times
- cleaner ABI boundaries
- reduced transitive dependencies
- fewer PUBLIC linkages

---

# 10. Priority Order

## Higher Priority

- Make DFT-EFE a proper installable/exportable library
- Clean include structure
- Proper `config.h`
- Exported CMake targets

## Secondary Cleanup

- Reduce public dependency exposure
- Replace unnecessary PUBLIC linkage with PRIVATE linkage
- Introduce forward declarations/PIMPL where appropriate