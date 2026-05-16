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

Having a:

```text
<parent-dir>/include/<project-name>/config.h.in
```

file which provides the rules for all the preprocessor flags (e.g. `DFTEFE_WITH_DEVICE`).

During build, CMake will create:

```text
<parent-dir>/include/<project-name>/config.h
```

which will have all the preprocessor flags defined as per the build flags you provide.

Every file that uses any preprocessor flag should first do:

```cpp
#include <project-name/config.h>
```

before using them.

This is done so that the preprocessor flags can be visible to any consumer code if needed.

And any new preprocessor flag should be added as a rule inside the `config.h.in`.

Example:

## CURRENT SCENARIO — INCORRECT

```cpp
// In dftfe/foo.h

#ifdef DFTFE_WITH_COMPLEX
using number = std::complex<double>;
#else
using number = double;
#endif
```

## Why incorrect?

Let's say you intend to use:

```cpp
number = std::complex<double>
```

and compiled DFT-EFE with:

```bash
DFTFE_WITH_COMPLEX=ON
```

Now you want to compile the consumer code.

When compiling the consumer code, the compiler will copy-paste `dftfe/foo.h` into `consumer.h` (that is what `#include` does).

And then the compiler will see that:

```cpp
DFTFE_WITH_COMPLEX
```

is not defined.

So it will use:

```cpp
using number = double;
```

So you do not get the expected outcome.

---

## CORRECT USE CASE

```cpp
// In dftfe/foo.h

#include <dftfe/config.h> // <--- contains the preprocessor flags.
                          //      The config.h is to be created by CMake
                          //      using the config.h.in rules

#ifdef DFTFE_WITH_COMPLEX
using number = std::complex<double>;
#else
using number = double;
#endif
```

```cpp
// In consumer.h

#include <dftfe/foo.h> // <--- It now also includes dftfe/config.h
                       //      and hence the preprocessors are visible to it

void compute(number *x);
```

---

# 4. Centralize Config Creation Logic in CMake

The best way to achieve this compile-time creation of `config.h` is to put the logic inside a:

```text
cmake/dftfeCreateConfig.cmake
```

file which is then called inside your `CMakeLists.txt`.

Anytime you want to define a preprocessor flag, do not use:

```cmake
add_definitions()
```

inside the `CMakeLists.txt` anymore.

Use something like:

```cmake
if (USE_GPU) # <-- compile-time flag set using cmake -DUSE_GPU=ON
   set(DFTFE_WITH_DEVICE) # <--- reads it and writes it in config.h
endif()
```

---

# 5. Use Two-Step Build + Install Process

Use a two-step process for installation:

## Build stage

```bash
make -j<np>
```

## Install stage

```bash
make install --prefix=/path/to/install/directory
```

The install directory will have the following structure:

```text
/opt/dftefe/
├── bin/
│   └── dftefe                          ← standalone DFT-EFE executable
│
├── lib/
│   ├── libdftefe.so                   ← shared library
│   └── cmake/dftefe/
│       ├── dftefeConfig.cmake         ← find_package() entry point
│       ├── dftefeConfigVersion.cmake  ← version compatibility checking
│       ├── dftefeTargets.cmake        ← exported target definitions
│       └── FindELPA.cmake             ← Created if DFT-EFE has public linkage
│                                         to ELPA (similarly for other publicly
│                                         linked ones like deal.II)
│
├── include/
│   └── dftefe/
│       ├── config.h                   ← generated feature-flag header
│       ├── utils/
│       │   ├── MemoryStorage.h
│       │   └── MemoryStorage.t.cpp
│       ├── basis/
│       ├── ...
│       └── linalg/
│
└── share/
    └── dftefe/
        ├── data/                      ← runtime data
                                        (enrichment functions, etc.)
```

---

# 6. Export Proper CMake Targets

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

# 7. Current Public Linkage Problem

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

# 8. Long-Term Cleanup: Reduce Public Dependency Exposure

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

# 9. Priority Order

## Higher Priority

- Make DFT-EFE a proper installable/exportable library
- Clean include structure
- Proper `config.h`
- Exported CMake targets

## Secondary Cleanup

- Reduce public dependency exposure
- Replace unnecessary PUBLIC linkage with PRIVATE linkage
- Introduce forward declarations/PIMPL where appropriate