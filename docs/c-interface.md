`kd3` ships its C interface as a C++ stb-style library.  
You are to either link the default implementation, which is automatically built as part of this xmake project, or to quickly integrate it within your own project.  
[kd3-c.cpp](../lib/kd3/kd3-c.cpp) offers an example of how this can be done:

```c++
#define KD3_CXX_IMPL
#include <kd3/kd3-c.h>
```

is all you need on one of your C++ file. Then, to use it elswhere just make sure to include `<kd3/kd3-c.h>` alone.  
This basic example works just fine, but you might want to customize the library. You can have multiple instances with different parametrization within the same project if you want.

The easies way is to introduce a custom header (`.h`) for each variant:

```c
//Define here all macros. At the very least this is needed if you want more than one version.

#define KD3_NS kd3_f32

#include <kd3/kd3-c.h>
```

```c
//In this case we are setting up the base type to int8_t.
//Check the header file itself to see all the available flags and variables.

#define KD3_NS kd3_i8
#define KD3_BASE_TYPE int8_t

#include <kd3/kd3-c.h>
```

Then, in some C++ file of your sourcecode:

```c++
#define KD3_CXX_IMPL
#include "kd3_f32.h"

#define KD3_CXX_IMPL
#include "kd3_i8.h"
```

And you can just make use of the custom headers where needed.

## Filtered queries

The C interface currently exposes only the unfiltered query family (`tree_query_1nn`, `tree_query_knn`, and the ray queries). The C++ API also provides `query_1nn_if` / `query_knn_if` / `query_distance2_if`, and `query_ray_if` / `query_ray_distance_if`, which take an application-supplied predicate.

These are intentionally not part of the C ABI yet. A C version would require a function pointer plus user data inside the candidate loop, which generally prevents inlining and compile-time specialization. A payload-only valid-bitset would also be insufficient for cases such as the radial-atlas validity mask, where acceptance depends on both the payload and the query target. C clients that need the filtered path should provide a small C++ shim around the header-only API.