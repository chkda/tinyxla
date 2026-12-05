# tinyxla

An educational C++20 ML compiler inspired by [OpenXLA](https://openxla.org/).

## IR Hierarchy

`tinyxla` follows XLA's four-layer SSA IR hierarchy:

```text
HloModule                  # A complete compiled program (e.g., an ML model)
 └── HloComputation        # A single computation graph / function (e.g., ENTRY main)
      └── HloInstruction   # One SSA operation node (e.g., add, dot, broadcast)
           └── Shape       # Static tensor type: PrimitiveType + dimensions + Layout
```

### Example TinyHLO IR

```text
HloModule simple_mlp

ENTRY main {
  %x     = f32[4,8]  parameter(0)
  %w     = f32[8,16] parameter(1)
  %b     = f32[16]   parameter(2)
  %mm    = f32[4,16] dot(%x, %w)
  %bcast = f32[4,16] broadcast(%b), dimensions={1}
  ROOT %out = f32[4,16] add(%mm, %bcast)
}
```

## Build & Test

```bash
cmake -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure
```
