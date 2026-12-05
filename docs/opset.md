# TinyHLO Opset & IR Specification

This document is the reference specification for **TinyHLO**, the core SSA intermediate representation of `tinyxla`. Every compiler component—IR classes, verifier, text parser/printer, reference evaluator, optimization passes, and PyTorch frontend lowering—conforms to this spec.

---

## 1. Types & Shapes

### Primitive Types (`PrimitiveType`)

| Enum Value | Text Syntax | Byte Size | Description |
| :--- | :--- | :---: | :--- |
| `PrimitiveType::F32` | `f32` | 4 | IEEE-754 32-bit floating point |
| `PrimitiveType::I32` | `i32` | 4 | Signed 32-bit integer |
| `PrimitiveType::I64` | `i64` | 8 | Signed 64-bit integer |
| `PrimitiveType::PRED` | `pred` | 1 | Boolean predicate (`0` or `1`) |

### Tensor Shape (`Shape`)

```text
<shape> ::= <primitive_type> "[" [ <dim> ("," <dim>)* ] "]"
```

- All dimensions are static non-negative `int64_t` integers (`dim >= 0`).
- A **scalar** is a rank-0 tensor with empty dimensions (`f32[]`, `num_elements() == 1`).
- Default memory layout is **row-major**: `minor_to_major = {rank - 1, ..., 1, 0}`.

---

## 2. General Instruction Format & Invariants

Every instruction produces **one immutable SSA value** with a non-empty name and a static `Shape`:

```text
%<name> = <shape> <opcode>(<operands>)<extra_attributes>
```

### Core IR Invariants
1. **SSA (Static Single Assignment):** Each instruction defines a unique value `%name`; values are never mutated in place.
2. **Explicit Shape Transformations (No Implicit Broadcasting):** Elementwise binary ops (`add`, `sub`, `mul`, `div`, `max`) require **identical operand shapes**. Broadcasting, reshaping, and transposing are always explicit instructions.
3. **Def-Use Consistency:** Every operand pointer `op` in `inst->operands()` is non-null, and `inst` appears **at most once** in `op->users()`.
4. **DAG Structure:** Within an `HloComputation`, operands must be defined before they are used (no cycles).

---

## 3. Opset Reference (14 Core Ops)

### 3.1 Inputs & Constants

#### `parameter` — Function Input
- **C++ Class:** `HloParameterInstruction` (`HloOpcode::PARAMETER`)
- **Operands:** 0
- **Attributes:** `int64_t parameter_number` (`>= 0`, unique within an `HloComputation`, contiguous `0 .. N-1`)
- **Shape Rule:** Arbitrary valid `Shape`.
- **Syntax & Example:**
  ```text
  %x = f32[4,8] parameter(0)
  %w = f32[8,16] parameter(1)
  ```

#### `constant` — Compile-Time Constant Tensor
- **C++ Class:** `HloConstantInstruction` (`HloOpcode::CONSTANT`)
- **Operands:** 0
- **Attributes:** `std::vector<float> values` *(Phase 1: `F32` only; future `Literal` will support `I32`/`I64`/`PRED`)*
- **Shape Rule:** `values.size() == shape.num_elements()`.
- **Semantics:** Produces a tensor filled with `values` in row-major order.
- **Syntax & Examples:**
  ```text
  %zero = f32[] constant(0)
  %vec  = f32[3] constant({1,2,3})
  ```

---

### 3.2 Elementwise Unary Ops

All unary ops take **1 operand** and apply an operation element-by-element.

- **C++ Class:** `HloInstruction`
- **Operands:** 1 (`%x`)
- **Attributes:** None
- **Shape Rule:** `output.shape() == x.shape()`.

| Opcode | Text | Semantics | Type Constraint | Example |
| :--- | :--- | :--- | :--- | :--- |
| `HloOpcode::NEGATE` | `neg` | `-x[i]` | Numeric (`f32`, `i32`, `i64`) | `%n = f32[4,8] neg(%x)` |
| `HloOpcode::EXP` | `exp` | `e^(x[i])` | Floating-point (`f32`) | `%e = f32[4,8] exp(%x)` |

---

### 3.3 Elementwise Binary Ops

All binary ops take **2 operands** of the exact same shape and element type.

- **C++ Class:** `HloInstruction`
- **Operands:** 2 (`%lhs`, `%rhs`)
- **Attributes:** None
- **Shape Rule:** `lhs.shape() == rhs.shape()` and `output.shape() == lhs.shape()` *(ignoring layout differences in later phases; exact match in Phase 1)*.

| Opcode | Text | Semantics | Example |
| :--- | :--- | :--- | :--- |
| `HloOpcode::ADD` | `add` | `lhs[i] + rhs[i]` | `%y = f32[4,16] add(%mm,%bcast)` |
| `HloOpcode::SUBTRACT` | `sub` | `lhs[i] - rhs[i]` | `%d = f32[4,16] sub(%x,%m)` |
| `HloOpcode::MULTIPLY` | `mul` | `lhs[i] * rhs[i]` | `%p = f32[4,16] mul(%a,%b)` |
| `HloOpcode::DIVIDE` | `div` | `lhs[i] / rhs[i]` | `%q = f32[4,16] div(%num,%den)` |
| `HloOpcode::MAXIMUM` | `max` | `std::max(lhs[i], rhs[i])` | `%r = f32[4,16] max(%y,%zeros)` |

---

### 3.4 Linear Algebra

#### `dot` — Matrix Multiplication
- **C++ Class:** `HloInstruction` (`HloOpcode::DOT`)
- **Operands:** 2 (`%lhs`, `%rhs`)
- **Attributes:** None *(Phase 1 supports standard 2D matrix multiplication; batched matmul / `DotDimensionNumbers` can be added later)*
- **Shape Rule:**
  - `lhs` has shape `T[M, K]` (rank 2)
  - `rhs` has shape `T[K, N]` (rank 2)
  - `lhs.element_type() == rhs.element_type()` and `lhs.dim(1) == rhs.dim(0)`
  - `output` has shape `T[M, N]`
- **Semantics:** `out[m, n] = sum_{k=0}^{K-1} lhs[m, k] * rhs[k, n]`
- **Syntax & Example:**
  ```text
  %mm = f32[4,16] dot(%x,%w)
  ```

---

### 3.5 Shape & Movement Ops

#### `broadcast` — Expand Tensor Along New Axes
- **C++ Class:** `HloBroadcastInstruction` (`HloOpcode::BROADCAST`)
- **Operands:** 1 (`%x`)
- **Attributes:** `std::vector<int64_t> dimensions`
- **Semantics:** Maps each axis `i` of `%x` to output axis `dimensions[i]`, repeating `%x` along all remaining output axes.
  - Broadcasting a scalar (`f32[]`) to any shape uses `dimensions={}`.
  - Broadcasting a bias vector `f32[16]` to `f32[4,16]` maps input dim `0` → output dim `1`, so `dimensions={1}`.
- **Shape Rule:**
  - `output.element_type() == x.element_type()`
  - `dimensions.size() == x.rank()`
  - Each `d` in `dimensions` satisfies `0 <= d < output.rank()`, all values distinct (and strictly increasing in standard XLA broadcast-in-dim).
  - For every `i` in `[0, x.rank())`: `x.dim(i) == output.dim(dimensions[i])`.
- **Syntax & Examples:**
  ```text
  %zeros = f32[4,16] broadcast(%zero), dimensions={}
  %bcast = f32[4,16] broadcast(%b), dimensions={1}
  ```

#### `reshape` — Reinterpret Dimensions Without Reordering Elements
- **C++ Class:** `HloInstruction` (`HloOpcode::RESHAPE`)
- **Operands:** 1 (`%x`)
- **Attributes:** None *(target shape is given by the instruction's `shape()`)*
- **Shape Rule:**
  - `output.element_type() == x.element_type()`
  - `output.num_elements() == x.num_elements()`
- **Semantics:** Flattens `%x` in logical row-major order and re-chunks into `output.dimensions()`.
- **Syntax & Example:**
  ```text
  %flat = f32[64] reshape(%mm)
  ```

#### `transpose` — Permute Axes
- **C++ Class:** `HloTransposeInstruction` (`HloOpcode::TRANSPOSE`)
- **Operands:** 1 (`%x`)
- **Attributes:** `std::vector<int64_t> dimensions` (axis permutation)
- **Semantics:** `output.dim(i) == x.dim(dimensions[i])`.
  - For 2D matrix transpose: `dimensions={1,0}` maps `[M, N]` → `[N, M]`.
- **Shape Rule:**
  - `output.element_type() == x.element_type()`
  - `output.rank() == x.rank()`
  - `dimensions` is a valid permutation of `0 .. x.rank() - 1`.
  - For every `i`: `output.dim(i) == x.dim(dimensions[i])`.
- **Syntax & Example:**
  ```text
  %wt = f32[16,8] transpose(%w), dimensions={1,0}
  ```

---

### 3.6 Reductions

#### `reduce` — Collapse One or More Axes
- **C++ Class:** `HloReduceInstruction` (`HloOpcode::REDUCE`)
- **Operands:** 1 (`%x`)
- **Attributes:**
  - `std::vector<int64_t> dimensions` (axes to reduce over)
  - `ReductionKind kind` (`SUM` → `"sum"`, `MAX` → `"max"`, `MIN` → `"min"`)
- **Semantics:** Reduces `%x` along the listed `dimensions` using `kind` (identity values: `0` for `SUM`, `-inf` for `MAX`, `+inf` for `MIN`), removing those axes from the output shape.
- **Shape Rule:**
  - `output.element_type() == x.element_type()`
  - Every `d` in `dimensions` satisfies `0 <= d < x.rank()` with no duplicates.
  - `output.dimensions()` equals `x.dimensions()` with all indices in `dimensions` removed, preserving the relative order of remaining axes.
- **Syntax & Examples:**
  ```text
  %row_max = f32[4] reduce(%x), dimensions={1}, kind=max
  %total   = f32[]  reduce(%x), dimensions={0,1}, kind=sum
  ```

---

## 4. End-to-End IR Example: Linear Layer + ReLU

PyTorch equivalent: `out = torch.relu(x @ w + b)` for `x: [4, 8]`, `w: [8, 16]`, `b: [16]`.

```text
HloModule linear_relu

ENTRY main {
  %x     = f32[4,8]  parameter(0)
  %w     = f32[8,16] parameter(1)
  %b     = f32[16]   parameter(2)
  %mm    = f32[4,16] dot(%x,%w)
  %bcast = f32[4,16] broadcast(%b), dimensions={1}
  %bias  = f32[4,16] add(%mm,%bcast)
  %zero  = f32[]     constant(0)
  %zeros = f32[4,16] broadcast(%zero), dimensions={}
  ROOT %out = f32[4,16] max(%bias,%zeros)
}
```

## 5. How High-Level ML Ops Decompose into TinyHLO

| High-Level Op | TinyHLO Decomposition |
| :--- | :--- |
| `Linear(x, w, b)` | `dot(x, transpose(w))` + `broadcast(b)` → `add` |
| `ReLU(x)` | `max(x, broadcast(constant(0)))` |
| `Sigmoid(x)` | `div(1, add(1, exp(neg(x))))` |
| `Softmax(x, dim=-1)` | `m = reduce(x, max)` → `e = exp(sub(x, broadcast(m)))` → `s = reduce(e, sum)` → `div(e, broadcast(s))` |
| `Mean(x, dim=d)` | `div(reduce(x, sum, {d}), broadcast(constant(N)))` |
