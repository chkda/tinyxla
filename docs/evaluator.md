# Phase 2 Specification: `Tensor` & Reference CPU Evaluator (`HloEvaluator`)

Phase 2 gives `tinyxla` an execution engine: a simple, mathematically exact **CPU reference interpreter** that executes any verified `HloModule` on runtime `Tensor` inputs.

---

## 1. Piece 2.1 — `Tensor` & Index Helpers

**Header:** `include/tinyxla/tensor.h`  
**Source:** `src/tensor.cpp`

### Responsibilities
- Hold a runtime `F32` tensor: a `Shape` plus a flat row-major `std::vector<float>` of length `shape.num_elements()`.
- Provide clean flat and multi-dimensional coordinate access (`at(coords)`).
- Provide reusable row-major index conversion helpers (`ravel_index` & `unravel_index`) used by `Tensor::at`, `broadcast`, `transpose`, and `reduce`.

### Invariants
- `shape_.element_type() == PrimitiveType::F32` (Phase 2 supports `F32` runtime tensors).
- `static_cast<int64_t>(data_.size()) == shape_.num_elements()`.

### Public API

```cpp
namespace tinyxla {

// Converts multi-dimensional row-major coordinates `coords` into a flat 1D index.
// Example: ravel_index({1, 2}, {2, 3}) == 5.
// Throws std::invalid_argument if coords.size() != dims.size(),
// or std::out_of_range if any coords[i] is outside [0, dims[i]).
int64_t ravel_index(const std::vector<int64_t>& coords, const std::vector<int64_t>& dims);

// Converts a flat 1D index into multi-dimensional row-major coordinates.
// Example: unravel_index(5, {2, 3}) == {1, 2}; unravel_index(0, {}) == {}.
// Throws std::out_of_range if flat_index < 0 or >= total_elements.
std::vector<int64_t> unravel_index(int64_t flat_index, const std::vector<int64_t>& dims);

class Tensor {
public:
    // Creates a zero-initialized F32 tensor of `shape`.
    // Throws std::invalid_argument if shape.element_type() != F32.
    explicit Tensor(Shape shape);

    // Creates an F32 tensor with explicit flat row-major `data`.
    // Throws std::invalid_argument if element_type != F32 or data.size() != shape.num_elements().
    Tensor(Shape shape, std::vector<float> data);

    // Convenience factory for a scalar F32 tensor (shape f32[]).
    static Tensor scalar(float value);

    const Shape& shape() const;
    const std::vector<float>& data() const;
    std::vector<float>& data();

    float at(const std::vector<int64_t>& coords) const;
    float& at(const std::vector<int64_t>& coords);

    std::string to_string() const;
    bool operator==(const Tensor& other) const = default;

private:
    Shape shape_;
    std::vector<float> data_;
};

}  // namespace tinyxla
```

### How `ravel_index` & `unravel_index` Work (Row-Major)
For dimensions `dims = {D_0, D_1, ..., D_{r-1}}`:
- **`ravel_index(coords, dims)`:**
  ```text
  flat = 0
  for i = 0 .. r - 1:
      flat = flat * dims[i] + coords[i]
  ```
- **`unravel_index(flat, dims)`:**
  ```text
  coords = vector of size r
  rem = flat
  for i = r - 1 down to 0:
      coords[i] = rem % dims[i]
      rem = rem / dims[i]
  ```
  *(For a scalar `dims = {}`, `ravel_index({}, {}) == 0` and `unravel_index(0, {}) == {}`.)*

---

## 2. Piece 2.2 — Reference CPU Evaluator (`HloEvaluator`)

**Header:** `include/tinyxla/hlo_evaluator.h`  
**Source:** `src/hlo_evaluator.cpp`

### Public API

```cpp
namespace tinyxla {

// Executes the entry computation of `module` on runtime input `args`.
// Throws std::invalid_argument if:
//   - verify_module(module) fails,
//   - args.size() != entry->parameter_instructions().size(),
//   - any args[i].shape() differs from params[i]->shape() (element_type or dimensions),
//   - any instruction uses a non-F32 element type (unsupported in Phase 2).
Tensor evaluate(const HloModule& module, const std::vector<Tensor>& args = {});

}  // namespace tinyxla
```

### Execution Flow
1. Run `verify_module(module)` — throw `std::invalid_argument(res.summary())` if `!res.ok()`.
2. Fetch `const HloComputation* entry = module.entry_computation();` and `auto params = entry->parameter_instructions();`.
3. Validate `args.size() == params.size()` and that each `args[i]` matches `params[i]->shape().element_type()` and `dimensions()`.
4. Create `std::unordered_map<const HloInstruction*, Tensor> values;`.
5. Loop over `HloInstruction* inst : entry->make_instructions_topological_sort()`:
   - Compute `Tensor out = eval_instruction(*inst, args, values);`
   - Store `values.emplace(inst, std::move(out));`
6. Return `values.at(entry->root_instruction())`.

### Exact Per-Opcode Semantics (All 14 Ops)

| Opcode | Evaluation Rule |
| :--- | :--- |
| **`PARAMETER`** | Return a copy of `args[param->parameter_number()]`. |
| **`CONSTANT`** | Return `Tensor(inst.shape(), constant->values())`. |
| **`NEGATE`** | `out[i] = -x[i]` for `i = 0 .. N-1`. |
| **`EXP`** | `out[i] = std::exp(x[i])` for `i = 0 .. N-1`. |
| **`ADD`** | `out[i] = lhs[i] + rhs[i]`. |
| **`SUBTRACT`** | `out[i] = lhs[i] - rhs[i]`. |
| **`MULTIPLY`** | `out[i] = lhs[i] * rhs[i]`. |
| **`DIVIDE`** | `out[i] = lhs[i] / rhs[i]`. |
| **`MAXIMUM`** | `out[i] = std::max(lhs[i], rhs[i])`. |
| **`RESHAPE`** | Return `Tensor(inst.shape(), x.data())` (same flat data, new shape!). |
| **`DOT`** | For `m in [0, M)`, `n in [0, N)`: `out.at({m, n}) = sum_{k=0}^{K-1} lhs.at({m, k}) * rhs.at({k, n})`. |
| **`BROADCAST`** | For each flat `out_idx in [0, out.num_elements())`:<br>1. `out_coords = unravel_index(out_idx, out.dims)`<br>2. Build `in_coords` of size `x.rank()`: `in_coords[i] = out_coords[dims[i]]`<br>3. `out.data()[out_idx] = x.at(in_coords)` |
| **`TRANSPOSE`** | For each flat `out_idx in [0, out.num_elements())`:<br>1. `out_coords = unravel_index(out_idx, out.dims)`<br>2. Build `in_coords` of size `x.rank()`: `in_coords[dims[i]] = out_coords[i]`<br>3. `out.data()[out_idx] = x.at(in_coords)` |
| **`REDUCE`** | 1. Initialize every element of `out` to the identity value:<br>   - `SUM`: `0.0f`<br>   - `MAX`: `-std::numeric_limits<float>::infinity()`<br>   - `MIN`: `+std::numeric_limits<float>::infinity()`<br>2. For each flat `in_idx in [0, x.num_elements())`:<br>   - `in_coords = unravel_index(in_idx, x.dims)`<br>   - Build `out_coords` by dropping axes in `reduce->dimensions()`<br>   - Accumulate `x.data()[in_idx]` into `out.at(out_coords)` using `+`, `std::max`, or `std::min`. |
