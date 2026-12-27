# TinyHLO Verifier Specification (`HloVerifier`)

The verifier checks that an `HloModule`, `HloComputation`, or `HloInstruction` obeys all structural, type, and shape invariants defined in [docs/opset.md](opset.md) and [docs/ir_structure.md](ir_structure.md).

In a real compiler (like OpenXLA), the verifier runs after frontend lowering and after every optimization pass so IR corruption is caught immediately with clear diagnostics.

---

## 1. Error Reporting (`VerificationResult`)

Rather than throwing on the first error, the verifier **collects all errors** into a `VerificationResult` so every broken invariant in a module is reported in one pass.

**Header:** `include/tinyxla/hlo_verifier.h`  
**Source:** `src/hlo_verifier.cpp`

```cpp
namespace tinyxla {

struct VerificationResult {
    std::vector<std::string> errors;

    bool ok() const;              // returns errors.empty()
    std::string summary() const;  // returns "OK" if ok(), else newline-joined errors
};

VerificationResult verify_instruction(const HloInstruction& instruction);
VerificationResult verify_computation(const HloComputation& computation);
VerificationResult verify_module(const HloModule& module);

}  // namespace tinyxla
```

### Design Note: Composable Layering
- `verify_module` checks module-level rules, then runs `verify_computation` on every computation in the module and merges their errors.
- `verify_computation` checks computation-level rules, then runs `verify_instruction` on every instruction in the computation and merges their errors.
- Each error string should include the offending computation/instruction name (e.g., `"Instruction '%mm': dot requires 2 operands, got 1"`) so failures are immediately actionable.

---

## 2. Module-Level Checks (`verify_module`)

1. **Entry computation exists:** `module.entry_computation() != nullptr`.
2. **All computations valid:** Every computation in `module.computations()` passes `verify_computation`.

---

## 3. Computation-Level Checks (`verify_computation`)

1. **Root exists:** `computation.root_instruction() != nullptr`.
2. **Acyclic (DAG):** `computation.make_instructions_topological_sort()` succeeds (catch `std::logic_error` and record a cycle error instead of letting it escape).
3. **Operands stay within the computation:** Every operand of every instruction in `computation` must be owned by `computation` (no dangling cross-computation operand pointers).
4. **Contiguous unique parameters (`0 .. N-1`):**
   - Collect all `HloParameterInstruction*` via `computation.parameter_instructions()` (already sorted by `parameter_number`).
   - For index `i` from `0` to `N - 1`, require `params[i]->parameter_number() == i`.
   - This catches both **duplicate parameter numbers** (e.g., two `parameter(0)`s) and **gaps** (e.g., `parameter(0)` and `parameter(2)` with missing `parameter(1)`).
5. **All instructions valid:** Every instruction in `computation.instructions()` passes `verify_instruction`.

---

## 4. Instruction-Level Checks (`verify_instruction`)

Dispatch on `instruction.opcode()`. Before checking shapes, always verify **operand count** (and subclass type via `dynamic_cast` for the 5 metadata ops) so we never access out-of-bounds operands or null pointers.

| Opcode(s) | Required Operands | Element Type Rules | Shape & Attribute Rules |
| :--- | :---: | :--- | :--- |
| **`PARAMETER`** | `0` | Any | Must be an `HloParameterInstruction` (`dynamic_cast != nullptr`). |
| **`CONSTANT`** | `0` | `F32` (Phase 1) | Must be an `HloConstantInstruction`; `values().size() == shape().num_elements()`. |
| **`NEGATE`** | `1` (`x`) | `x` must be numeric (`F32`, `I32`, or `I64` — not `PRED`); `out.element_type() == x.element_type()` | `out.dimensions() == x.dimensions()`. |
| **`EXP`** | `1` (`x`) | `x` must be floating-point (`F32`); `out.element_type() == F32` | `out.dimensions() == x.dimensions()`. |
| **`ADD`, `SUBTRACT`, `MULTIPLY`, `DIVIDE`, `MAXIMUM`** | `2` (`lhs`, `rhs`) | `lhs.element_type() == rhs.element_type() == out.element_type()` | `lhs.dimensions() == rhs.dimensions() == out.dimensions()` (explicit broadcasting only!). |
| **`DOT`** | `2` (`lhs`, `rhs`) | `lhs.element_type() == rhs.element_type() == out.element_type()` | `lhs.rank() == 2`, `rhs.rank() == 2`, `out.rank() == 2`; `lhs.dim(1) == rhs.dim(0)` (K matches); `out.dim(0) == lhs.dim(0)` (M); `out.dim(1) == rhs.dim(1)` (N). |
| **`BROADCAST`** | `1` (`x`) | `out.element_type() == x.element_type()` | Must be `HloBroadcastInstruction`. `dims.size() == x.rank()`. Each `d` in `dims` satisfies `0 <= d < out.rank()`, all distinct (no duplicates), and `x.dim(i) == out.dim(dims[i])`. |
| **`RESHAPE`** | `1` (`x`) | `out.element_type() == x.element_type()` | `out.num_elements() == x.num_elements()`. |
| **`TRANSPOSE`** | `1` (`x`) | `out.element_type() == x.element_type()` | Must be `HloTransposeInstruction`. `out.rank() == x.rank()`. `dims.size() == x.rank()`, forms a valid permutation of `0 .. x.rank() - 1` (in-bounds, no duplicates), and `out.dim(i) == x.dim(dims[i])`. |
| **`REDUCE`** | `1` (`x`) | `out.element_type() == x.element_type()` | Must be `HloReduceInstruction`. `dims` is non-empty; every `d` in `dims` satisfies `0 <= d < x.rank()` with no duplicates. `out.dimensions()` equals `x.dimensions()` with all axes in `dims` removed (preserving order of remaining axes). |

*(Note: Comparing `element_type()` + `dimensions()` rather than full `Shape::operator==` allows tensors with different memory `Layout`s—e.g. row-major vs column-major—to still pass type/shape verification later in Phase 6!)*
