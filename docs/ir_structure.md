# TinyHLO IR Structure: `HloComputation` & `HloModule`

This document specifies the top two layers of the `tinyxla` IR hierarchy:

```text
HloModule                  # Top-level program (owns flat list of computations, tracks ENTRY)
 └── HloComputation        # Single function / DAG (owns instructions, tracks ROOT)
      └── HloInstruction   # SSA op node (already implemented)
           └── Shape       # Static tensor type (already implemented)
```

---

## 1. Ownership & Lifetime Model

- **`HloModule`** owns all `HloComputation`s in a **flat** `std::vector<std::unique_ptr<HloComputation>>` (computations are never nested inside other computations).
- **`HloComputation`** owns all `HloInstruction`s via `std::vector<std::unique_ptr<HloInstruction>>`.
- All cross-references (`operands_`, `users_`, `root_`, `entry_computation_`, return values of `add_instruction` / `add_computation`) are **non-owning raw pointers** (`HloInstruction*`, `HloComputation*`).
- Both `HloComputation` and `HloModule` are **non-copyable** (`= delete` copy constructor & copy assignment) to preserve pointer identity.

---

## 2. Small Addition to `HloInstruction`

Before `HloComputation::remove_instruction` deletes an instruction, that instruction must unlink itself from its operands' `users_` lists so no dangling pointers remain.

Add to `HloInstruction` (`include/tinyxla/hlo_instruction.h` & `src/hlo_instruction.cpp`):

```cpp
void detach_from_operands();
```

- Removes `this` from every operand's `users_` list and clears `operands_`.
- **Why not in `~HloInstruction()`?** When `HloComputation` is destroyed, its `std::vector<std::unique_ptr<HloInstruction>>` destroys elements in vector order—an operand could be destroyed *before* its user, causing a use-after-free if the user's destructor accessed its operands. Calling `detach_from_operands()` explicitly during `remove_instruction()` avoids this completely.

---

## 3. `HloComputation` Specification

**Header:** `include/tinyxla/hlo_computation.h`  
**Source:** `src/hlo_computation.cpp`

### Responsibilities
1. Own a named collection of `HloInstruction`s forming a DAG.
2. Track the single **`root_`** instruction (the function's output / return value).
3. Enforce unique, non-empty instruction names (no auto-renaming).
4. Safely add and remove instructions while keeping def-use edges valid.
5. Provide **post-order (topological) traversal** where every operand appears before all of its users.
6. Format the computation as readable TinyHLO text.

### Invariants
- `name_` is non-empty.
- Every instruction in `instructions_` is non-null and has a unique `name()` within the computation.
- If `root_ != nullptr`, `root_` must be owned by this computation.
- `remove_instruction(inst)` requires all of:
  1. `inst != nullptr` and `inst` is owned by this computation,
  2. `inst != root_` (cannot delete the computation's output), and
  3. `inst->user_count() == 0` (cannot delete an instruction still consumed by another op).

### Public API

```cpp
class HloComputation {
public:
    explicit HloComputation(std::string name);
    HloComputation(const HloComputation&) = delete;
    HloComputation& operator=(const HloComputation&) = delete;

    const std::string& name() const;

    // Takes ownership of `instruction` and returns a non-owning pointer to it.
    // Throws std::invalid_argument if null or if its name already exists in this computation.
    HloInstruction* add_instruction(std::unique_ptr<HloInstruction> instruction);

    // Removes an unused, non-root instruction owned by this computation.
    // Calls instruction->detach_from_operands() before destroying it.
    // Throws std::invalid_argument if null, not owned, is root, or still has users.
    void remove_instruction(HloInstruction* instruction);

    // Root (output) instruction.
    HloInstruction* root_instruction() const;
    void set_root_instruction(HloInstruction* root);  // Throws if null or not owned.

    // Lookups & iteration.
    int64_t instruction_count() const;
    const std::vector<std::unique_ptr<HloInstruction>>& instructions() const;
    HloInstruction* find_instruction(const std::string& name) const;  // nullptr if not found.
    std::vector<HloParameterInstruction*> parameter_instructions() const;  // Sorted by parameter_number.

    // Returns all instructions in post-order (operands before users).
    // Starts DFS from root_ (if set), then visits any remaining unvisited instructions.
    // Throws std::logic_error if a cycle is detected.
    std::vector<HloInstruction*> make_instructions_topological_sort() const;

    // Formats as TinyHLO text. When `is_entry` is true, prefixes header with "ENTRY ".
    std::string to_string(bool is_entry = false) const;

private:
    std::string name_;
    std::vector<std::unique_ptr<HloInstruction>> instructions_;
    HloInstruction* root_ = nullptr;
};
```

### Text Format (`to_string`)

Instructions are printed in `make_instruction_post_order()`, indented by 2 spaces, with `ROOT ` prefixed to `root_`:

```text
ENTRY main {
  %x = f32[4,8] parameter(0)
  %w = f32[8,16] parameter(1)
  ROOT %mm = f32[4,16] dot(%x,%w)
}
```

When `is_entry == false`, omit `ENTRY `:

```text
helper {
  ...
}
```

---

## 4. `HloModule` Specification

**Header:** `include/tinyxla/hlo_module.h`  
**Source:** `src/hlo_module.cpp`

### Responsibilities
1. Own a flat list of `HloComputation`s belonging to a compiled program.
2. Track the single **`entry_computation_`** (`ENTRY`).
3. Enforce unique, non-empty computation names within the module.
4. Format the full module as TinyHLO text.

### Invariants
- `name_` is non-empty.
- Every computation in `computations_` is non-null and has a unique `name()`.
- If `entry_computation_ != nullptr`, it must be owned by this module.

### Public API

```cpp
class HloModule {
public:
    explicit HloModule(std::string name);
    HloModule(const HloModule&) = delete;
    HloModule& operator=(const HloModule&) = delete;

    const std::string& name() const;

    // Takes ownership of `computation` and returns a non-owning pointer to it.
    // Throws std::invalid_argument if null or duplicate name.
    HloComputation* add_computation(std::unique_ptr<HloComputation> computation);

    // Convenience: adds `computation` and sets it as the ENTRY computation.
    HloComputation* add_entry_computation(std::unique_ptr<HloComputation> computation);

    HloComputation* entry_computation() const;
    int64_t computation_count() const;
    const std::vector<std::unique_ptr<HloComputation>>& computations() const;
    HloComputation* find_computation(const std::string& name) const;  // nullptr if not found.

    std::string to_string() const;

private:
    std::string name_;
    std::vector<std::unique_ptr<HloComputation>> computations_;
    HloComputation* entry_computation_ = nullptr;
};
```

### Text Format (`to_string`)

Header `HloModule <name>`, followed by a blank line and each computation's `to_string(is_entry)` separated by blank lines:

```text
HloModule linear_relu

ENTRY main {
  %x = f32[4,8] parameter(0)
  %w = f32[8,16] parameter(1)
  %b = f32[16] parameter(2)
  %mm = f32[4,16] dot(%x,%w)
  %bcast = f32[4,16] broadcast(%b), dimensions={1}
  %bias = f32[4,16] add(%mm,%bcast)
  %zero = f32[] constant(0)
  %zeros = f32[4,16] broadcast(%zero), dimensions={}
  ROOT %out = f32[4,16] max(%bias,%zeros)
}
```
