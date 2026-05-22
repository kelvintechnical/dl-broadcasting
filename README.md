# Lab 04: Broadcasting — Stretching Tensors Without Loops

**Series:** `dl-foundations-math` · **Lab 4 of the Novice → Expert path**
**Subjects covered:** broadcasting rules, `unsqueeze`, `None` slicing, `expand` vs `repeat`, bias addition, normalization, attention masks
**Career arcs covered:** ML Engineer (every bias add), AI Engineer (attention masks), Kaggle (vectorized features), Research (paper code), Interview (top-5 debugging skill)
**Prerequisite:** [`dl-tensors-and-shapes`](https://github.com/kelvintechnical/dl-tensors-and-shapes), [`dl-tensor-operations`](https://github.com/kelvintechnical/dl-tensor-operations), [`dl-matrix-multiplication`](https://github.com/kelvintechnical/dl-matrix-multiplication)
**Time Estimate:** 40–50 minutes
**Difficulty arc:** Tasks 1–6 foundation · 7–12 practical · 13–17 advanced · 18–20 interview-realistic

---

## 🎯 Objective

Master broadcasting so completely that you can predict whether two tensors are compatible just by glancing at their shapes. By the end of this lab you can fix any *"shapes are not broadcastable"* error in seconds.

---

## 🧠 Concept: Broadcasting Is Free Stretching

```
Shape rule (right to left):
  For each pair of dimensions, one of these must be true:
    1. They are equal
    2. One of them is 1
    3. One of them is missing (acts like 1)

Examples:
  (3,)          and (4, 3)            -> compatible -> result (4, 3)
  (4, 1)        and (4, 3)            -> compatible -> result (4, 3)
  (8, 1, 6, 1)  and (   7, 1, 5)      -> compatible -> result (8, 7, 6, 5)
  (3,)          and (4,)              -> NOT compatible

If compatible, the smaller tensor is "virtually stretched" to match.
No new memory is allocated.
```

> **The mantra:** Right-align. Each pair equal, or one is `1`, or one is missing. If yes everywhere, broadcasts.

---

## 📚 Broadcasting Reference Table

| Shape A | Shape B | Compatible? | Result |
|---|---|---|---|
| `(3,)` | `(3,)` | yes | `(3,)` |
| `(3,)` | `(4, 3)` | yes | `(4, 3)` |
| `(4, 3)` | `(3,)` | yes | `(4, 3)` |
| `(4, 1)` | `(4, 3)` | yes | `(4, 3)` |
| `(4, 1)` | `(1, 3)` | yes | `(4, 3)` |
| `(2, 1, 3)` | `(4, 3)` | yes | `(2, 4, 3)` |
| `(4, 3)` | `(4,)` | **no** | error |
| `(3,)` | `(4,)` | **no** | error |

Helpful tools:

| Tool | Use |
|---|---|
| `x.unsqueeze(dim)` | Insert a size-1 dim at `dim` |
| `x[..., None]` | Same as `unsqueeze` on the last dim |
| `x.expand(...)` | Pretend a size-1 dim is bigger (no memory) |
| `x.repeat(...)` | Actually copy values (uses memory) |
| `torch.broadcast_shapes(s1, s2)` | Tell you if shapes are compatible |
| `torch.broadcast_tensors(a, b)` | Returns the broadcast versions |

---

## 🛣️ Career Pathway Sidebar

| Level | Why this lab matters |
|---|---|
| Self-taught | Bias addition is broadcasting |
| Kaggle | Normalization and feature scaling are broadcasting |
| ML Engineer interview | "Make these shapes work" is a daily task |
| AI Engineer (LLM) | Attention masks broadcast across batch, heads, sequence |
| Research | Modern papers assume broadcasting fluency |

---

## 🔧 The 20 Tasks

> Each task has the standard four blocks (**Purpose / code / Expected output / Switches / Output decoded / Troubleshoot**) **plus** an **In plain English** narration with an analogy.

---

### Task 1 — Scalar broadcasts to anything

**Purpose:** The simplest broadcast.

```python
import torch
x = torch.tensor([[1, 2, 3],
                  [4, 5, 6]])
print(x + 10)
```

**In plain English:**
> "Add `10` to every cell of a `(2, 3)` matrix using a single scalar."

**Analogy:** One drop of food coloring shared across every glass in a tray. No copying — PyTorch reuses the scalar at every position without allocating a `(2, 3)` matrix of 10s.

**What we're proving:** A scalar has zero dims, so it fits **any** shape. This is the simplest case of broadcasting.

**Expected output:**

```
tensor([[11, 12, 13],
        [14, 15, 16]])
```

**Switches**

| Token | Meaning |
|---|---|
| `x + 10` | Scalar broadcasts to `(2, 3)` |

**Output decoded**

| Line | Meaning |
|---|---|
| `+10` added everywhere | A scalar has no dims, fits everything |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Type error | Scalar must be a compatible dtype |

---

### Task 2 — Row vector broadcasts down rows

**Purpose:** A `(3,)` vector applied to every row of a `(2, 3)` matrix.

```python
import torch
M = torch.tensor([[1, 2, 3],
                  [4, 5, 6]])
row = torch.tensor([10, 20, 30])
print(M + row)
```

**In plain English:**
> "Add a length-3 row vector to a `(2, 3)` matrix. The same row gets added to **both** rows of the matrix."

**Analogy:** A stencil pressed onto every row of a grid. The stencil pattern (`[10, 20, 30]`) is identical each time; you just apply it more times — once per row.

**What we're proving:** A `(3,)` shape right-aligns with the rightmost dim of `(2, 3)` and "stretches" down the row axis. No memory is duplicated.

**Expected output:**

```
tensor([[11, 22, 33],
        [14, 25, 36]])
```

**Switches**

| Token | Meaning |
|---|---|
| `row` shape `(3,)` | Aligned with rightmost dim of `M (2, 3)` |

**Output decoded**

| Line | Meaning |
|---|---|
| Same row added | Each row of `M` got `+row` |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Wanted to add per row | Use a **column vector** instead (Task 3) |

---

### Task 3 — Column vector broadcasts across columns

```python
import torch
M = torch.tensor([[1, 2, 3],
                  [4, 5, 6]])
col = torch.tensor([[100],
                    [200]])
print(M + col)
```

**In plain English:**
> "Add a `(2, 1)` column vector to a `(2, 3)` matrix. Row 0 gets `+100` everywhere; row 1 gets `+200` everywhere."

**Analogy:** A column of stickers, one per row. Each row gets its own sticker value, but the same sticker repeats across all 3 columns of that row.

**What we're proving:** A `(N, 1)` shape stretches along the columns. Critical for per-row biases and offsets.

**Expected output:**

```
tensor([[101, 102, 103],
        [204, 205, 206]])
```

**Switches**

| Token | Meaning |
|---|---|
| `col` shape `(2, 1)` | Stretches across 3 columns |

**Output decoded**

| Line | Meaning |
|---|---|
| `+100` and `+200` per row | Column vector applied row-wise |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Used `(2,)` and broadcasting failed | `(2,)` is treated as `(1, 2)`, which is **not** `(2, 1)` |

---

### Task 4 — Use `unsqueeze` to fix shape

```python
import torch
v = torch.tensor([1, 2, 3])
print("v:", v.shape)
print("v.unsqueeze(0):", v.unsqueeze(0).shape)
print("v.unsqueeze(1):", v.unsqueeze(1).shape)
```

**In plain English:**
> "`unsqueeze(0)` inserts a new dim at position 0 — a length-3 vector becomes `(1, 3)`. `unsqueeze(1)` inserts at position 1 — `(3, 1)`. Same data, different orientation."

**Analogy:** Folding origami. The same paper, but you've added an extra fold that PyTorch now counts as a dimension. The numbers don't change; only the addressing system does.

**What we're proving:** `unsqueeze` adds a **size-1** dim. This is the universal tool for converting between row and column orientations and for prepping shapes for broadcasting.

**Expected output:**

```
v: torch.Size([3])
v.unsqueeze(0): torch.Size([1, 3])
v.unsqueeze(1): torch.Size([3, 1])
```

**Switches**

| Token | Meaning |
|---|---|
| `unsqueeze(0)` | Insert dim at position 0 |
| `unsqueeze(1)` | Insert dim at position 1 |

**Output decoded**

| Line | Meaning |
|---|---|
| Row vs column | `(1, 3)` is a row, `(3, 1)` is a column |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Wrong direction | Visualize the shape — pick row or column based on intent |

---

### Task 5 — `None` slicing is shorthand for `unsqueeze`

```python
import torch
v = torch.tensor([1, 2, 3])
print(v[None, :].shape)
print(v[:, None].shape)
```

**In plain English:**
> "`v[None, :]` is identical to `v.unsqueeze(0)`. `v[:, None]` is identical to `v.unsqueeze(1)`. Just a shorter syntax."

**Analogy:** Like `&&` vs `and` in code — both work, both do the same thing. Pick whatever your codebase prefers.

**What we're proving:** `None` inside a slice is shorthand for "insert a size-1 dim here." Modern PyTorch code uses `None` over `unsqueeze` for brevity, especially in chained operations.

**Expected output:**

```
torch.Size([1, 3])
torch.Size([3, 1])
```

**Switches**

| Token | Meaning |
|---|---|
| `v[None, :]` | Insert dim at front |
| `v[:, None]` | Insert dim at end |

**Output decoded**

| Line | Meaning |
|---|---|
| Same as `unsqueeze` | Just shorter syntax |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Code style argument | Pick one of `None` or `unsqueeze` per codebase |

---

### Task 6 — Compare compatible shapes

```python
import torch
print(torch.broadcast_shapes((4, 3), (3,)))
print(torch.broadcast_shapes((4, 1), (1, 3)))
print(torch.broadcast_shapes((8, 1, 6, 1), (7, 1, 5)))
```

**In plain English:**
> "Ask PyTorch what shape would result from broadcasting two shapes — **without** actually creating any tensors."

**Analogy:** Like a TSA agent checking whether your bag fits in the overhead bin before you board. No commitment, just a yes/no.

**What we're proving:** `torch.broadcast_shapes` is the way to verify compatibility programmatically. Use it in tests to catch shape bugs before they hit production.

**Expected output:**

```
torch.Size([4, 3])
torch.Size([4, 3])
torch.Size([8, 7, 6, 5])
```

**Switches**

| Token | Meaning |
|---|---|
| `torch.broadcast_shapes(...)` | Check compatibility without running an op |

**Output decoded**

| Line | Meaning |
|---|---|
| Result shape | What an op between those shapes would produce |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Confused on a 4D case | Use this function to verify |

---

### Task 7 — When broadcasting fails

```python
import torch
a = torch.zeros(3, 4)
b = torch.zeros(3)
try:
    print((a + b).shape)
except RuntimeError as e:
    print("fail:", e)
```

**In plain English:**
> "Try `(3, 4) + (3,)`. It **fails** because the right-aligned pair is `4 vs 3` — not equal, and neither is `1`."

**Analogy:** Trying to plug a 4-pin cable into a 3-pin socket. The connector doesn't match. Failure happens before any computation runs.

**What we're proving:** Broadcasting **always** right-aligns. Without an explicit `unsqueeze`, this mismatch is a hard error — not a warning, not a silent reshape.

**Expected output:**

```
fail: The size of tensor a (4) must match the size of tensor b (3) at non-singleton dimension 1
```

**Switches**

| Token | Meaning |
|---|---|
| Right-align | `(3, 4)` and `(3,)` → last dims `4 vs 3` |

**Output decoded**

| Line | Meaning |
|---|---|
| Mismatch on dim 1 | Neither equal nor `1` |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Need to broadcast | `b.unsqueeze(1)` makes it `(3, 1)`, then it works (Task 8) |

---

### Task 8 — Fix it with `unsqueeze`

```python
import torch
a = torch.zeros(3, 4)
b = torch.zeros(3).unsqueeze(1)
print((a + b).shape)
```

**In plain English:**
> "Unsqueeze the `(3,)` vector into `(3, 1)`. Now `(3, 4)` and `(3, 1)` align: `4 vs 1` OK, `3 vs 3` OK."

**Analogy:** Adapting your 3-pin plug with an adapter whose pin is a "wildcard." Now it slots into the 4-pin socket because the adapter pin stretches to any size.

**What we're proving:** The universal fix is **"add a 1 somewhere via `unsqueeze` or `[..., None, ...]`."** Find the failing dim, add a `1`, broadcasting now succeeds.

**Expected output:**

```
torch.Size([3, 4])
```

**Switches**

| Token | Meaning |
|---|---|
| `b.unsqueeze(1)` | `(3,) → (3, 1)` |

**Output decoded**

| Line | Meaning |
|---|---|
| Now `(3, 4)` | Broadcasting works |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Same fail | Make sure you unsqueezed on dim 1, not dim 0 |

---

### Task 9 — Outer product via broadcasting

```python
import torch
u = torch.tensor([1, 2, 3])
v = torch.tensor([10, 20, 30, 40])

outer = u[:, None] * v[None, :]
print(outer.shape)
print(outer)
```

**In plain English:**
> "`u` becomes `(3, 1)`. `v` becomes `(1, 4)`. Multiply them. Get `(3, 4)` — the outer product."

**Analogy:** Like a chess tournament's pairing table — every player on the row meets every player on the column, and the product fills the cell.

**What we're proving:** Outer product via broadcasting: `u[:, None] * v[None, :]`. This pattern shows up in low-rank approximations (LoRA), bilinear forms, and any "all-pairs" computation.

**Expected output:**

```
torch.Size([3, 4])
tensor([[ 10,  20,  30,  40],
        [ 20,  40,  60,  80],
        [ 30,  60,  90, 120]])
```

**Switches**

| Token | Meaning |
|---|---|
| `u[:, None]` | `(3, 1)` |
| `v[None, :]` | `(1, 4)` |
| `*` | Element-wise multiply with broadcasting |

**Output decoded**

| Line | Meaning |
|---|---|
| `(3, 4)` | Outer product shape |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Wrong direction | Make sure column is first (`[:, None]`), row is second (`[None, :]`) |

---

### Task 10 — Normalize per-channel

```python
import torch
img = torch.rand(3, 32, 32)
mean = img.mean(dim=(1, 2), keepdim=True)
std = img.std(dim=(1, 2), keepdim=True)

normalized = (img - mean) / std
print("mean shape:", mean.shape)
print("normalized shape:", normalized.shape)
```

**In plain English:**
> "Compute the mean across `(H, W)` per channel — shape `(3, 1, 1)` thanks to `keepdim=True`. Subtract from the image. Broadcasting fills the `32 × 32` per channel."

**Analogy:** Setting each room's thermostat to its own ideal temperature. Each channel (room) has its own mean (ideal temp), and every pixel (square foot) in that channel gets adjusted by the same amount.

**What we're proving:** **`keepdim=True` is critical** — it preserves the dim as size `1` so broadcasting can stretch it back to the original shape. Without it, the reduced tensor becomes incompatible.

**Expected output:**

```
mean shape: torch.Size([3, 1, 1])
normalized shape: torch.Size([3, 32, 32])
```

**Switches**

| Token | Meaning |
|---|---|
| `keepdim=True` | Preserve dims as size `1` for broadcasting |
| `mean shape (3, 1, 1)` | Broadcasts across `32 × 32` |

**Output decoded**

| Line | Meaning |
|---|---|
| Shape preserved | Normalization is broadcast-friendly |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| `not broadcastable` | Without `keepdim=True` you lose the dim and broadcast fails |

---

### Task 11 — `expand` vs `repeat`

```python
import torch
v = torch.tensor([[1], [2], [3]])

expanded = v.expand(3, 4)
repeated = v.repeat(1, 4)

print("expanded shape:", expanded.shape, "storage shared:", expanded.is_set_to(v))
print("repeated shape:", repeated.shape)
```

**In plain English:**
> "`expand(3, 4)` creates a `(3, 4)` view **without** new memory. `repeat(1, 4)` creates a `(3, 4)` with **all values copied**."

**Analogy:** `expand` is like projecting a slide onto a wall — virtual copies, no extra paper used. `repeat` is photocopying the slide 4 times — real copies, real paper consumed.

**What we're proving:** Prefer `expand` for read-only views (saves memory, often a lot). Use `repeat` only when you need an **independently mutable** copy of the data.

**Expected output:**

```
expanded shape: torch.Size([3, 4]) storage shared: False
repeated shape: torch.Size([3, 4])
```

**Switches**

| Token | Meaning |
|---|---|
| `expand` | Virtually stretches a size-1 dim, no new memory |
| `repeat` | Physically copies data, uses memory |

**Output decoded**

| Line | Meaning |
|---|---|
| Same shape, different costs | Prefer `expand` when possible |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| `expand` shape error | Can only expand dims that are size `1` |

---

### Task 12 — Bias add in `nn.Linear`

```python
import torch
X = torch.randn(32, 10)
W = torch.randn(10, 5)
b = torch.randn(5)

Y = X @ W + b
print(Y.shape)
```

**In plain English:**
> "`X @ W` gives `(32, 5)`. Bias `b` is `(5,)`. Broadcasting stretches `b` up the batch dim to `(32, 5)`. Same bias added to every one of the 32 samples."

**Analogy:** Adding the same tip rate to 32 different restaurant bills. The tip rate (`b`) is identical; the bill amounts (`X @ W`) differ. Per-bill answer = bill × tip rate, plus the same fixed surcharge.

**What we're proving:** Every dense layer in every neural network does this exact broadcast. It's the reason `nn.Linear` works — and it's why `b` is always `(out_features,)`.

**Expected output:**

```
torch.Size([32, 5])
```

**Switches**

| Token | Meaning |
|---|---|
| `+ b` | Broadcasts `(5,)` across batch dim `(32, 5)` |

**Output decoded**

| Line | Meaning |
|---|---|
| Same bias added per sample | The classic broadcast use case |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Bias shape wrong | Must equal `out_features` |

---

### Task 13 — 4D broadcasting (batch of images plus per-channel)

```python
import torch
batch = torch.zeros(8, 3, 32, 32)
channel_mean = torch.tensor([0.485, 0.456, 0.406])

mean = channel_mean[None, :, None, None]
print(mean.shape)
print((batch - mean).shape)
```

**In plain English:**
> "Image batch is `(8, 3, 32, 32)`. Channel mean is `(3,)`. Reshape mean to `(1, 3, 1, 1)`. Broadcasting handles the rest — same mean applied to all 8 images × `32 × 32` pixels per channel."

**Analogy:** A photo filter applied per color channel. The R channel gets one filter; G gets another; B gets a third. The same per-channel filter is applied to all 8 photos and to every one of the `32 × 32` pixels.

**What we're proving:** `[None, :, None, None]` is the **ImageNet normalization pattern** used in every CV training pipeline. Burn it into memory.

**Expected output:**

```
torch.Size([1, 3, 1, 1])
torch.Size([8, 3, 32, 32])
```

**Switches**

| Token | Meaning |
|---|---|
| `[None, :, None, None]` | Insert size-1 dims to match `(B, C, H, W)` |

**Output decoded**

| Line | Meaning |
|---|---|
| Mean broadcasts to image batch | Standard ImageNet normalization pattern |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Did the wrong direction | Channel dim is `1` in `(B, C, H, W)` |

---

### Task 14 — Build a causal attention mask

```python
import torch
T = 5
mask = torch.tril(torch.ones(T, T))
print(mask)

mask4d = mask[None, None, :, :]
print(mask4d.shape)
```

**In plain English:**
> "Build a lower-triangular `5×5` mask of 1s. Add two leading dims (batch, heads) → shape `(1, 1, 5, 5)`."

**Analogy:** A "look-back-only" restriction. Position 4 can see positions 0 through 4. Position 0 can only see itself. This is exactly how GPT-style left-to-right text generation works — each token can only attend to itself and previous tokens.

**What we're proving:** This 4D mask broadcasts across `(B, H, T, T)` attention scores in every transformer. The `[None, None]` prefix is what makes the mask universal across batches and heads.

**Expected output:**

```
tensor([[1., 0., 0., 0., 0.],
        [1., 1., 0., 0., 0.],
        [1., 1., 1., 0., 0.],
        [1., 1., 1., 1., 0.],
        [1., 1., 1., 1., 1.]])
torch.Size([1, 1, 5, 5])
```

**Switches**

| Token | Meaning |
|---|---|
| `torch.tril` | Lower triangular |
| `[None, None, ...]` | Add batch and head dims for broadcasting |

**Output decoded**

| Line | Meaning |
|---|---|
| `(1, 1, T, T)` | Will broadcast across `(B, H, T, T)` scores |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Forgot to broadcast | Without `[None, None]`, mask won't fit 4D scores |

---

## Task 15 — Human-English Breakdown: Reading Broadcasts

The big idea:
> **Right-align** the shapes. Walk pair by pair from the right. Each pair must be **equal**, or **one must be 1**, or **one must be missing**. If yes everywhere, you can broadcast.

---

### Lab 15a — The right-align template

For any pair of shapes, write them out right-aligned:

```
shape A:        4, 3
shape B:           3
```

Now check column by column from the right:

```
3 vs 3 -> OK (equal)
4 vs _ -> OK (missing on B, treat as 1)
```

Both pass, so they broadcast to `(4, 3)`.

**Analogy:** Like reading a parking lot from the rightmost spot. Each spot has a car or a "ghost car" (the implicit `1`). Walk the lot. If any pair has two real cars of different sizes, broadcasting fails.

---

### Lab 15b — One that fails

```
shape A:        3, 4
shape B:           3
```

Check column by column from the right:

```
4 vs 3 -> FAIL (not equal, neither is 1)
```

Broadcasting fails immediately on the right. **You don't even need to check the next column.**

---

### Lab 15c — Fix with reshape

If you can change the shape, where do you add a `1`?

```
shape A:        3, 4
shape B (new): 3, 1
```

```
4 vs 1 -> OK (one is 1)
3 vs 3 -> OK (equal)
```

Now it broadcasts to `(3, 4)`.

**What we are proving:** The fix is always **"add a 1 in the failing column."** That's the entire debugging algorithm.

---

### Lab 15d — Trace a 4D case

```
shape A: 8, 1, 6, 1
shape B:    7, 1, 5
```

Right-align (B is missing leading dim):

```
8, 1, 6, 1
1, 7, 1, 5
```

```
1 vs 5 -> OK (one is 1)
6 vs 1 -> OK (one is 1)
1 vs 7 -> OK (one is 1)
8 vs 1 -> OK (one is 1)
```

All pass. Result: `(8, 7, 6, 5)`. Notice how the result takes the **larger** of each pair.

---

### Lab 15e — Why bias addition works

In `Y = X @ W + b`:

```
X @ W shape:    32, 5
b shape:            5
```

Right-align: `5 vs 5` OK, `32 vs missing` OK. Broadcasts to `(32, 5)`.

This is what makes `nn.Linear` work.

---

### Lab 15f — Why per-channel normalization works

```
batch shape:    8, 3, 32, 32
mean shape:     1, 3,  1,  1
```

```
32 vs 1 -> OK
32 vs 1 -> OK
 3 vs 3 -> OK (equal)
 8 vs 1 -> OK
```

Result: `(8, 3, 32, 32)`. The mean has a "wildcard" in every dim except channel; broadcasting stretches it everywhere else.

---

### Lab 15g — Spot a bug before running it

```
queries:     32, 8, 64
keys:           7, 64
```

Right-align:

```
32, 8, 64
 1, 7, 64
```

```
64 vs 64 -> OK
 8 vs 7 -> FAIL
```

The middle dim won't match. Either pad keys to 8, or rethink the architecture.

---

### Lab 15h — When in doubt, ask PyTorch

```python
import torch
print(torch.broadcast_shapes((32, 8, 64), (7, 64)))
```

This raises a clear error. Use it like a unit test.

---

### Lab 15i — Final mental model

If you can **right-align two shapes** and walk them from the right while ticking off *"equal, 1, or missing"* — you have mastered broadcasting. Everything else is detail.

---

### Task 16 — `torch.broadcast_tensors`

**Purpose:** See the materialized broadcast.

```python
import torch
a = torch.tensor([[1], [2], [3]])
b = torch.tensor([10, 20, 30, 40])

A, B = torch.broadcast_tensors(a, b)
print(A.shape, B.shape)
```

**In plain English:**
> "Materialize what `a + b` would broadcast to, **without actually doing the operation**. Returns both tensors in their broadcast shape."

**Analogy:** Like a **preview** button. See exactly what the broadcast looks like as concrete tensors before committing to a math operation.

**What we're proving:** Useful for debugging or when you need both broadcast tensors as inputs to a function that doesn't auto-broadcast.

**Expected output:**

```
torch.Size([3, 4]) torch.Size([3, 4])
```

**Switches**

| Token | Meaning |
|---|---|
| `broadcast_tensors` | Returns both tensors in their broadcast shape |

**Output decoded**

| Line | Meaning |
|---|---|
| Both `(3, 4)` | They share the broadcast shape |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Memory usage spike | These may copy memory; rely on broadcast inside ops where possible |

---

### Task 17 — Avoid materializing with `expand`

```python
import torch
v = torch.tensor([[1], [2], [3]])
big = v.expand(3, 1000000)
print(big.shape)
```

**In plain English:**
> "Expand a `(3, 1)` tensor to `(3, 1,000,000)`. The result looks huge — but uses the **same memory** as the original 3 numbers."

**Analogy:** A movie projector. The image on the wall is 100 inches wide, but the actual film frame is 35mm. The projector "expands" the small image into a large viewing area without making a giant film.

**What we're proving:** `expand` is **read-only and memory-free**. You can use the expanded view in any computation, but you cannot modify it in place. If you need to mutate, you must `.clone()` or `.repeat()` first.

**Expected output:**

```
torch.Size([3, 1000000])
```

**Switches**

| Token | Meaning |
|---|---|
| `expand` | No memory allocated for the new dim |

**Output decoded**

| Line | Meaning |
|---|---|
| Huge shape, tiny memory | Magic of broadcasting |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Tried to modify the expanded view | Cannot mutate expanded dims; use `repeat` if needed |

---

### Task 18 — LayerNorm-style normalization

**Purpose:** Real transformer normalization.

```python
import torch
x = torch.randn(2, 5, 8)
mean = x.mean(dim=-1, keepdim=True)
var = x.var(dim=-1, keepdim=True, unbiased=False)

normalized = (x - mean) / torch.sqrt(var + 1e-5)
print(normalized.shape)
```

**In plain English:**
> "Compute the mean and variance **per row** (`dim=-1`, `keepdim=True`). Subtract the mean, divide by the sqrt-of-variance, add a tiny `1e-5` for numerical safety."

**Analogy:** Like z-scoring every student's exam answers row-by-row. Each row is independently normalized — the mean and std come from **that row alone**, not from the whole class.

**What we're proving:** This is exactly what `nn.LayerNorm` does internally. Every transformer block depends on it; getting `keepdim=True` and `dim=-1` correct is non-negotiable.

**Expected output:**

```
torch.Size([2, 5, 8])
```

**Switches**

| Token | Meaning |
|---|---|
| `mean(dim=-1, keepdim=True)` | Normalize across last dim, keep shape |
| `+ 1e-5` | Numerical stability |

**Output decoded**

| Line | Meaning |
|---|---|
| Shape preserved | LayerNorm is shape-invariant |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Shape mismatch | Forgot `keepdim=True` |

---

### Task 19 — Debug a broadcasting error in attention

**Purpose:** Classic interview trap.

```python
import torch
import math

B, H, T, D = 2, 4, 5, 8
Q = torch.randn(B, H, T, D)
K = torch.randn(B, H, T, D)

scores = Q @ K.transpose(-1, -2) / math.sqrt(D)
mask = torch.tril(torch.ones(T, T))

try:
    masked = scores.masked_fill(mask == 0, float("-inf"))
except RuntimeError as e:
    print("error:", e)

mask4d = mask[None, None, :, :]
masked = scores.masked_fill(mask4d == 0, float("-inf"))
print("fixed shape:", masked.shape)
```

**In plain English:**
> "`scores` is `(B, H, T, T)`. Naive mask is `(T, T)`. They don't broadcast as expected. Fix: `mask[None, None, :, :]` gives `(1, 1, T, T)` which broadcasts cleanly."

**Analogy:** Same as Task 14, but inside an actual error message. Reading the error, you spot the dim mismatch and add `[None, None]` to recover. This pattern is in **every** production transformer codebase.

**What we're proving:** Every transformer's mask gets `[None, None, :, :]` so it broadcasts across batch and heads automatically. Memorize the pattern — it's faster than reading the error each time.

**Expected output:**

```
fixed shape: torch.Size([2, 4, 5, 5])
```

**Switches**

| Token | Meaning |
|---|---|
| `masked_fill` | Needs broadcastable mask |
| `mask[None, None, ...]` | Adds batch and head dims |

**Output decoded**

| Line | Meaning |
|---|---|
| Now compatible | Mask broadcasts to scores |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Same broadcasting error | Make sure the new dims are **leading**, not trailing |

---

### Task 20 — Interview scenario: vectorized pairwise distance

**Task statement:** *"Given two batches of vectors of shape `(N, D)` and `(M, D)`, compute the pairwise Euclidean distance matrix of shape `(N, M)` using **only** broadcasting — no Python loops."*

```python
import torch
A = torch.randn(4, 3)
B = torch.randn(5, 3)

diff = A[:, None, :] - B[None, :, :]
dist = torch.sqrt((diff ** 2).sum(dim=-1))
print(dist.shape)
print(dist)
```

**In plain English:**
> "`A` is `(4, 3)`. `B` is `(5, 3)`. Insert dims: `A[:, None, :]` → `(4, 1, 3)`, `B[None, :, :]` → `(1, 5, 3)`. Subtract — broadcasts to `(4, 5, 3)`. Square. Sum on the `D` dim. Sqrt. Result: `(4, 5)` pairwise distance matrix."

**Analogy:** Like a road-trip distance table between every US city and every European city. The `[:, None, :]` and `[None, :, :]` tricks let PyTorch compute **all pairs** without you writing two nested loops.

**What we're proving:** This pattern is the foundation of **k-NN**, **contrastive losses**, **triplet losses**, and **similarity search**. Top-10 ML interview question. Master it.

**Expected output:**

```
torch.Size([4, 5])
tensor([...])
```

**Step-by-step rationale**

| Step | Why |
|---|---|
| `A[:, None, :]` → `(4, 1, 3)` | Insert dim for B |
| `B[None, :, :]` → `(1, 5, 3)` | Insert dim for A |
| Subtract | Broadcasts to `(4, 5, 3)` |
| Square and sum on `dim=-1` | Squared distance |
| `sqrt` | Euclidean distance |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Loops appearing | This task is pass/fail on whether you avoided Python loops |

---

## 🔍 Broadcasting Decision Guide

```
Have a "not broadcastable" error?
  1. Print both shapes.
  2. Right-align them.
  3. Walk pair by pair from the right.
  4. Find the dim that fails.
  5. Add a 1 there with .unsqueeze(dim) or [..., None, ...].

Want to know the resulting shape without running?
  -> torch.broadcast_shapes(s1, s2)

Need to actually fill the values (mutate)?
  -> repeat (uses memory)
Need only the virtual shape (read-only)?
  -> expand (free)
```

---

## ✅ Lab Checklist (20 Tasks)

- [ ] 01 Scalar broadcasts to anything
- [ ] 02 Row vector broadcasts down rows
- [ ] 03 Column vector broadcasts across columns
- [ ] 04 `unsqueeze` to fix shapes
- [ ] 05 `None` slicing shorthand
- [ ] 06 `torch.broadcast_shapes` check
- [ ] 07 Recognize a failing case
- [ ] 08 Fix it with `unsqueeze`
- [ ] 09 Outer product with broadcasting
- [ ] 10 Per-channel image normalization
- [ ] 11 `expand` vs `repeat`
- [ ] 12 Bias add in `nn.Linear`
- [ ] 13 4D image batch normalization
- [ ] 14 Build a causal attention mask
- [ ] 15 Read broadcasts as right-aligned columns
- [ ] 16 `torch.broadcast_tensors`
- [ ] 17 Memory-free `expand`
- [ ] 18 LayerNorm-style normalization
- [ ] 19 Debug attention mask shape
- [ ] 20 Vectorized pairwise distance

---

## ⚠️ Common Pitfalls

| Mistake | Symptom | Fix |
|---|---|---|
| Forgot `keepdim=True` | Broadcast fails after reduction | Always `keepdim=True` if you'll broadcast |
| Wrong direction (row vs column) | Off-by-one in output | Visualize the shape before adding |
| Used `repeat` when `expand` would do | Wasted memory | Prefer `expand` |
| Forgot leading `None` for 4D mask | Mask shape error | Use `[None, None, :, :]` |
| Tried to mutate `expand`ed view | Cannot modify | Use `.clone()` or `repeat` first |
| Confused `(2,)` with `(1, 2)` | Wrong broadcast | Explicit `unsqueeze` |

---

## 🎯 Career & Interview Strategy

**Self-learner**
- Lab 15's right-align mental model is the **single most-used debugging tool** in PyTorch.

**Kaggle / portfolio**
- Feature normalization, pairwise similarity, batched data prep are all broadcasting.

**ML Engineer interview**
- Task 20 (vectorized pairwise distance) is a **top-10** ML interview question.

**AI Engineer (LLM)**
- Tasks 14 and 19 are how attention masks ship in production.

**Research**
- Lucidrains-style transformer code uses einsum + broadcasting fluently. Get there.

---

## 🔗 Related Labs

| Lab | Connection |
|---|---|
| [`dl-tensors-and-shapes`](https://github.com/kelvintechnical/dl-tensors-and-shapes) | Prereq |
| [`dl-tensor-operations`](https://github.com/kelvintechnical/dl-tensor-operations) | Element-wise ops use broadcasting |
| [`dl-matrix-multiplication`](https://github.com/kelvintechnical/dl-matrix-multiplication) | Combines with broadcasting for bias add |
| [`dl-indexing-and-slicing`](https://github.com/kelvintechnical/dl-indexing-and-slicing) | `None` slicing for broadcast prep |

---

## 👤 Author

**Kelvin R. Tobias**
[kelvinintech.com](https://kelvinintech.com) · [GitHub](https://github.com/kelvintechnical) · [LinkedIn](https://www.linkedin.com/in/kelvin-r-tobias-211949219)
