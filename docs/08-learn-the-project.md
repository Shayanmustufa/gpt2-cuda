# 08 — Learn This Project (explained version)

**How to read:** each idea has *what it is* -> *a tiny example you can check by hand* -> *where it is in our code*. Do one section per sitting.
Stuck on a word? See the glossary (section 11). Numbers are from our PC with GPT-2 Small unless stated; final ones go in `07-results-log.md`.

---
## 1. What we built
GPT-2 answers one question again and again: **"given this text, which token comes next?"** To write 100 words it answers about 130 times.
```
"The capital of France is" -> token ids -> GPT-2 -> a score for each of 50,257 tokens -> pick one (" Paris") -> add it -> repeat
```
PyTorch can already do this. Our project is writing **every step ourselves as GPU kernels**, proving it is right, and making it fast.

Two words used everywhere:
- **Vector** = a list of numbers. **Matrix** = a table of numbers.
- **Weights (parameters)** = numbers the model learned in training. We only *load* them (124 million for Small). Using them is called **inference**.

---
## 2. The model, step by step
### 2.1 Tokenizer: text -> numbers
A token is a common piece of text. It starts from single bytes and repeatedly glues the neighbouring pair that was most common in training (**BPE**):
```
l o w e r   ->   lo w e r   ->   low e r   ->   low er        (2 tokens; example only)
```
Real example: `"Hello world"` -> `[15496, 995]`. The order of gluing is a fixed list of 50,000 rules. Code: `tokenizer/tokenizer.cpp`.

### 2.2 Embedding: numbers -> vectors
An id such as 995 means nothing by itself. Row 995 of a big table gives **768 numbers** describing that token. We add another row for its *position*,
because "dog bites man" and "man bites dog" have the same tokens in a different order.

### 2.3 One block (Small repeats it 12 times, XL 48 times)
```
x  -> LayerNorm -> Attention -> add back to x  -> LayerNorm -> MLP -> add back to x
```
**LayerNorm** keeps numbers in a healthy range. Example `[1, 2, 3, 6]`: mean = 3, standard deviation = 1.87, so `(x - mean) / std` = `[-1.07, -0.53, 0, 1.60]`.
(Then a learned multiply and add.)

**MLP** = matrix (768 -> 3072), then GELU, then matrix (3072 -> 768). It thinks about each token alone.
**GELU** is a smooth "keep positives, kill negatives": gelu(2) = 1.95, gelu(0) = 0, gelu(-2) = -0.05. Without such a bend, many matrix layers would collapse into one.

**Residual ("add back")** means `x = x + f(x)`: each layer makes a *correction* to x instead of replacing it, so information is not lost.

### 2.4 Attention = a smart search in the past
Like a library: **Q**uery = what I want, **K**ey = the label on each book, **V**alue = the book's content.
Each token makes its own Q, K and V (one matrix multiply). Worked example for token 3, with 2 numbers per vector:
```
Q3 = [1,0]     K1 = [1,0]   K2 = [0,1]   K3 = [1,1]      V1 = [10,0]  V2 = [0,10]  V3 = [5,5]
1) score  = Q3 . K      ->  1, 0, 1                   (dot product: multiply pairs and add; big = good match)
2) softmax              ->  0.42, 0.16, 0.42          (turned into percentages)
3) output = 0.42*V1 + 0.16*V2 + 0.42*V3  =  [6.3, 3.7]
```
- In GPT-2 the score is also divided by sqrt(64) = 8, so it does not grow with vector length.
- **Causal mask:** token 3 may use tokens 1-3 but never 4, 5, ... (that would be seeing the answer).
- **12 heads:** 768 is cut into 12 pieces of 64. Each head searches for something different (grammar, names, ...), then the pieces are joined.

**Softmax** turns any scores into percentages: `e^score / sum`. Example `[2, 1, 0]`: e^x = 7.39, 2.72, 1.00, sum 11.11 -> **0.67, 0.24, 0.09**.
*Why subtract the maximum first?* e^1000 overflows. `[0, -1, -2]` gives e^x = 1, 0.37, 0.14, sum 1.50 -> the **same** 0.67, 0.24, 0.09, with no overflow.

### 2.5 LM head and sampling
The last vector is multiplied by the embedding table, giving 50,257 scores (**logits**). To choose:
- **Greedy:** the highest. **Temperature:** divide scores by T first. `[2,1,0]` with T = 0.5 becomes `[4,2,0]` -> 0.87, 0.12, 0.02 (more sure of itself).
- **Top-k:** keep only the k best, then draw randomly: A 0.5, B 0.3, C 0.2 -> running totals 0.5, 0.8, 1.0. Random number 0.62 falls in B's part, so choose **B**.

### 2.6 KV cache, prefill, decode (the most important idea)
K and V of old tokens **never change**. So keep them instead of recomputing:
```
Prefill  "The capital of France is"   5 tokens together -> store 5 K and 5 V per head per layer -> first new token
Decode   " Paris"                     1 token: make its Q,K,V, append K,V, compare its Q with all 6 stored K
Decode   ","                          1 token: compare with 7 stored K ...
```
| | Prefill | Decode |
|---|---|---|
| Tokens at once | T (e.g. 253) | 1 |
| Operation | matrix x matrix (**GEMM**) | vector x matrix (**GEMV**) |
| Times each weight is used after loading it | 253 (cheap to reuse) | **1** (load it, use it once) |
| Limited by | compute | **memory speed** |

---
## 3. The GPU, from zero
**Kernel** = a function that runs on the GPU in thousands of copies. Think of a huge school:
| GPU word | School | Ours |
|---|---|---|
| Thread | one student | computes e.g. one output number |
| Warp | 32 students who must do the same step together | always 32 |
| Block | a classroom with a shared whiteboard (**shared memory**) | e.g. 256 threads |
| Grid | all classrooms for this exam | e.g. 384 blocks |
| SM | a room where classes are held | **48** rooms |

**Memory, nearest to farthest:** registers (in your head) -> shared memory (whiteboard) -> L2 cache (school library, 40 MB) -> DRAM (city library, 20 GB, ~300 GB/s).
Most optimizations are "make fewer trips to the city library".

**Coalescing.** A warp fetches memory together in chunks of up to 128 bytes = 32 floats:
```
good: 32 threads read W[0..31]             -> 1 trip
bad:  32 threads read W[0], W[768], ...    -> up to 32 trips for the same amount of data
```
**Occupancy.** A matrix with 768 outputs and one thread per output = 768 threads = 3 blocks of 256. But we have 48 rooms: **45 stay empty**.

**Barrier** (`__syncthreads`): wait until everyone in the class has written on the whiteboard, only then read it.

**Bank conflict.** The whiteboard has 32 marker trays (banks). If 32 students need the *same* tray they queue; if each uses a different one they go together.
That is why some arrays have odd sizes such as 33: the padding shifts rows to different trays.

**Compute-bound or memory-bound?** Ask which runs out first: the calculators or the delivery truck. For one decoded token:
```
weights per block = 1.77M + 0.59M + 2.36M + 2.36M = 7.08M;  x 12 blocks = 85M;  + LM head 38.6M  = 123.5M floats = 0.49 GB
0.49 GB / 302 GB per second = 1.6 ms  ->  at most about 600 tokens/s in FP32, whatever the kernel
```
We reach ~470. Knowing this ceiling tells you when to stop.

---
## 4. The PDC techniques, each with a small example
### 4.1 Reduction (many numbers -> one) — LayerNorm, softmax, argmax
Tree: 8 numbers need 3 rounds (log2 8) instead of 7 additions one after another:
```
3 1 7 0 4 1 6 3   ->  7 2 13 3   ->  20 5   ->  25
```
**Warp shuffle** does this in registers, no whiteboard. 4 lanes: `[3,1,7,0]` -> swap with the lane 2 away: `[10,1,10,1]` -> 1 away: `[11,11,11,11]`. Everyone has the sum.

### 4.2 Matrix multiply (GEMM): four versions
`C[m][n] = sum over k of A[m][k] * B[k][n]`
| Version | Idea | Why better |
|---|---|---|
| naive | each thread fetches its own row and column | nothing is shared; many trips |
| tiled 32x32 | the class copies one 32x32 tile of A and B to the whiteboard; all use it | each number is fetched once instead of 32 times |
| register-tiled 8x8 | each thread computes 64 outputs in its registers | 16 whiteboard reads -> 64 multiply-adds (before: 2 reads -> 1) |
| K-sliced | split the sum over k between several blocks, then add the parts | fills empty rooms when the matrix has few columns |

### 4.3 Split-K GEMV (decode)
`y[n] = sum of k = 0..3071`. Naive: 768 threads, 3 blocks. Split-K cuts the sum into 64 slices of 48 rows:
```
slice 0: k = 0..47   -> partial[0][n]
slice 1: k = 48..95  -> partial[1][n]      6 column tiles x 64 slices = 384 blocks: all 48 rooms busy
...
then y[n] = partial[0][n] + partial[1][n] + ... + partial[63][n]   (small second kernel, fixed order = same answer every run)
```

### 4.4 Fused attention with online softmax
Problem: normal softmax needs the maximum *before* it starts, so it must store all scores first (a T x T table per head).
Online softmax keeps three running values instead: max `m`, sum `s`, output `o`. Scores 1, 0, 2 with values 10, 20, 30:
```
score 1 (v 10):  m=1  s=1                      o=10
score 0 (v 20):  weight e^(0-1)=0.37           s=1.37                 o=10 + 0.37*20 = 17.4
score 2 (v 30):  new max! scale old by e^(1-2)=0.37:  s=1.37*0.37+1=1.50   o=17.4*0.37+30 = 36.4
answer = 36.4 / 1.50 = 24.2                    (normal softmax gives 24.2 too)
```
No table is needed, and two blocks can each do half of the keys and merge their (m, s, o). So work can spread over many blocks.

### 4.5 Fusion
Three kernels "write result -> read it, add bias -> read it, GELU" become one kernel that does all three before writing. Fewer launches (256 -> 160 per token) and fewer memory trips.

### 4.6 Sampling kernels
- **Radix select** (find the k-th largest without sorting): look at one digit at a time. 3rd largest of 47, 12, 88, 85, 43: tens digit 8 has two numbers (88, 85),
  so the 3rd is the best one starting with 4 -> compare the next digit -> **47**. Ours uses 8 rounds of 8 bits.
- **Prefix sum (scan):** running totals: `[3,1,7,0]` -> `[3,4,11,11]`. Used to find where the random number falls (2.5).

### 4.7 Loader: double buffering
Two buffers: while buffer A travels to the GPU, the disk fills buffer B, then swap. *Pinned* memory cannot be moved by Windows, so the GPU can copy it directly.

---
## 5. The optimization story (tell it like this in the viva)
| Step | What we saw | What we did | Generating, tok/s |
|---|---|---|---|
| Phase 5 | Works, but GEMV launches 3 blocks for 48 SMs | baseline (naive kernels) | ~200 |
| Phase 6 | Memory only ~35% used | split-K GEMV | ~319 |
| Phase 7 | Profiler: old P x V took 25% of the time with 12 blocks of 32 useful threads | fused attention | ~433 |
| Phase 7 | 256 launches per token | fused bias/GELU/residual | ~468 |
| Stretch | Memory is now the wall | store weights in FP16 (half the bytes) | ~711 |

(Phases 5-6 ran on an older GPU driver, where the Phase 6 setup gave 319; on the newer driver it gives 309. So compare roughly.)
**Lesson:** our guesses were wrong before profiling (we guessed ~170 launches; it was 256). *Measure first.*

**FP16 vs FP32.** FP32 = 32 bits, about 7 digits. FP16 = 16 bits, about 3 digits; near 20 the next number is 0.016 away. We *store* FP16 but *calculate* in FP32.
It picks PyTorch's top token at least 99.7% of the time, but **fails our strict 1e-2 per-layer limit**, so FP32 stays the default.

**Final comparison with PyTorch** (Phase 8, 128-token prompt, generating, tok/s; the table above used a 253-token prompt, so numbers differ slightly):

| | Small | Medium | Large | XL |
|---|---|---|---|---|
| PyTorch FP32 (SDPA) | 172 | 107 | 67 | 38 |
| Ours FP32 | 475 | 183 | 86 | 46 |
| Ours FP16 storage | 670 | 299 | 148 | 84 |

The lead shrinks with size: big models are limited by memory speed, which is the same for everyone; small ones by software overhead.

**What we do not win:** prompt processing. With 512-token prompts PyTorch is 1.4-1.6x faster than us in FP32 and 2.7-6.2x with its own FP16. Say it openly.

---
## 6. The CPU version and OpenMP
- **Cache blocking:** work on a small tile that fits in the CPU's cache before moving on (same idea as GPU tiles).
- **Vectorization (SIMD):** one AVX2 instruction handles 8 floats. Our first OpenMP build lost this inside parallel loops and was 4.8x slower on 1 thread; moving each task into its own function fixed it.
- **Fork/join:** `#pragma omp parallel for` wakes threads (fork), then waits for all (join). That costs time even with no work:
```
about 123 parallel loops per token x 15 us (6 threads)  = 1.8 ms
about 123 parallel loops per token x 56 us (28 threads) = 6.9 ms   <- more threads, slower decode
```
- Prefill still scales (~8x on 28 threads) because each loop has plenty of work, so the wake-up cost is small beside it. Decode peaks at 6-8 threads (~2.2x).

---
## 7. How we know it is correct
1. **Unit tests (294):** each GPU kernel against the simple CPU version.
2. **Layer by layer:** compare intermediate results with PyTorch on all 4 sizes. If layer 7 is wrong, we see it at layer 7, not at the end.
   (Fused kernels never create three of the results per block; those are checked with fusion switched off.)
3. **End to end:** greedy text equals Hugging Face's, token by token.

**Why not test for exact equality?** Computers round. In FP32, `(100000000 + 1) - 100000000 = 0` but `(100000000 - 100000000) + 1 = 1`. Same numbers, different order,
different answer. Parallel code adds in a different order, so we allow a small **tolerance**: `|ours - theirs| <= 0.001 + 0.001*|theirs| + 0.00001*largest`.

---
## 8. Measuring honestly
| Trap | What happened to us | Rule |
|---|---|---|
| Cold start | cuBLAS prefill 52.9 ms instead of 8.5 ms | warm up first |
| Cache cheating | weights fitted in L2: "1.2 TB/s" | make the test behave like real use |
| Moving target | the GPU driver changed between phases | re-measure the baseline in the same session |
| Wrong cores | PyTorch 5.3 ms on fast cores, 11.7 ms on slow ones | pin the program to the same cores |
| Cherry-picking | 44 of 93 noisy rows | rerun everything, not only bad rows; report median and spread |

---
## 9. Who owns what, and where
| Part | Owner | Files in `src/` | Be ready to explain |
|---|---|---|---|
| F1 loader, F2 tokenizer, F9 checks | Farhan | `loader/`, `tokenizer/` (also `verify/`, `tests/`) | 2.1, 4.7, 7 |
| F3 GEMM/GEMV, F5 attention, F6 generation | Saad | `kernels/matmul.cu`, `kernels/attention*.cu`, `engine/` | 2.4, 2.6, 4.2-4.5 |
| F4 LayerNorm etc., F7 sampling, F8 CPU | Shayan | `kernels/layernorm.cu`, `elementwise.cu`, `sampling.cu`, `cpu/` | 2.3, 2.5, 4.1, 4.6, 6 |

**Read code in this order:** `engine/gpu_model.cu` (`forward` = section 2.3 in code, `step` = one token) -> `elementwise.cu` (easiest kernels) -> `layernorm.cu` -> `matmul.cu` -> `attention.cu` -> `attention_fused.cu` (hardest).
**Reading a kernel:** (1) what does *one thread* compute? (2) how many threads/blocks are launched? (3) which memory does it read, and are neighbours reading neighbours? (4) where are the barriers, and why?

### Try it (only when no benchmark is running). Predict the result first!
```powershell
cd D:\PDC_PROJECT; . .\env.ps1
.\build\Release\bin\tokenize.exe "Hello world"                                              # ids and pieces
.\build\Release\bin\gpt2.exe --prompt "Once upon a time" --max-new 60 --temperature 0.8     # write text
.\build\Release\bin\gpt2.exe --prompt "Once upon a time" --greedy --profile                 # where the time goes
.\build\Release\bin\gpt2.exe --prompt "Once upon a time" --greedy --matmul naive --attention unfused    # Phase 5 kernels
.\build\Release\bin\gpt2.exe --prompt "Once upon a time" --greedy --dtype fp16              # half the bytes
.\build\Release\bin\test_kernels.exe                                                        # all kernel tests
```

---
## 10. Viva questions
1. *Why is decode memory-bound and prefill compute-bound?* Decode loads each weight and uses it once; prefill uses it once per prompt token.
2. *Why doesn't tiling help decode?* Tiling avoids re-reading the same numbers. With a single row nothing is read twice.
3. *Then what does help decode?* Keeping all 48 SMs busy (split-K) and moving fewer bytes (FP16).
4. *Why subtract the max in softmax?* To avoid overflow; the percentages do not change (2.4).
5. *What does the KV cache trade?* Memory (75 MB Small, 629 MB XL) for not recomputing the past.
6. *Why do more OpenMP threads slow decode down?* Fork/join cost grows with threads and is paid ~123 times per token.
7. *Why does FP16 speed up decode but not prefill?* It halves bytes, and only decode is limited by bytes.
8. *Why might CPU and GPU pick different random tokens with the same seed?* Scores differ by about 0.0001; with all 50,257 tokens allowed, that can tip the draw to a neighbour. With top-k 40 all 15 test runs matched.
9. *Speedup over one CPU thread?* About 14x (470 / 33). Much of it is memory speed: ~300 GB/s vs ~60 GB/s.
10. *What would you improve next?* The prefill GEMM, where cuBLAS and PyTorch beat us.

---
## 11. Glossary
| Word | Meaning |
|---|---|
| Argmax | position of the largest number |
| Bandwidth | bytes moved per second |
| cuBLAS | NVIDIA's own fast matrix library; we use it only to compare |
| Deterministic | same input gives exactly the same output every run |
| Dot product | multiply pairs and add: [1,2].[3,4] = 3 + 8 = 11 |
| Epilogue | the last step of a kernel (here: bias, GELU, residual) |
| FLOP, GFLOP/s | one floating-point operation; billions per second |
| FMA | one instruction doing a*b + c |
| Greedy | always choose the best-scoring token |
| Latency / throughput | time for one item / items per second |
| Logits | raw scores before softmax |
| Median, p90 | middle value; value that 90% of runs stay under |
| Profiler (Nsight) | tool that shows where time goes |
| Race condition | result depends on which thread is first; barriers or atomics prevent it |
| Speedup | old time / new time |
| Tensor | a vector, matrix or bigger table |
| Tied weights | the LM head reuses the embedding table |
