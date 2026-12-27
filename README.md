# **Naive GPT-2 Implementation in C**

GPT-2 (124M) inference in one plain C file, with nothing but the C standard library and `libm`. It
reads the original weights from Hugging Face, runs the transformer on a prompt and picks the most
likely next token, 128 times.

The goal is to understand the architecture at the level of loops and memory. It is deliberately
naive: nothing is optimized, so each step can be read.

It is heavily inspired by the video [GPT-2 from Scratch in C](https://youtu.be/d1LNUvkRMEg) by
**Raff K**, which I highly recommend.

---

## **How to Run**

You need `gcc`, about 2.7 GiB of free memory and the weights.

1. Download [`model.safetensors`](https://huggingface.co/gpt2/resolve/main/model.safetensors)
   (548 MB) into this directory.

2. Compile and generate text. The prompt is the first 64 tokens of Tiny Shakespeare:

   ```bash
   gcc -std=c11 -O2 -DVALIDATE_PERFORMANCE=0 gpt.c -o gpt -lm
   ./gpt
   ```

   This is slow: on a laptop, the 128 tokens took more than 150 seconds.

### The other two builds

- **Check mode.** Without `-DVALIDATE_PERFORMANCE=0`, the program runs one pass and compares the sum
  of every layer with a stored value, then prints how long each part took. The sums must match
  exactly, so another compiler or `-O` level may fail the check through rounding alone.

  ```bash
  gcc -std=c11 gpt.c -o gpt -lm
  ```

- **`timed.c`** is the same program with more timers. It generates text and prints the time of each
  step.

### The data files

`data` and `enc` are already in the repository. To make them again, save
[Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)
as `input.txt`, then:

```bash
pip install tiktoken
python make_data.py
```

- `data`: the token ids of the text, 16 bits each.
- `enc`: for every token its offset and size (32 bits each), then the bytes of all tokens.

---

## **How it works**

```mermaid
flowchart LR
    D[data: token ids] --> E[Token + position embedding]
    W[model.safetensors] --> E
    E --> B["12 blocks: norm, attention, norm, MLP"]
    B --> N[Final norm]
    N --> U[Multiply by the token embedding]
    U --> A[Take the largest value]
    A -->|append| E
    A --> T[enc: token id to text]
```

All memory is one block, allocated at the start. The safetensors header is searched for each tensor
name, and the weights are used in place without copying.

---

## **Limits**

- No KV cache: every new token recomputes the whole sequence.
- Greedy choice only, batch size 1, GPT-2 124M only. File sizes are fixed in the code.
- The prompt is always the start of `data`. There is no tokenizer in C.
- **This is not training.** The backward pass covers only the output layer and the embeddings, not
  the 12 blocks, and there is no optimizer.
- One thread, no SIMD code, no GPU.

## **Future Work**

Replace the slowest parts with CUDA kernels one at a time, starting with matrix multiplication, and
measure each step. None of this has been done yet.

---

### **License**

MIT
