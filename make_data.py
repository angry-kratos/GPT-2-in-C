"""Writes `data` and `enc`, the two input files of gpt.c. Needs input.txt (Tiny Shakespeare)."""

import struct

import tiktoken

encoding = tiktoken.get_encoding("gpt2")

# data: the token ids, two bytes each.
with open("input.txt", encoding="utf-8", newline="") as f:
    tokens = encoding.encode(f.read())
with open("data", "wb") as f:
    f.write(struct.pack(f"<{len(tokens)}H", *tokens))

# enc: one (offset, size) pair of 32-bit numbers per token, then the bytes of all tokens.
pieces = [encoding.decode_single_token_bytes(i) for i in range(encoding.n_vocab)]
with open("enc", "wb") as f:
    offset = 0
    for piece in pieces:
        f.write(struct.pack("<II", offset, len(piece)))
        offset += len(piece)
    f.write(b"".join(pieces))
