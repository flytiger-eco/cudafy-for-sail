# cudafy-for-sail

A toolkit for converting PPU original HGGC-based repositories to
CUDA-compatible source trees.

## How it works

All supported repositories use the shared conversion engine:

1. **The general rules** (repository root)
   - `sdk_map.py` -- the full PPU -> CUDA naming map, generated from the
     PPU SDK header trees by `tools/generate_sdk_map.py`. Categories 1-5 are
     pairs confirmed against the SDK trees (directories, header files,
     functions, types, macros); categories 6-10 are pairs required by the
     conversion but not derivable from them (compiler-predefined macros,
     build artifact names, diagnostic text, repo-local identifiers such as
     `DG_JIT_USE_HGRTC`, SAILify platform naming); categories 11-12 are
     prefix-open maps.
   - `compile_chain.py` -- the shared compile-chain translation: `hgcc` ->
     `nvcc`, `-arch=ppu_10` -> `-gencode=arch=compute_80a,code=sm_80a`,
     `-arch=ppu_15` -> `-gencode=arch=compute_89,code=sm_89`
     (both flags are preserved when requested), `hgbin` -> `cubin`, removal of
     PPU-only `-D` defines.
   - `general.py` (the conversion engine) -- applies the above, renames
     files and directories whose names the map converts (so rewritten
     includes keep resolving), and preserves `#pragma hggc ...` lines and PPU-toolchain option values
     (e.g. `-no-hggc-embed-bc`) verbatim: the CUDA-compatible nvcc still
     honors them under their original spelling.

2. **Repository coverage** -- repository commands use the general rules
   plus any source adaptations listed below:

   | Repository | Residual rules |
   |---|---|
   | `actlize` (0.5.0 / 0.8.0 / 1.0.0) | none -- fully covered by the general rules |
   | `flash-attention` (2.7.2 / 2.7.4 / 2.8.2) | none -- fully covered by the general rules |
   | `xformers` (0.0.27) | none -- the `COMPATIBLE_ARCH` / `__COMPATIBLECC_VER_*` SAILify platform naming lives in the general map (`NON_SDK_SAILIFY_MAP`) |
   | `flashmla` | none -- fully covered by the general rules |
   | `deepgemm` | `deepgemm.py` preserves the SDK loader fallback for status 998 and links the compile-key test with cuBLAS |
   | `deepep` | `deepep.py` -- file-scoped setup.py, SDK lookup, JIT and FP4 adaptations |
   | `moonep` | `moonep.py` -- ltOki/PCCL native interfaces and JIT version checks |

   Repository-specific commands retain their historical CLI shape.

## Unsupported header references

Texture header names are not stable across SDK versions:

| SDK version | Original names | SDK names |
|---|---|---|
| 2.2 | `texture_types.h`, `cuda_texture_types.h` | `texture_types.h`, `hggc_texture_types.h` |
| 2.3 | `texture_types.h`, `cuda_texture_types.h` | `hggc_texture_types.h`, `hggc_texture_types.hpp` |

Because no single automatic rule can be correct for both versions,
references to these headers are **not supported**: the corresponding
entries in `sdk_map.py` are commented out and such includes are left
unconverted. Do not reference these headers in sources meant for
conversion. Texture APIs and types (e.g. `hggcTextureObject_t`) are still
converted normally.

## Usage

Use `general` for the shared rules only. Repository-specific commands apply
any additional rules listed above.

Run from the repository root:

```bash
python3 cudafy.py --help
```

### General mode (any tree)

```bash
python3 cudafy.py general <path> [--dry-run] [--verbose] \
    [--exclude <relative-path>]
```

Converts any path with the general rules only (SDK map + compile chain).
The general engine is also expected to work with other PPU libraries.
Bundled actlize copies under the path are converted together with the tree,
so no separate actlize step is needed.

`--exclude` skips a relative file or directory, including renames, and can be repeated.

Any command whose repository name is not recognized falls back to this mode:
`python3 cudafy.py <unknown-repo> <path>` is executed as
`python3 cudafy.py general <path>`.

### ACTLIZE

```bash
python3 cudafy.py actlize [--version=1.0.0] /path/to/actlize/include
```

The include directory's `tools/util/include` sibling is converted as well.
`--version` is informational only: the general rules are version-independent.

### Flash-Attention

```bash
python3 cudafy.py flash-attention --version=2.8.2 /path/to/flash-attention
```

Supported versions: `2.7.2`, `2.7.4`, `2.8.2` (informational only). FA2 and
FA3 (`hopper/`) are converted in one run.

### xFormers

```bash
python3 cudafy.py xformers --version=0.0.27 /path/to/xformers
```

`--version` is informational only: the general rules are version-independent.

### DeepGEMM / FlashMLA

```bash
python3 cudafy.py deepgemm /path/to/DeepGEMM
python3 cudafy.py flashmla /path/to/FlashMLA
```

FlashMLA uses the general rules. DeepGEMM keeps the DeepJIT hggc
backend directory and namespace intact while converting SDK calls. Only DeepGEMM mode converts the DeepJIT
environment key and test link flags. It preserves the module loader
fallback for PPU status 998 and links the compile-key test extension with
cuBLAS for `cublasGetStatusString`.

### DeepEP

```bash
python3 cudafy.py deepep /path/to/DeepEP
```

Applies the general rules and DeepEP adaptations to their designated source files.

### MoonEP

```bash
python3 cudafy.py moonep /path/to/MoonEP
```

Applies the general rules and MoonEP adaptations, including PCCL-to-NCCL
conversion. The converted build, JIT and ltOki device linking use `nvcc`.
The `hgcc` version check for ltOki availability and `hgobjdump` ISA dumps are
retained.

### Regenerating the SDK map

After a PPU SDK update, regenerate `sdk_map.py` inside an environment that
provides the SDK:

```bash
python3 tools/generate_sdk_map.py
```

`unmapped_sdk_tokens.txt` lists the tokens for which no CUDA-side
counterpart was found; they are kept for future reference only and are not
part of the applied map.

Check the generated map against the SDK trees (SDK categories only: each
key must be findable in the PPU SDK headers, each value in the CUDA SDK
headers; NON_SDK categories come from the generator's frozen curated
constants and are exempt):

```bash
python3 tools/audit_sdk_map.py
```
