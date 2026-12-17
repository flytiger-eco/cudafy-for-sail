"""DeepGEMM compatibility with the PPU SDK's CUDA interface."""
import re

from general import convert_text


BACKENDS = 'third-party/deep_jit/include/deep_jit/backend'
HGGC_BACKEND = f'{BACKENDS}/hggc'
LINK_FLAGS = {'-lhggc': '-lcuda', '-lhggcrt1': '-lcudart', '-lhgrtc': '-lnvrtc'}


def convert_source(relative, original):
    # Translate SDK calls while preserving Sail's backend paths and C++ names.
    text = original.replace('deep_jit/backend/hggc/', 'deep_jit/backend/__dj_hggc__/')
    text = text.replace('deep_jit::HGGC', 'deep_jit::__DJ_HGGC__').replace('deep_jit::hggc', 'deep_jit::__dj_hggc__')
    if relative.startswith(HGGC_BACKEND + '/'):
        text = re.sub(r'\bhggc(?=::| \{)', '__dj_hggc__', text)
        text = re.sub(r'\bHGGC(?= \{|\()', '__DJ_HGGC__', text)
    text = convert_text(text).replace('__dj_hggc__', 'hggc').replace('__DJ_HGGC__', 'HGGC')
    # DeepJIT prepends the environment prefix at runtime.
    if relative.startswith('third-party/deep_jit/'):
        text = re.sub(r'\b(TEST_)?JIT_USE_HGRTC\b', r'\1JIT_USE_NVRTC', text)
    if relative in ('tests/test_deepjit.py', 'tests/test_jit_compile_keys.py', 'third-party/deep_jit/README.md'):
        text = re.sub(r'(?<![\w.-])-l(?:hggcrt1|hggc|hgrtc)(?![\w.-])',
                      lambda m: LINK_FLAGS[m.group()], text)
    if relative in (f'{HGGC_BACKEND}/kernel.hpp', f'{HGGC_BACKEND}/backend.hpp', f'{BACKENDS}/ppu/backend.hpp'):
        # SDK 2.3 returns 998 but its CUDA headers omit the PPU enum.
        # cudaErrorNotYetImplemented has value 31 and is a separate error.
        return text.replace(
            'status == hggcErrorNotImplemented',
            'static_cast<int>(status) == 998',
        )
    if relative != 'tests/test_jit_compile_keys.py':
        return text
    # cublasGetStatusString belongs to cuBLAS and is used by the host error path.
    if not re.search(r"""['"]-lcublas['"]""", text):
        text = re.sub(r"""(['"])-lcublasLt\1""", r"""\g<0>, \1-lcublas\1""", text, count=1)
    return text
