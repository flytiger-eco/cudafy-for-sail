"""Run from the cudafy root with python -m unittest discover -s tests."""
from pathlib import Path
import tempfile
import unittest

from deepgemm import HGGC_BACKEND, convert_source
from general import convert_path, convert_text


class DeepGemmConversion(unittest.TestCase):
    def test_scope_and_link_flags(self):
        key = '"JIT_USE_HGRTC" "MY_JIT_USE_HGRTC"'
        self.assertEqual(convert_source(HGGC_BACKEND + '/options.hpp', key),
                         '"JIT_USE_NVRTC" "MY_JIT_USE_HGRTC"')
        flags = "'-lhggc', '-lhggcrt1', '-lhgrtc', '-lacblasLt', '-lhggcxx', '-lhggcrt10'"
        self.assertEqual(convert_source('other.py', flags), convert_text(flags))
        self.assertEqual(convert_text(key), key)
        self.assertIn('-lhggcxx', convert_text(flags))
        path = 'tests/test_jit_compile_keys.py'
        converted = convert_source(path, flags)
        for flag in ('-lcuda', '-lcudart', '-lnvrtc', '-lcublasLt', '-lcublas', '-lhggcxx', '-lhggcrt10'):
            self.assertIn(repr(flag), converted)
        self.assertEqual(convert_source(path, converted), converted)

    def test_loader_fallback(self):
        original = 'status == hggcErrorNotImplemented'
        for path in (HGGC_BACKEND + '/kernel.hpp', 'third-party/deep_jit/include/deep_jit/backend/ppu/backend.hpp'):
            self.assertEqual(convert_source(path, original), 'static_cast<int>(status) == 998')
        self.assertEqual(convert_source('other.hpp', original), convert_text(original))

    def test_unqualified_hggc_type(self):
        path = HGGC_BACKEND + '/backend.hpp'
        declarations = ('struct HGGC;\n'
                        'struct HGGC { static HGGC* instance(); };\n'
                        'void use(const HGGC& backend);\n')
        source = declarations + 'int version = HGGC_VERSION;'
        converted = convert_source(path, source)
        self.assertEqual(converted, declarations + 'int version = CUDA_VERSION;')
        self.assertEqual(convert_source(path, converted), converted)
        self.assertEqual(convert_source('other.hpp', source), convert_text(source))

    def test_backend_name_and_idempotence(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            p = root / HGGC_BACKEND / 'device.hpp'
            p.parent.mkdir(parents=True)
            p.write_text('namespace deep_jit::hggc { hggcStream_t s; }\n')
            q = root / 'jit.hpp'
            q.write_text('#include <deep_jit/backend/hggc/device.hpp>\nusing B = deep_jit::HGGC;\n')
            opts = dict(file_converter=convert_source, preserve_names=(HGGC_BACKEND,))
            convert_path(folder, dry_run=True, **opts)
            self.assertIn('hggcStream_t', p.read_text())
            convert_path(folder, **opts)
            self.assertIn('namespace deep_jit::hggc { cudaStream_t s;', p.read_text())
            self.assertIn('deep_jit/backend/hggc/device.hpp', q.read_text())
            self.assertIn('deep_jit::HGGC', q.read_text())
            self.assertEqual(convert_path(folder, **opts)[1:3], (0, 0))
