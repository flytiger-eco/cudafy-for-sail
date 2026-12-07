"""Offline regression tests for incremental SDK compatibility conversion."""

import ast
import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import general
from sdk_compat_map import SDK_COMPAT_MAP
from tools import generate_sdk_map as generator


def legacy_text(content):
    with mock.patch.object(general, '_apply_compat_map', side_effect=lambda text: text):
        return general.convert_text(content)


class CompatibilityMapTests(unittest.TestCase):
    def test_pair_inventory(self):
        keys = list(SDK_COMPAT_MAP)
        self.assertEqual(len(keys), 99)
        self.assertEqual(sum(k.startswith('__hg_') for k in keys), 76)
        self.assertEqual(sum(k.startswith('__hggc_mbarrier_') for k in keys), 10)
        self.assertEqual(sum(k.startswith('__hggc_pipeline_') for k in keys), 4)
        self.assertEqual(sum(k.endswith(('.h', '.hpp')) for k in keys), 7)
        self.assertEqual(sum(k.startswith('acrand_') for k in keys), 2)
        self.assertEqual(SDK_COMPAT_MAP['acrand_mtgp32_init_by_str'], 'mtgp32_init_by_str')
        self.assertEqual(SDK_COMPAT_MAP['acrand_mtgp32_params_fast_t'], 'mtgp32_params_fast_t')
        for source, target in SDK_COMPAT_MAP.items():
            with self.subTest(source=source):
                if source.startswith('__hg_'):
                    expected = source.replace('__hg_', '__', 1)
                    if source == '__hg_make_bfloat162':
                        expected = 'make_bfloat162'
                    self.assertEqual(target, expected)
                elif source.startswith('__hggc_'):
                    self.assertEqual(target, source.replace('__hggc_', '__', 1))
                elif source.endswith(('.h', '.hpp')):
                    self.assertEqual(target, source[len('hggc_'):])

    def test_all_pairs_and_stable_endpoints(self):
        self.assertFalse(set(SDK_COMPAT_MAP) & set(general.SDK_TOKEN_MAP))
        self.assertFalse(set(SDK_COMPAT_MAP) & set(general.SDK_TOKEN_MAP.values()))
        for source, target in SDK_COMPAT_MAP.items():
            with self.subTest(source=source):
                self.assertEqual(general._apply_compat_map(source), target)
                self.assertEqual(general.convert_text(source), target)
                self.assertEqual(legacy_text(target), target)
                self.assertEqual(general._apply_compat_map(target), target)
                self.assertEqual(general.convert_text(target), target)

    def test_legacy_map_regression(self):
        entries = list(general.SDK_TOKEN_MAP.items()) + general._PREFIX_OPEN
        source = '\n'.join(key for pair in entries for key in pair)
        self.assertEqual(general.convert_text(source), legacy_text(source))
        for source, target in (
            ('hggcMalloc hgModuleLoad acblasSgemmBatched', 'cudaMalloc cuModuleLoad cublasSgemmBatched'),
            ('lazy_hgModuleLoad DG_JIT_USE_HGRTC', 'lazy_cuModuleLoad DG_JIT_USE_NVRTC'),
            ('__hg_fp8_e4m3 __hg_cvt_float_to_fp8', '__nv_fp8_e4m3 __nv_cvt_float_to_fp8'),
            ('hggc_runtime.h hggc_bf16.h', 'cuda_runtime.h cuda_bf16.h'),
            ('__HGGCCC_VER_MAJOR__ __HGGCCC_VER_MINOR__ __HGGC_ARCH__',
             '__HGGCCC_VER_MAJOR__ __HGGCCC_VER_MINOR__ __HGGC_ARCH__'),
        ):
            with self.subTest(source=source):
                self.assertEqual(general.convert_text(source), target)

    def test_identifier_boundaries(self):
        for source, target in SDK_COMPAT_MAP.items():
            if not general._IS_IDENTIFIER.match(source):
                continue
            for pattern in ('x{}', '1{}', '\u03bb{}', 'lazy_{}', '{}_future', '{}2', '{}\u03bb'):
                text = pattern.format(source)
                with self.subTest(text=text):
                    self.assertEqual(general._apply_compat_map(text), SDK_COMPAT_MAP.get(text, text))
                    expected = SDK_COMPAT_MAP[text] if text in SDK_COMPAT_MAP else legacy_text(text)
                    self.assertEqual(general.convert_text(text), expected)
            for pattern in ('{}()', '&{}', '"{}"', '{};', '({})'):
                with self.subTest(source=source, pattern=pattern):
                    self.assertEqual(general._apply_compat_map(pattern.format(source)), pattern.format(target))

    def test_header_boundaries_and_paths(self):
        for source, target in SDK_COMPAT_MAP.items():
            if not source.endswith(('.h', '.hpp')):
                continue
            for pattern in (
                '{}', '#include <{}>\r\n', '#include "{}"',
                '"../include/{}"', "'C:\\include\\{}'", 'set(HEADERS {})',
                '"{};other.h"', '#define HEADER "{}"\n#include HEADER\n',
            ):
                with self.subTest(source=source, pattern=pattern):
                    self.assertEqual(general._apply_compat_map(pattern.format(source)), pattern.format(target))
                    self.assertEqual(general.convert_text(pattern.format(source)), pattern.format(target))
            for pattern in ('prefix{}', 'prefix-{}', '1{}', '{}.bak', '{}.extra', '{}+', '{}*', '{}/other.h'):
                text = pattern.format(source)
                with self.subTest(text=text):
                    self.assertEqual(general._apply_compat_map(text), text)
                    self.assertEqual(general.convert_text(text), legacy_text(text))
            self.assertEqual(general._convert_name(source), target)
        self.assertEqual(general.convert_text('hggc_vector_functions.hpp'), 'vector_functions.hpp')
        self.assertEqual(general._apply_compat_map('hggc_driver_types.hpp'), 'hggc_driver_types.hpp')

    def test_texture_headers_preserved_but_apis_converted(self):
        for key in generator.TEXTURE_KEYS:
            with self.subTest(key=key):
                self.assertNotIn(key, general.SDK_TOKEN_MAP)
                self.assertNotIn(key, SDK_COMPAT_MAP)
                self.assertEqual(general.convert_text(key), key)
                self.assertEqual(general.convert_text('#include <{}>'.format(key)), '#include <{}>'.format(key))
                self.assertEqual(general._convert_name(key), key)
        self.assertEqual(
            general.convert_text('hggcTextureObject_t hggcTextureAddressMode'),
            'cudaTextureObject_t cudaTextureAddressMode',
        )

    def test_rng_function_and_explicit_parameter_type(self):
        source = ('acrand_mtgp32_params_fast_t *params;\n'
                  'acrand_mtgp32_init_by_str(state, params, seed);\n')
        expected = ('mtgp32_params_fast_t *params;\n'
                    'mtgp32_init_by_str(state, params, seed);\n')
        self.assertEqual(general.convert_text(source), expected)
        self.assertEqual(general.convert_text(expected), expected)

    def test_protection_and_compile_chain_order(self):
        protected = '#pragma hggc __hg_float2bfloat16 hggcMalloc\r\n'
        protected += ' '.join(general._PROTECTED_STRINGS) + '\n'
        self.assertEqual(general.convert_text(protected), protected)
        original = 'hgcc -arch=ppu_15 -lpccl __hg_float2bfloat16 __hggc_pipeline_commit'
        with mock.patch.object(general, 'apply_compile_chain', wraps=general.apply_compile_chain) as compile_chain:
            converted = general.convert_text(original)
        compile_chain.assert_called_once_with(original)
        self.assertEqual(converted, 'nvcc -gencode=arch=compute_89,code=sm_89 -lnccl __float2bfloat16 __pipeline_commit')
        self.assertEqual(general.convert_text(converted), converted)

    def test_mixed_conditional_source_and_idempotence(self):
        source = (
            '#if __HGGCCC_VER_MAJOR__ > 2 || __HGGCCC_VER_MINOR__ >= 3\n'
            '#include <hggc_vector_functions.hpp>\n'
            'auto value = __hg_float2bfloat16(1.0f);\n'
            '#else\n'
            '#include <vector_functions.hpp>\n'
            'auto value = __float2bfloat16(1.0f);\n'
            '#endif\n'
            '#include <hggc_runtime.h>\n'
            'hggcTextureObject_t texture;\n'
            '__hggc_pipeline_commit();\n'
        )
        expected = source.replace('hggc_vector_functions.hpp', 'vector_functions.hpp')
        expected = expected.replace('__hg_float2bfloat16', '__float2bfloat16')
        expected = expected.replace('hggc_runtime.h', 'cuda_runtime.h')
        expected = expected.replace('hggcTextureObject_t', 'cudaTextureObject_t')
        expected = expected.replace('__hggc_pipeline_commit', '__pipeline_commit')
        self.assertEqual(general.convert_text(source), expected)
        self.assertEqual(general.convert_text(expected), expected)

    def test_directory_conversion_dry_run_and_repeat(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'build').mkdir()
            (root / 'excluded').mkdir()
            header = root / 'hggc_vector_functions.hpp'
            header.write_text('__hg_float2bfloat16\n')
            main = root / 'main.cu'
            main.write_bytes(b'#include <hggc_vector_functions.hpp>\r\n__hggc_pipeline_commit();\r\n// \xff\r\n')
            (root / 'config.py').write_text('name = "__hg_float2bfloat16"\n')
            (root / 'hggc_texture_types.hpp').write_text('// texture header\n')
            for path in (root / 'build' / 'skip.cu', root / 'excluded' / 'skip.cu', root / 'skip.json'):
                path.write_text('hggcMalloc __hg_float2bfloat16\n')
            before = {path: path.read_bytes() for path in root.rglob('*') if path.is_file()}
            with contextlib.redirect_stdout(io.StringIO()):
                result = general.convert_path(directory, dry_run=True, exclude=('excluded',))
            self.assertEqual(result[:3], (4, 3, 1))
            self.assertEqual(before, {path: path.read_bytes() for path in root.rglob('*') if path.is_file()})
            self.assertEqual(general.convert_path(directory, exclude=('excluded',))[:3], (4, 3, 1))
            self.assertFalse(header.exists())
            self.assertEqual((root / 'vector_functions.hpp').read_text(), '__float2bfloat16\n')
            self.assertEqual(main.read_bytes(), b'#include <vector_functions.hpp>\r\n__pipeline_commit();\r\n// \xff\r\n')
            self.assertEqual((root / 'config.py').read_text(), 'name = "__float2bfloat16"\n')
            for path in (root / 'build' / 'skip.cu', root / 'excluded' / 'skip.cu', root / 'skip.json', root / 'hggc_texture_types.hpp'):
                self.assertEqual(path.read_bytes(), before[path])
            self.assertEqual(general.convert_path(directory, exclude=('excluded',))[:3], (4, 0, 0))

    def test_repository_adapters_use_incremental_rules(self):
        import deepep
        import moonep
        source = '__hg_float2bfloat16 __hggc_pipeline_commit'
        expected = '__float2bfloat16 __pipeline_commit'
        for converter in (deepep.convert_source, moonep.convert_source):
            with self.subTest(converter=converter.__module__):
                self.assertEqual(converter('csrc/probe.cu', source), expected)

    def test_single_file_conversion_does_not_rename(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'hggc_vector_functions.h'
            path.write_text('__hg_float2bfloat16\n')
            self.assertEqual(general.convert_path(str(path))[:3], (1, 1, 0))
            self.assertTrue(path.exists())
            self.assertEqual(path.read_text(), '__float2bfloat16\n')

    def test_rename_collision_dry_run_leaves_files_untouched(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'hggc_vector_functions.h').write_text('__hg_float2bfloat16\n')
            (root / 'vector_functions.h').write_text('// existing\n')
            before = {path: path.read_bytes() for path in root.iterdir()}
            with self.assertRaises(FileExistsError):
                general.convert_path(directory, dry_run=True)
            self.assertEqual(before, {path: path.read_bytes() for path in root.iterdir()})

    def test_offline_cli_from_another_working_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'source.cu'
            path.write_text('__hg_float2bfloat16\n')
            result = subprocess.run(
                [sys.executable, '-B', str(ROOT / 'cudafy.py'), 'general', str(path), '--dry-run'],
                cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(path.read_text(), '__hg_float2bfloat16\n')
            for _ in range(2):
                result = subprocess.run(
                    [sys.executable, '-B', str(ROOT / 'cudafy.py'), 'general', str(path)],
                    cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(path.read_text(), '__float2bfloat16\n')


class GeneratorOwnershipTests(unittest.TestCase):
    def test_generator_import_from_another_working_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, '-B', '-c', 'import runpy, sys; runpy.run_path(sys.argv[1])', generator.__file__],
                cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_exact_reserved_keys_only(self):
        for key in set(SDK_COMPAT_MAP) | generator.TEXTURE_KEYS:
            self.assertTrue(generator._reserved_mapping_key(key), key)
        for key in ('hggcTextureObject_t', 'hggcTextureAddressMode', '__hg_', 'acrand', 'hggc_runtime.h'):
            self.assertFalse(generator._reserved_mapping_key(key), key)

    def test_synthetic_generation_filters_every_merge_route(self):
        reserved = set(SDK_COMPAT_MAP) | generator.TEXTURE_KEYS
        pairs = [(key, generator.substitute(key)) for key in sorted(reserved)]
        routes = (None, 'HISTORICAL_TOKENS', 'DIAGNOSTIC_TEXT', 'SDK_DIRECTORY_SEED',
                  'SAILIFY_TOKENS', 'COMPILER_MACROS', 'CURATED_PREFIX_OPEN')
        for route in routes:
            with self.subTest(route=route), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                ppu = root / 'ppu'
                cuda = root / 'cuda'
                ppu.mkdir()
                cuda.mkdir()
                (ppu / 'native.h').write_text('hggcMalloc\n' + '\n'.join(sorted(reserved)))
                (cuda / 'compat.h').write_text('cudaMalloc\n' + '\n'.join(value for _, value in pairs))
                for key, target in pairs:
                    if key.endswith(('.h', '.hpp')):
                        (ppu / key).write_text('// native\n')
                        (cuda / target).write_text('// compat\n')
                settings = {
                    'PPU_INCLUDE_DIRS': [str(ppu)], 'CUDA_INCLUDE_DIR': str(cuda),
                    'MAP_OUT': root / 'generated.py', 'REPORT_OUT': root / 'report.txt',
                    'HISTORICAL_TOKENS': [], 'DIAGNOSTIC_TEXT': [], 'SDK_DIRECTORY_SEED': [],
                    'SAILIFY_TOKENS': [], 'COMPILER_MACROS': [], 'CURATED_PREFIX_OPEN': [],
                }
                if route is not None:
                    settings[route] = pairs
                if route == 'CURATED_PREFIX_OPEN':
                    settings[route] += [('__hg_', '__nv_'), ('acrand', 'curand')]
                with mock.patch.multiple(generator, **settings), contextlib.redirect_stdout(io.StringIO()):
                    with mock.patch.object(generator, 'substitute', wraps=generator.substitute) as substitute:
                        self.assertEqual(generator.main(), 0)
                self.assertFalse(reserved & {call[0][0] for call in substitute.call_args_list})
                tree = ast.parse((root / 'generated.py').read_text())
                mappings = [ast.literal_eval(node.value) for node in tree.body
                            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict)]
                emitted = {}
                for mapping in mappings:
                    emitted.update(mapping)
                self.assertFalse(reserved & set(emitted))
                self.assertEqual(emitted['hggcMalloc'], 'cudaMalloc')
                report = (root / 'report.txt').read_text()
                for key in reserved:
                    self.assertNotIn(repr(key) + ' ->', report)
                if route == 'CURATED_PREFIX_OPEN':
                    self.assertEqual(emitted['__hg_'], '__nv_')
                    self.assertEqual(emitted['acrand'], 'curand')


if __name__ == '__main__':
    unittest.main()
