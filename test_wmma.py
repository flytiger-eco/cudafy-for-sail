import unittest

from general import convert_text


class WmmaConversionTests(unittest.TestCase):
    def test_converts_bfloat16_fragment_and_mma_calls_together(self):
        source = '''#include <hggc_mma.h>
using BF = __ppu_bfloat16;
using B = awmma::fragment<awmma::matrix_b, 8, 32, 16, BF, awmma::col_major>;
using C = awmma::fragment<awmma::accumulator, 8, 32, 16, float>;
__device__ void project(B& b, C& c, const BF* in, float* out) {
    awmma::load_matrix_sync(b, in, 16);
    awmma::fill_fragment(c, 0.f);
    b.x[0] = BF(1.f);
    awmma::mma_sync(c, a, b, c);
    awmma::store_matrix_sync(out, c, 32, awmma::mem_row_major);
}
'''
        expected = '''#include <mma.h>
using BF = __nv_bfloat16;
using B = nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 8, 32, 16, BF, nvcuda::wmma::col_major>;
using C = nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 8, 32, 16, float>;
__device__ void project(B& b, C& c, const BF* in, float* out) {
    nvcuda::wmma::load_matrix_sync(b, in, 16);
    nvcuda::wmma::fill_fragment(c, 0.f);
    b.x[0] = BF(1.f);
    nvcuda::wmma::mma_sync(c, a, b, c);
    nvcuda::wmma::store_matrix_sync(out, c, 32, nvcuda::wmma::mem_row_major);
}
'''
        converted = convert_text(source)
        self.assertEqual(converted, expected)
        self.assertEqual(convert_text(converted), expected)

    def test_converts_globally_qualified_names_with_token_spacing(self):
        self.assertEqual(
            convert_text('using A = ::awmma /* layout */ :: row_major;'),
            'using A = ::nvcuda::wmma /* layout */ :: row_major;',
        )

    def test_converts_global_fragment_after_declaration_modifiers(self):
        fragment = '::awmma::fragment<awmma::matrix_b, 16, 16, 16, BF, awmma::col_major>'
        expected = ('::nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, BF, '
                    'nvcuda::wmma::col_major>')
        for specifier, declarator in (
            ('alignas(16)', 'b;'),
            ('alignas((16))', 'b;'),
            ('__device__', 'b;'),
            ('__device__ __host__', 'make_fragment();'),
            ('[[maybe_unused]]', 'b;'),
            ('[[gnu::aligned(16)]]', 'b;'),
            ('__attribute__((aligned(16)))', 'b;'),
        ):
            with self.subTest(specifier=specifier):
                self.assertEqual(
                    convert_text(f'{specifier} {fragment} {declarator}'),
                    f'{specifier} {expected} {declarator}',
                )

    def test_converts_global_sail_reference_after_alignment_specifier(self):
        self.assertEqual(
            convert_text('alignas(16) ::sail::cub::BlockReduce<int, 32> reduction;'),
            'alignas(16) ::cub::BlockReduce<int, 32> reduction;',
        )

    def test_leaves_extensions_other_namespaces_and_non_code_unchanged(self):
        source = '''using Options = awmma::matrix_load_params;
using Tile = other:: /* namespace */ awmma::fragment;
using Deduced = decltype(owner)::awmma::fragment;
using Templated = Traits<T>::awmma::fragment;
using Alias = my_awmma::fragment;
const char* label = "awmma::fragment";
// awmma::mma_sync
'''
        self.assertEqual(convert_text(source), source)


if __name__ == '__main__':
    unittest.main()
