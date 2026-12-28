"""General conversion engine: full SDK map + compile-chain rules.

convert_path() walks a target tree and rewrites every text source file with
five passes:

  1. compile chain (compile_chain.py) -- compiler driver rename, arch flags,
     PPU-only defines; runs first so its drop rules see the original flag text;
  2. SDK 2v3 and WMMA rules -- SDK identifiers, headers and namespace references;
  3. string keys -- map entries that are not plain identifiers (diagnostic
     phrases, header names, include-path fragments, sonames);
  4. identifiers -- exact token lookup plus an underscore-boundary suffix
     lookup (lazy_hgModuleLoad, DG_JIT_USE_HGRTC, ...);
  5. prefix-open keys -- entries that deliberately match camelCase
     continuations (acblasSgemmBatched, __HGGC_STD_*).

`#pragma hggc` lines and PPU-toolchain option values are stashed away first
and restored verbatim: the compatible compiler driver still honors them under
their original spelling. All passes are idempotent.

After the content pass, files and directories whose names the map converts
are renamed so rewritten includes keep resolving.
"""

import os
import re

from compile_chain import apply_compile_chain
from sdk_2v3_map import SDK_2V3_MAP
from sdk_map import (
    NON_SDK_ARTIFACT_MAP,
    NON_SDK_COMPILER_MACROS,
    NON_SDK_PREFIX_OPEN,
    NON_SDK_SAILIFY_MAP,
    NON_SDK_TEXT_MAP,
    NON_SDK_TOKEN_MAP,
    SDK_DIRECTORY_MAP,
    SDK_FUNCTION_MAP,
    SDK_HEADER_MAP,
    SDK_MACRO_MAP,
    SDK_PREFIX_OPEN,
    SDK_TYPE_MAP,
)

# Combined exact-token lookup: every categorized map merged. The categories
# exist for readability in sdk_map.py; conversion semantics are identical.
SDK_TOKEN_MAP = {}
for _map in (SDK_DIRECTORY_MAP, SDK_HEADER_MAP, SDK_FUNCTION_MAP,
             SDK_TYPE_MAP, SDK_MACRO_MAP, NON_SDK_COMPILER_MACROS,
             NON_SDK_ARTIFACT_MAP, NON_SDK_TEXT_MAP, NON_SDK_TOKEN_MAP,
             NON_SDK_SAILIFY_MAP):
    SDK_TOKEN_MAP.update(_map)

# ---------------------------------------------------------------------------
# Pass construction (done once at import time)
# ---------------------------------------------------------------------------

_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_IS_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_PCCL_HELPER_RE = re.compile(r'\s*::\s*(?:utility|gin\s*::\s*internal)\b')
_SAIL_TOKEN_SPACE = r'(?:\s|\\\r?\n|/\*[\s\S]*?\*/|//[^\n]*(?:\n|$))*'
_SAIL_LIBRARY_ALIAS_RE = re.compile(
    r'\bnamespace\b{gap}(?P<library>cub|thrust|cooperative_groups)\b{gap}={gap}'
    r'(?:::{gap})?sail\b{gap}::{gap}(?P=library)\b{gap};'.format(gap=_SAIL_TOKEN_SPACE)
)
_SAIL_LIBRARY_INCLUDE_RE = re.compile(
    r'(?<![\w.-])sail/(?:(?:cub|thrust|cooperative_groups)/|'
    r'cooperative_groups\.h(?![\w.-]))'
)
_SAIL_LIBRARY_NAMESPACE_RE = re.compile(
    r'\bsail\b{gap}::{gap}(?P<library>cub|thrust|cooperative_groups)\b'.format(gap=_SAIL_TOKEN_SPACE)
)
_SAIL_QUALIFIER_RE = re.compile(
    r'(?P<name>\b[A-Za-z_]\w*|[>\]\)]){gap}::{gap}$'.format(gap=_SAIL_TOKEN_SPACE)
)
_SAIL_LITERAL_OR_COMMENT_RE = re.compile(
    r'R"(?P<delimiter>[^()\s\\]{0,16})\([\s\S]*?\)(?P=delimiter)"|'
    r'"(?:\\[\s\S]|[^"\\])*"|'
    r"(?<!\w)(?:u8|[uUL])?'(?:\\[\s\S]|[^'\\])*'|"
    r'(?P<comment>//[^\r\n]*|/\*[\s\S]*?\*/)'
)
_CUDA_WMMA_MEMBERS = (
    'fragment', 'matrix_a', 'matrix_b', 'accumulator', 'row_major', 'col_major',
    'mem_row_major', 'mem_col_major', 'layout_t', 'fill_fragment',
    'load_matrix_sync', 'mma_sync', 'store_matrix_sync',
)
_AWMMA_REFERENCE_RE = re.compile(
    _SAIL_LITERAL_OR_COMMENT_RE.pattern
    + r'|\bawmma\b(?P<awmma_suffix>{gap}::{gap}(?:{members})\b)'.format(
        gap=_SAIL_TOKEN_SPACE, members='|'.join(map(re.escape, _CUDA_WMMA_MEMBERS)),
    )
)
_SAIL_SCOPE_TOKEN_RE = re.compile(
    r'(?P<linkage>\bextern\b' + _SAIL_TOKEN_SPACE + r'"C(?:\+\+)?"' + _SAIL_TOKEN_SPACE + r'\{)|'
    + _SAIL_LITERAL_OR_COMMENT_RE.pattern
    + r'|(?P<directive>(?m:^[ \t]*\#(?:\\\r?\n|[^\r\n])*))|[{}]'
)
_SAIL_DEFINE_RE = re.compile(
    r'[ \t]*#[ \t]*define[ \t]+[A-Za-z_]\w*(?:\([^\r\n)]*\))?[ \t]*'
)
_SAIL_CONDITIONAL_RE = re.compile(r'[ \t]*#[ \t]*(if|ifdef|ifndef|elif|else|endif)\b')
_SAIL_CPP_TOKEN_RE = re.compile(
    _SAIL_LITERAL_OR_COMMENT_RE.pattern + r'|[A-Za-z_]\w*|\d+\w*|::|->|<=|>=|<<|>>|[^\s]'
)
_SAIL_GLOBAL_KEYWORDS = {
    'return', 'co_return', 'throw', 'typename', 'using', 'namespace', 'new', 'delete', 'case',
    'operator', 'sizeof',
    'const', 'volatile', 'typedef', 'static', 'extern', 'inline', 'constexpr',
    'consteval', 'constinit', 'thread_local', 'class', 'struct', 'enum', 'union',
    'friend', 'public', 'protected', 'private', 'virtual', 'explicit', 'mutable',
    '__host__', '__device__', '__global__', '__shared__', '__constant__', '__managed__',
    '__forceinline__', '__noinline__',
}

_SDK_2V3_TOKEN_KEYS = sorted(
    (k for k in SDK_2V3_MAP if _IS_IDENTIFIER.match(k)), key=len, reverse=True
)
_SDK_2V3_HEADER_KEYS = sorted(
    (k for k in SDK_2V3_MAP if not _IS_IDENTIFIER.match(k)), key=len, reverse=True
)
_SDK_2V3_PATTERN = re.compile(
    r"(?<!\w)(?:%s)(?!\w)|"
    r"(?<![^\s/\\\"'<>(){}\[\],;=:])(?:%s)(?![^\s\"'<>(){}\[\],;=:])"
    % ("|".join(re.escape(k) for k in _SDK_2V3_TOKEN_KEYS),
       "|".join(re.escape(k) for k in _SDK_2V3_HEADER_KEYS))
)

# Entries whose key is not a plain identifier.
_STRING_KEYS = {
    k: v for k, v in SDK_TOKEN_MAP.items() if not _IS_IDENTIFIER.match(k)
}
_STRING_PATTERN = re.compile(
    "|".join(re.escape(k) for k in sorted(_STRING_KEYS, key=len, reverse=True))
)

# Prefix-open entries: map keys ending with '_' plus the curated camelCase
# prefixes from the generated map data.
_PREFIX_OPEN = sorted(
    ((k, v) for k, v in SDK_TOKEN_MAP.items() if k.endswith("_")),
    key=lambda kv: -len(kv[0]),
)
_PREFIX_OPEN += sorted(
    list(SDK_PREFIX_OPEN.items()) + list(NON_SDK_PREFIX_OPEN.items()),
    key=lambda kv: -len(kv[0]),
)

# `#pragma hggc ...` lines stay EXACTLY as they are: the cuda-compat nvcc
# still honors the hggc pragma namespace, so rewriting the namespace would
# silently drop the pragma's effect (e.g. FA3's `#pragma hggc
# mmatiestrictly`). The marker is digits + NUL only, which no pass touches.
_PRAGMA_LINE_RE = re.compile(r"(?m)^\s*#\s*pragma\s+hggc\b[^\n]*$")

# Toolchain option values, archive names and environment variables that keep
# their spelling. The PPU-side nvcc wrapper recognizes '-no-hggc-embed-bc',
# not '-no-cuda-embed-bc'.
_PROTECTED_STRINGS = [
    "--no-hggc-embed-bc",
    "-no-hggc-embed-bc",
    "sailSHMEM_hggcrt",
    "DEEPEP_DISABLE_HGTX",
]

_PCCL_INSTALL_RE = re.compile(
    r"(?:(?<=-I)|(?<=-L)|(?<![\w./-]))/usr/local/pccl/"
    r"(?:include(?=$|[^\w.-])|lib(?=/libnccl\.so(?:$|[^\w-])))"
)


def _protect_pragma_lines(content: str):
    stash = []

    def _repl(match):
        stash.append(match.group(0))
        return "\x00%d\x00" % (len(stash) - 1)

    return _PRAGMA_LINE_RE.sub(_repl, content), stash


def _restore_pragma_lines(content: str, stash) -> str:
    for idx, line in enumerate(stash):
        content = content.replace("\x00%d\x00" % idx, line)
    return content


def _protect_strings(content: str):
    stash = []
    for s in _PROTECTED_STRINGS:
        while s in content:
            content = content.replace(s, "\x01%d\x01" % len(stash), 1)
            stash.append(s)
    return content, stash


def _restore_strings(content: str, stash) -> str:
    for idx, s in enumerate(stash):
        content = content.replace("\x01%d\x01" % idx, s)
    return content


def _has_namespace_qualifier(content: str, pos: int) -> bool:
    while pos and content[pos - 1].isspace():
        pos -= 1
    if content[max(0, pos - 2):pos] != '::':
        return False
    pos -= 2
    while pos and content[pos - 1].isspace():
        pos -= 1
    end = pos
    while pos and (content[pos - 1].isalnum() or content[pos - 1] == '_'):
        pos -= 1
    # These keywords can precede a globally qualified reference, e.g. return ::pccl::utility.
    if pos < end:
        return content[pos:end] not in {'return', 'co_return', 'throw', 'typename', 'using', 'new', 'delete'}
    return bool(pos and content[pos - 1] in '>])')


def _identifier_sub(match):
    token = match.group(0)
    if (token == 'pccl'
            and _PCCL_HELPER_RE.match(match.string, match.end())
            and not _has_namespace_qualifier(match.string, match.start())):
        return 'nccl'
    # PCCL extensions (pcclx/PCCLX) keep their names in the NCCL wrapper.
    if token.startswith('pccl') and len(token) > 4 and token[4].isupper():
        return 'nccl' + token[4:]
    sub = SDK_TOKEN_MAP.get(token)
    if sub is not None:
        return sub
    # Underscore-boundary suffix: the longest suffix of the token that starts
    # right after one of the token's '_' characters and is itself a key
    # (lazy_hgModuleLoad -> lazy_cuModuleLoad, DG_JIT_USE_HGRTC -> ...NVRTC).
    pos = token.find("_")
    while pos != -1 and pos + 1 < len(token):
        suffix = token[pos + 1:]
        sub = SDK_TOKEN_MAP.get(suffix)
        if sub is not None:
            return token[: pos + 1] + sub
        pos = token.find("_", pos + 1)
    return token


def _sail_reference_prefix(content, end):
    prefix = content[:end].replace('\\\r\n', '').replace('\\\n', '')
    return _SAIL_LITERAL_OR_COMMENT_RE.sub(
        lambda m: ' ' if m.group('comment') else m.group(0), prefix)


def _sail_macro_replacement_start(prefix):
    definition = _SAIL_DEFINE_RE.match(prefix, prefix.rfind('\n') + 1)
    return definition.end() if definition else None


def _sail_library_alias_sub(match):
    prefix = _sail_reference_prefix(match.string, match.start())
    if _sail_macro_replacement_start(prefix) is not None:
        return match.group(0)
    scopes = {()}
    branches = []
    for token in _SAIL_SCOPE_TOKEN_RE.finditer(prefix):
        if token.group('directive'):
            conditional = _SAIL_CONDITIONAL_RE.match(token.group(0))
            if not conditional:
                continue
            directive = conditional.group(1)
            if directive in {'if', 'ifdef', 'ifndef'}:
                branches.append([scopes.copy(), set(), False])
            elif branches and directive in {'elif', 'else'}:
                branches[-1][1].update(scopes)
                scopes = branches[-1][0].copy()
                branches[-1][2] |= directive == 'else'
            elif branches and directive == 'endif':
                entry, exits, has_else = branches.pop()
                scopes.update(exits)
                if not has_else:
                    scopes.update(entry)
        elif token.group('linkage') or token.group(0) == '{':
            scopes = {scope + (not bool(token.group('linkage')),) for scope in scopes}
        elif token.group(0) == '}':
            scopes = {scope[:-1] for scope in scopes}
    return match.group(0) if any(any(scope) for scope in scopes) else ''


def _sail_template_qualifier(prefix):
    tokens = [m.group(0) for m in _SAIL_CPP_TOKEN_RE.finditer(prefix)]
    if not tokens or tokens[-1] not in {'>', '>>'}:
        return False
    depth = 0
    brackets = []
    for index in range(len(tokens) - 1, -1, -1):
        token = tokens[index]
        if token in {')', ']', '}'}:
            brackets.append({')': '(', ']': '[', '}': '{'}[token])
        elif brackets:
            if token == brackets[-1]:
                brackets.pop()
        elif token in {'>', '>>'}:
            depth += len(token)
        elif token == '<':
            depth -= 1
            if depth == 0:
                if (index > 0 and _IS_IDENTIFIER.match(tokens[index - 1]) is not None
                        and tokens[index - 1] not in _SAIL_GLOBAL_KEYWORDS):
                    return True
                # A relational '<' can occur inside a non-type template argument.
                depth = 1
        elif token in {';', '{', '}'}:
            break
    return False


def _ends_with_declaration_attribute(prefix, closing):
    tokens = [m.group(0) for m in _SAIL_CPP_TOKEN_RE.finditer(prefix)]
    opening = '(' if closing == ')' else '['
    depth = 0
    for index in range(len(tokens) - 1, -1, -1):
        token = tokens[index]
        if token == closing:
            depth += 1
        elif token == opening:
            depth -= 1
            if depth == 0:
                if closing == ')':
                    return index > 0 and tokens[index - 1] in {'alignas', '__attribute__'}
                return tokens[index:index + 2] == ['[', '['] and tokens[-2:] == [']', ']']
    return False


def _has_nested_namespace_qualifier(match):
    prefix = _sail_reference_prefix(match.string, match.start())
    replacement_start = _sail_macro_replacement_start(prefix)
    if replacement_start is not None:
        prefix = prefix[replacement_start:]
    qualifier = _SAIL_QUALIFIER_RE.search(prefix)
    if not qualifier:
        return False
    name = qualifier.group('name')
    if name in _SAIL_GLOBAL_KEYWORDS:
        return False
    if name == '>':
        return _sail_template_qualifier(prefix[:qualifier.start() + 1])
    if name in {')', ']'}:
        return not _ends_with_declaration_attribute(prefix[:qualifier.start() + 1], name)
    return True


def _sail_library_namespace_sub(match):
    return match.group(0) if _has_nested_namespace_qualifier(match) else match.group('library')


def _awmma_namespace_sub(match):
    suffix = match.group('awmma_suffix')
    if suffix is None or _has_nested_namespace_qualifier(match):
        return match.group(0)
    return 'nvcuda::wmma' + suffix


def _apply_sdk_compat(content: str) -> str:
    if 'awmma' in content:
        content = _AWMMA_REFERENCE_RE.sub(_awmma_namespace_sub, content)
    # Remove global adapters before they become self-aliases rejected by Clang.
    content = _SAIL_LIBRARY_ALIAS_RE.sub(_sail_library_alias_sub, content)
    content = _SAIL_LIBRARY_INCLUDE_RE.sub(lambda m: m.group(0)[5:], content)
    content = _SAIL_LIBRARY_NAMESPACE_RE.sub(_sail_library_namespace_sub, content)
    return _SDK_2V3_PATTERN.sub(lambda m: SDK_2V3_MAP[m.group(0)], content)


def convert_text(content: str) -> str:
    """Apply every general rule to one file's content."""
    content, pragma_stash = _protect_pragma_lines(content)
    content, string_stash = _protect_strings(content)
    content = apply_compile_chain(content)
    content = _apply_sdk_compat(content)
    content = re.sub(r'(?<![\w-])-lpccl(?![\w-])', '-lnccl', content)
    if _STRING_PATTERN.pattern:
        content = _STRING_PATTERN.sub(
            lambda m: _STRING_KEYS[m.group(0)], content
        )
    content = _IDENTIFIER_RE.sub(_identifier_sub, content)
    for old, new in _PREFIX_OPEN:
        if old in content:
            content = content.replace(old, new)
    content = _PCCL_INSTALL_RE.sub(
        lambda m: m.group(0).replace('/pccl/', '/pccl/nccl_wrapper/', 1), content)
    content = _restore_strings(content, string_stash)
    return _restore_pragma_lines(content, pragma_stash)


# ---------------------------------------------------------------------------
# Tree walking
# ---------------------------------------------------------------------------

TEXT_EXTENSIONS = {
    ".h", ".hpp", ".cuh", ".cu", ".c", ".cpp", ".cc", ".cxx", ".inl", ".inc",
    ".py", ".sh", ".cmake", ".md", ".jinja",
}
TEXT_FILENAMES = {"CMakeLists.txt", "Makefile", "tmake.build"}

SKIP_DIRS = {".git", "__pycache__", "build", "dist", ".eggs", "node_modules"}
SKIP_DIR_SUFFIXES = (".egg-info", ".dist-info")


def _is_target(filepath: str) -> bool:
    name = os.path.basename(filepath)
    if name in TEXT_FILENAMES:
        return True
    return os.path.splitext(name)[1] in TEXT_EXTENSIONS


def _excluded(path: str, root: str, exclude) -> bool:
    relative = os.path.relpath(path, root)
    return any(relative == item or relative.startswith(item.rstrip(os.sep) + os.sep)
               for item in exclude)


def _iter_files(root: str, exclude=()):
    for base, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in SKIP_DIRS and not d.endswith(SKIP_DIR_SUFFIXES)
            and not _excluded(os.path.join(base, d), root, exclude)
            and not os.path.islink(os.path.join(base, d))
        )
        for fname in sorted(filenames):
            filepath = os.path.join(base, fname)
            if (_is_target(filepath) and not _excluded(filepath, root, exclude)
                    and not os.path.islink(filepath)):
                yield filepath


def _read(filepath: str):
    # surrogateescape preserves non-UTF-8 bytes; newline="" preserves CRLF.
    with open(filepath, "r", encoding="utf-8", errors="surrogateescape",
              newline="") as f:
        return f.read()


def _write(filepath: str, content: str) -> None:
    with open(filepath, "w", encoding="utf-8", errors="surrogateescape",
              newline="") as f:
        f.write(content)


def convert_file(filepath: str, dry_run: bool = False,
                 file_converter=None, relative=None) -> bool:
    """Convert one file; returns True only after a successful write."""
    try:
        original = _read(filepath)
    except OSError as exc:
        print(f"  [general] WARNING: cannot read {filepath}: {exc}")
        raise
    converted = (file_converter(relative, original) if file_converter is not None
                 else convert_text(original))
    if converted == original:
        return False
    if filepath.endswith('.py'):
        try:
            compile(original, filepath, 'exec')
        except SyntaxError:
            pass
        else:
            compile(converted, filepath, 'exec')
    if not dry_run:
        try:
            _write(filepath, converted)
        except OSError as exc:
            print(f"  [general] WARNING: cannot write {filepath}: {exc}")
            raise
    return True


def _extra_roots(root: str):
    """Sibling trees that belong to the target.

    An actlize-style include directory (basenamed 'include') carries its
    tools/util/include sibling, which is always converted together with it.
    """
    root = os.path.abspath(root)
    extras = []
    if os.path.basename(root) == "include":
        tools_util = os.path.normpath(
            os.path.join(root, "..", "tools", "util", "include")
        )
        if os.path.isdir(tools_util):
            extras.append(tools_util)
    return extras


def convert_path(target: str, dry_run: bool = False, verbose: bool = False,
                 exclude=(), file_converter=None):
    """Convert a file or a whole directory tree.

    Content conversion runs first; afterwards, files and directories whose
    names the map converts are renamed so that rewritten includes keep
    resolving. Returns (scanned, changed, renamed, changed_paths).
    """
    if os.path.isfile(target):
        changed = convert_file(target, dry_run, file_converter, os.path.basename(target))
        return 1, (1 if changed else 0), 0, ([target] if changed else [])

    roots = [os.path.abspath(target)] + _extra_roots(target)
    scanned = 0
    changed_paths = []
    for root in roots:
        for filepath in _iter_files(root, exclude):
            scanned += 1
            relative = os.path.relpath(filepath, target).replace(os.sep, '/')
            if convert_file(filepath, dry_run, file_converter, relative):
                changed_paths.append(filepath)
                if verbose:
                    print(f"  [general] {os.path.relpath(filepath, target)}")

    renames = rename_path(target, dry_run=dry_run, verbose=verbose, exclude=exclude)
    return scanned, len(changed_paths), len(renames), changed_paths


# ---------------------------------------------------------------------------
# File / directory renames
# ---------------------------------------------------------------------------

def _convert_name(name: str) -> str:
    """Convert a single path component with the same rules as file content."""
    return convert_text(name)


def _plan_renames(root: str, exclude=()):
    """Collect (old, new) rename pairs for convertible files and directories."""
    renames = []
    for base, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in SKIP_DIRS and not d.endswith(SKIP_DIR_SUFFIXES)
            and not _excluded(os.path.join(base, d), root, exclude)
        )
        for fname in filenames:
            filepath = os.path.join(base, fname)
            if not _is_target(filepath) or _excluded(filepath, root, exclude):
                continue
            new_name = _convert_name(fname)
            if new_name != fname:
                renames.append((filepath, os.path.join(base, new_name)))
        for dname in dirnames:
            new_name = _convert_name(dname)
            if new_name != dname:
                renames.append((os.path.join(base, dname), os.path.join(base, new_name)))
    return renames


def _apply_renames(renames, dry_run: bool = False, verbose: bool = False):
    """Apply planned renames deepest-first so parents move children along."""
    done = []
    for old, new in sorted(renames, key=lambda pair: -pair[0].count(os.sep)):
        if os.path.lexists(new):
            raise FileExistsError(f"Rename target already exists: {old} -> {new}")
        if dry_run:
            print(f"  [general] would rename: {old} -> {new}")
            done.append((old, new))
            continue
        try:
            os.rename(old, new)
        except OSError as exc:
            print(f"  [general] WARNING: cannot rename {old} -> {new}: {exc}")
            raise
        if verbose:
            print(f"  [general] renamed: {old} -> {new}")
        done.append((old, new))
    return done


def rename_path(target: str, dry_run: bool = False, verbose: bool = False,
                exclude=()):
    """Rename convertible files/directories under target.

    Returns the list of applied (or, on dry-run, planned) renames.
    """
    if not os.path.isdir(target):
        return []
    renames = _plan_renames(os.path.abspath(target), exclude)
    for extra in _extra_roots(target):
        renames.extend(_plan_renames(extra, exclude))
    return _apply_renames(renames, dry_run=dry_run, verbose=verbose)


def _walk_tree(root, exclude_roots=()):
    """Strict traversal reserved for opt-in compatibility plans."""
    def onerror(exc):
        raise exc
    for base, dirnames, filenames in os.walk(root, onerror=onerror):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in SKIP_DIRS and not d.endswith(SKIP_DIR_SUFFIXES)
            and not any(_within(os.path.join(base, d), skip) for skip in exclude_roots)
        )
        for name in dirnames:
            path = os.path.join(base, name)
            if os.path.islink(path):
                raise ValueError(f"Conversion directory contains a symlink: {path}")
        yield base, dirnames, filenames


def _iter_plan_files(root, exclude_roots=()):
    for base, _, filenames in _walk_tree(root, exclude_roots):
        for name in sorted(filenames):
            path = os.path.join(base, name)
            if _is_target(path):
                yield path


def _plan_strict_renames(root, exclude_roots=()):
    renames = []
    for base, dirnames, filenames in _walk_tree(root, exclude_roots):
        for name in filenames:
            path = os.path.join(base, name)
            converted = _convert_name(name)
            if _is_target(path) and converted != name:
                renames.append((path, os.path.join(base, converted)))
        for name in dirnames:
            converted = _convert_name(name)
            if converted != name:
                renames.append((os.path.join(base, name), os.path.join(base, converted)))
    return renames


def _validate_rename_destinations(renames):
    """Reject destinations reserved by distinct sources before any writes."""
    destinations = {}
    for old, new in renames:
        old, new = os.path.abspath(old), os.path.abspath(new)
        previous = destinations.setdefault(new, old)
        if previous != old:
            raise ValueError(f"Duplicate rename destination: {previous}, {old} -> {new}")


class ConversionPlan:
    """Shared SDK/library virtual tree; planning never writes to disk."""

    def __init__(self):
        self.files = {}
        self.sources = {}
        self.originals = {}
        self.renames = []
        self.diagnostics = []
        self.scanned = 0

    def merge(self, other):
        renames = self.renames + [pair for pair in other.renames if pair not in self.renames]
        _validate_rename_destinations(renames)
        for path, text in other.files.items():
            if path in self.files and (self.files[path] != text
                                       or self.sources[path] != other.sources[path]):
                raise ValueError(f"Conversion plan path conflict: {path}")
            self.files[path] = text
            self.sources[path] = other.sources[path]
        self.originals.update(other.originals)
        self.renames = renames
        self.scanned = len(self.originals)
        self.diagnostics.extend(other.diagnostics)
        return self

    def _physical_path(self, path):
        # Check physical occupancy before a containing directory is renamed.
        for old, new in sorted(self.renames, key=lambda pair: pair[0].count(os.sep)):
            if os.path.isdir(old) and _within(path, new):
                path = os.path.join(old, os.path.relpath(path, new))
        return path

    def _check_generated_path(self, path):
        physical = self._physical_path(path)
        if os.path.realpath(physical) != physical:
            raise ValueError(f"Generated path contains a symlink: {path}")
        if os.path.lexists(physical):
            raise ValueError(f"Generated path is occupied by a file or directory: {path}")
        parent = os.path.dirname(physical)
        while not os.path.lexists(parent):
            parent = os.path.dirname(parent)
        if not os.path.isdir(parent):
            raise ValueError(f"Generated path parent is not a directory: {path}")

    def add_file(self, path, text):
        path = os.path.abspath(path)
        if path in self.files:
            if self.files[path] != text:
                raise ValueError(f"Generated rule path conflict: {path}")
            return
        self._check_generated_path(path)
        if any(_within(path, existing) or _within(existing, path) for existing in self.files):
            raise ValueError(f"Generated path conflicts with the virtual file hierarchy: {path}")
        self.files[path] = text
        self.sources[path] = None

    def changed_paths(self):
        return [path for path, text in self.files.items()
                if self.sources[path] is None
                or text != self.originals[self.sources[path]]]

    def apply(self, dry_run=False, verbose=False):
        _validate_rename_destinations(self.renames)
        changed = self.changed_paths()
        if verbose or dry_run:
            for path in changed:
                print(f"  [plan] {'generate' if self.sources[path] is None else 'modify'}: {path}")
            for old, new in self.renames:
                print(f"  [plan] rename: {old} -> {new}")
        for note in self.diagnostics:
            print(f"  [compat] {note}")
        if dry_run:
            return self.scanned, len(changed), len(self.renames), changed
        # Verify source files have not changed before the first write.
        for source, original in self.originals.items():
            if os.path.realpath(source) != source:
                raise ValueError(f"Conversion file contains a symlink: {source}")
            if _read(source) != original:
                raise ValueError(f"Source file changed after planning: {source}")
        for old, new in self.renames:
            if os.path.lexists(new):
                raise ValueError(f"Rename target conflict: {old} -> {new}")
        for path in changed:
            if self.sources[path] is None:
                self._check_generated_path(path)
        for path in changed:
            source = self.sources[path]
            if source is not None:
                _write(source, self.files[path])
        for old, new in sorted(self.renames, key=lambda pair: -pair[0].count(os.sep)):
            os.rename(old, new)
        for path in changed:
            if self.sources[path] is None:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                _write(path, self.files[path])
        return self.scanned, len(changed), len(self.renames), changed


def _within(path, root):
    return os.path.commonpath([os.path.abspath(path), os.path.abspath(root)]) == os.path.abspath(root)


def plan_path(target, exclude_roots=()):
    """Build a strict, read-only SDK plan for opt-in library processing."""
    target = os.path.abspath(target)
    if not os.path.exists(target):
        raise ValueError(f"Conversion target does not exist: {target}")
    excluded = [os.path.abspath(root) for root in exclude_roots]
    plan = ConversionPlan()
    roots = [target] + (_extra_roots(target) if os.path.isdir(target) else [])
    for root in roots:
        if os.path.realpath(root) != root:
            raise ValueError(f"Conversion root contains a symlink: {root}")
        paths = [root] if os.path.isfile(root) else _iter_plan_files(root, excluded)
        for source in paths:
            if any(_within(source, skip) for skip in excluded):
                continue
            if os.path.realpath(source) != source:
                raise ValueError(f"Conversion file contains a symlink: {source}")
            relative = os.path.relpath(source, root)
            final = source if os.path.isfile(root) else os.path.join(
                root, *[_convert_name(part) for part in relative.split(os.sep)])
            if final in plan.files:
                raise ValueError(f"Multiple source files map to the same path: {final}")
            original = _read(source)
            plan.files[final] = convert_text(original)
            plan.sources[final] = source
            plan.originals[source] = original
        if os.path.isdir(root):
            for old, new in _plan_strict_renames(root, excluded):
                if any(_within(old, skip) for skip in excluded):
                    continue
                if os.path.lexists(new):
                    raise ValueError(f"Rename target already exists: {old} -> {new}")
                plan.renames.append((old, new))
    _validate_rename_destinations(plan.renames)
    plan.scanned = len(plan.originals)
    return plan
