"""Unit tests for individual ``sphinx_examples_as_code.py`` functions.

Complements ``test_tinypages.py``'s full Sphinx-build
tests with fast, direct tests of branches that are impractical to reach
through a full build (mocked Sphinx app, hand-built doctree fragments).
"""

from __future__ import annotations

import contextlib
import copy
import doctest
import inspect
import io
import json
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

from docutils import nodes
from docutils.core import publish_doctree
import pytest
import pyvista as pv
from sphinx import addnodes
from sphinx.errors import ConfigError
from sphinx_gallery._doctree_links import code_links_block
from sphinx_gallery.gen_gallery import DEFAULT_GALLERY_CONF

import sphinx_examples_as_code as seac


def _parse(rst: str) -> nodes.document:
    return publish_doctree(rst, settings_overrides={'report_level': 5})


def _ctx(
    *,
    fmt: str = 'python',
    in_footer: bool = False,
    base_url: str | None = None,
    docname: str = 'page',
):
    """Build a minimal ``_RenderContext`` with a mocked Sphinx app."""
    app = Mock()
    app.config.html_baseurl = base_url
    app.builder.get_target_uri.side_effect = lambda d: f'{d}.html'
    return seac._RenderContext(
        app=app,
        docname=docname,
        fmt=fmt,
        in_footer=in_footer,
    )


# ---------------------------------------------------------------------------
# _has_class
# ---------------------------------------------------------------------------


def test_has_class_true():
    assert seac._has_class(nodes.container(classes=['sd-dropdown']), 'sd-dropdown')


def test_has_class_false():
    assert not seac._has_class(nodes.container(classes=['other']), 'sd-dropdown')


def test_has_class_node_without_get():
    assert not seac._has_class(nodes.Text('hi'), 'sd-dropdown')


# ---------------------------------------------------------------------------
# _is_examples_heading
# ---------------------------------------------------------------------------


def test_is_examples_heading_rubric():
    doctree = _parse('.. rubric:: Examples')
    assert seac._is_examples_heading(doctree[0])


def test_is_examples_heading_case_insensitive():
    doctree = _parse('.. rubric:: EXAMPLES')
    assert seac._is_examples_heading(doctree[0])


def test_is_examples_heading_wrong_text():
    doctree = _parse('.. rubric:: See Also')
    assert not seac._is_examples_heading(doctree[0])


def test_is_examples_heading_wrong_node_type():
    doctree = _parse('Examples')
    assert not seac._is_examples_heading(doctree[0])


def test_is_examples_heading_title():
    doctree = _parse('Examples\n========\n\nbody text')
    assert seac._is_examples_heading(doctree[0])


def test_add_comment_multiline_with_blank_line():
    lines: list[str] = []
    seac._add_comment(lines, 'first\n\nthird')
    assert lines == ['# first', '#', '# third']


# ---------------------------------------------------------------------------
# _render_inline
# ---------------------------------------------------------------------------


def test_render_inline_literal():
    doctree = _parse('``code``')
    assert seac._render_inline(doctree[0][0], _ctx()) == '`code`'


def test_render_inline_plain_text():
    doctree = _parse('hello world')
    assert seac._render_inline(doctree[0], _ctx()) == 'hello world'


def test_render_inline_image_returns_empty():
    doctree = _parse('.. image:: foo.png')
    assert seac._render_inline(doctree[0], _ctx()) == ''


def test_render_inline_childless_fallback_to_astext():
    assert seac._render_inline(nodes.transition(), _ctx()) == ''


# ---------------------------------------------------------------------------
# _is_see_also_heading
# ---------------------------------------------------------------------------


def test_is_see_also_heading_rubric():
    doctree = _parse('.. rubric:: See Also')
    assert seac._is_see_also_heading(doctree[0])


def test_is_see_also_heading_case_insensitive():
    doctree = _parse('.. rubric:: SEE ALSO')
    assert seac._is_see_also_heading(doctree[0])


def test_is_see_also_heading_wrong_text():
    doctree = _parse('.. rubric:: Notes')
    assert not seac._is_see_also_heading(doctree[0])


def test_is_see_also_heading_wrong_node_type():
    doctree = _parse('See Also is not this paragraph')
    assert not seac._is_see_also_heading(doctree[0])


# ---------------------------------------------------------------------------
# _resolve_link_url
# ---------------------------------------------------------------------------


def test_resolve_link_url_no_refuri_returns_none():
    ref = nodes.reference()
    assert seac._resolve_link_url(ref, _ctx(base_url='https://docs.example.com/')) is None


def test_resolve_link_url_no_base_url_configured_returns_none():
    ref = nodes.reference()
    ref['refuri'] = 'foo.html#bar'
    assert seac._resolve_link_url(ref, _ctx(base_url=None)) is None


def test_resolve_link_url_external_hyperlink_already_absolute():
    ref = nodes.reference()
    ref['refuri'] = 'https://example.com/page'
    # an external hyperlink's refuri is already a full URL -- it resolves
    # even with no base_url configured, since there's nothing to join
    assert seac._resolve_link_url(ref, _ctx(base_url=None)) == 'https://example.com/page'


def test_resolve_link_url_internal_reference_resolved_against_base_url():
    ref = nodes.reference()
    ref['refuri'] = '../plotting/_autosummary/pyvista.Plotter.html#pyvista.Plotter'
    ctx = _ctx(
        base_url='https://docs.pyvista.org/',
        docname='api/core/_autosummary/pyvista.PolyData',
    )
    url = seac._resolve_link_url(ref, ctx)
    assert (
        url == 'https://docs.pyvista.org/api/core/plotting/_autosummary/pyvista.Plotter.html'
        '#pyvista.Plotter'
    )


def test_resolve_link_url_same_page_reference_uses_refid():
    # a reference to a target on the *same* page has no refuri at all --
    # Sphinx uses refid (an in-page anchor) instead
    ref = nodes.reference()
    ref['refid'] = 'docstring_cases.Sample'
    ctx = _ctx(base_url='https://docs.pyvista.org/', docname='docstring_cases')
    url = seac._resolve_link_url(ref, ctx)
    assert url == 'https://docs.pyvista.org/docstring_cases.html#docstring_cases.Sample'


# ---------------------------------------------------------------------------
# _render_reference
# ---------------------------------------------------------------------------


def _reference_with_literal(display: str, refuri: str | None) -> nodes.reference:
    """Build a reference wrapping a literal, like a resolved :class:/:meth:/... xref."""
    ref = nodes.reference()
    if refuri:
        ref['refuri'] = refuri
    ref += nodes.literal('', display)
    return ref


def _reference_plain(display: str, refuri: str | None) -> nodes.reference:
    """Build a reference with no inner literal, like a :ref:/:doc: or external hyperlink."""
    ref = nodes.reference()
    if refuri:
        ref['refuri'] = refuri
    ref += nodes.Text(display)
    return ref


def test_render_reference_code_no_url_backtick_wrapped():
    ref = _reference_with_literal('pyvista.Plotter', None)
    assert seac._render_reference(ref, _ctx(fmt='python')) == '`pyvista.Plotter`'
    assert seac._render_reference(ref, _ctx(fmt='jupyter')) == '`pyvista.Plotter`'


def test_render_reference_plain_no_url_no_backticks():
    ref = _reference_plain('Some Section', None)
    assert seac._render_reference(ref, _ctx(fmt='python')) == 'Some Section'
    assert seac._render_reference(ref, _ctx(fmt='jupyter')) == 'Some Section'


def test_render_reference_python_omits_url_even_when_resolved():
    ref = _reference_with_literal('pyvista.Plotter', 'plotter.html')
    ctx = _ctx(fmt='python', base_url='https://docs.pyvista.org/')
    assert seac._render_reference(ref, ctx) == '`pyvista.Plotter`'


def test_render_reference_jupyter_code_resolved_becomes_markdown_link():
    ref = _reference_with_literal('pyvista.Plotter', 'plotter.html')
    ctx = _ctx(fmt='jupyter', base_url='https://docs.pyvista.org/')
    assert (
        seac._render_reference(ref, ctx)
        == '[`pyvista.Plotter`](https://docs.pyvista.org/plotter.html)'
    )


def test_render_reference_jupyter_plain_resolved_becomes_markdown_link():
    ref = _reference_plain('Some Section', 'other.html')
    ctx = _ctx(fmt='jupyter', base_url='https://docs.pyvista.org/')
    assert seac._render_reference(ref, ctx) == '[Some Section](https://docs.pyvista.org/other.html)'


def test_render_reference_python_in_footer_uses_name_and_url_inline():
    # unlike elsewhere in .py, the footer writes the link inline as
    # "name url", no surrounding newlines
    ref = _reference_plain('sphinx-examples-as-code', 'repo.html')
    ctx = _ctx(fmt='python', in_footer=True, base_url='https://docs.pyvista.org/')
    result = seac._render_reference(ref, ctx)
    assert result == 'sphinx-examples-as-code https://docs.pyvista.org/repo.html'


def test_render_reference_jupyter_in_footer_same_as_elsewhere():
    ref = _reference_plain('sphinx-examples-as-code', 'repo.html')
    ctx_outside = _ctx(fmt='jupyter', in_footer=False, base_url='https://docs.pyvista.org/')
    ctx_inside = _ctx(fmt='jupyter', in_footer=True, base_url='https://docs.pyvista.org/')
    assert seac._render_reference(ref, ctx_outside) == seac._render_reference(ref, ctx_inside)


# ---------------------------------------------------------------------------
# _join_segments
# ---------------------------------------------------------------------------


def test_join_segments_text_then_code_no_blank():
    result = seac._join_segments([('text', ['# a']), ('code', ['x = 1'])])
    assert result == ['# a', 'x = 1']


def test_join_segments_code_then_text_blank():
    result = seac._join_segments([('code', ['x = 1']), ('text', ['# a'])])
    assert result == ['x = 1', '', '# a']


def test_join_segments_directive_gets_blank_both_sides():
    result = seac._join_segments(
        [('text', ['# a']), ('directive', ['# NOTE:', '# n']), ('code', ['x = 1'])]
    )
    assert result == ['# a', '', '# NOTE:', '# n', '', 'x = 1']


def test_join_segments_first_segment_no_leading_blank():
    result = seac._join_segments([('directive', ['# H'])])
    assert result == ['# H']


def test_join_segments_skips_empty_segments():
    result = seac._join_segments([('text', []), ('code', ['x = 1'])])
    assert result == ['x = 1']


# ---------------------------------------------------------------------------
# _convert_doctest_block
# ---------------------------------------------------------------------------


def test_convert_doctest_block_strips_prompts():
    doctree = _parse('>>> x = 1\n>>> y = 2')
    segments = seac._convert_doctest_block(doctree[0])
    assert segments == [('code', ['x = 1', 'y = 2'])]


def test_convert_doctest_block_drops_output():
    doctree = _parse('>>> 1 + 1\n2')
    segments = seac._convert_doctest_block(doctree[0])
    assert segments == [('code', ['1 + 1']), ('end', [])]


def test_convert_doctest_block_no_code_returns_empty():
    # a doctest block always has at least one >>> line by construction, so
    # this is exercised indirectly through _convert_node's dispatch instead
    node = nodes.doctest_block()
    node += nodes.Text('not a real doctest line')
    assert seac._convert_doctest_block(node) == []


def test_convert_doctest_block_continuation_line():
    doctree = _parse('>>> def f():\n...     return 1')
    segments = seac._convert_doctest_block(doctree[0])
    assert segments == [('code', ['def f():', '    return 1'])]


def test_convert_doctest_block_internal_blank_line_kept():
    node = nodes.doctest_block('', '>>> x = 1\n\n>>> y = 2')
    segments = seac._convert_doctest_block(node)
    assert segments == [('code', ['x = 1', '', 'y = 2'])]


def test_convert_doctest_block_trailing_blank_trimmed():
    node = nodes.doctest_block('', '>>> x = 1\n\n')
    segments = seac._convert_doctest_block(node)
    assert segments == [('code', ['x = 1'])]


def test_convert_doctest_block_breaks_after_output():
    doctree = _parse('>>> a = 1\n>>> a\n1\n>>> b = 2\n>>> b\n2')
    segments = seac._convert_doctest_block(doctree[0])
    assert segments == [
        ('code', ['a = 1', 'a']),
        ('break', []),
        ('code', ['b = 2', 'b']),
        ('end', []),
    ]


def test_convert_doctest_block_break_keeps_blank_lines():
    node = nodes.doctest_block('', '>>> a\n1\n\n>>> b')
    segments = seac._convert_doctest_block(node)
    assert segments == [('code', ['a']), ('break', ['']), ('code', ['b'])]


def test_convert_doctest_source_split_script_unchanged():
    segments = seac._convert_doctest_source('>>> a\n1\n\n>>> b\n2\n>>> c\n3')
    assert seac._join_segments(segments) == ['a', '', 'b', 'c']


def test_convert_doctest_source_split_keeps_later_spacing():
    segments = [*seac._convert_doctest_source('>>> a\n1\n>>> b'), ('directive', ['# NOTE: x'])]
    assert seac._join_segments(segments) == ['a', 'b', '', '# NOTE: x']


@pytest.mark.parametrize('source', ['>>> a\n1\n>>>', '>>> a\n1\n>>> \n'])
def test_convert_doctest_source_empty_last_prompt(source: str):
    segments = seac._convert_doctest_source(source)
    assert segments == [('code', ['a']), ('end', [])]
    assert seac._join_segments([*segments, ('code', ['b'])]) == ['a', '', 'b']


def test_convert_doctest_source_skip_becomes_comments():
    source = '>>> a = 1\n>>> f(\n...     a,\n... )  # doctest: +SKIP\nout\n'
    source += '>>> b = 2  # doctest: +ELLIPSIS'
    segments = seac._convert_doctest_source(source, print_output=True)
    assert segments == [('code', ['a = 1', '# f(', '#     a,', '# )', 'b = 2'])]


@pytest.mark.parametrize('flags', ['+SKIP', '+ELLIPSIS, +SKIP', '+NORMALIZE_WHITESPACE +SKIP'])
def test_convert_doctest_source_skip_among_flags(flags: str):
    segments = seac._convert_doctest_source(f'>>> f()  # doctest: {flags}')
    assert segments == [('code', ['# f()'])]


@pytest.mark.parametrize(
    'line',
    ['>>> f()  # doctest: -SKIP', '>>> f()  # doctest: +SKIP -SKIP', '>>> s = "# doctest: +SKIP"'],
)
def test_convert_doctest_source_not_skipped(line: str):
    code = line.removeprefix('>>> ').split('  # doctest')[0]
    assert seac._convert_doctest_source(line) == [('code', [code])]


def test_convert_doctest_source_skip_only_its_example():
    segments = seac._convert_doctest_source('>>> f()  # doctest: +SKIP\n>>> g()\n1')
    assert segments == [('code', ['# f()', 'g()']), ('end', [])]


def test_convert_doctest_source_indented_prompt():
    source = '>>> a = 1\n        >>> b = f(\n        ...     a\n        ... )\n>>> b'
    segments = seac._convert_doctest_source(source)
    assert segments == [('code', ['a = 1', 'b = f(', '    a', ')', 'b'])]


def test_convert_doctest_source_ellipsis_output_after_output():
    segments = seac._convert_doctest_source('>>> x\n[1,\n...\n2]')
    assert segments == [('code', ['x']), ('end', [])]


def test_keep_doctest_flags_reads_untrimmed_source():
    doctest_node = nodes.doctest_block('>>> f()  # doctest: +SKIP', '>>> f()')
    console = nodes.literal_block('>>> g()  # doctest: +SKIP', '>>> g()  # doctest: +SKIP')
    code = nodes.literal_block('h()', 'h()')
    document = publish_doctree('')
    document += [doctest_node, console, code]
    empty = nodes.doctest_block('', '>>> e()')
    document += empty
    seac._KeepDoctestFlags(document).run()
    console[:] = [nodes.Text('>>> g()')]
    assert seac._DOCTEST_SOURCE_ATTR not in empty
    assert seac._convert_doctest_block(doctest_node) == [('code', ['# f()'])]
    assert seac._doctest_source(console) == '>>> g()  # doctest: +SKIP'
    assert seac._DOCTEST_SOURCE_ATTR not in code


def test_non_python_block_keeps_trimmed_text():
    node = nodes.literal_block('>>> f()  # doctest: +SKIP', '>>> f()', language='pycon')
    node[seac._DOCTEST_SOURCE_ATTR] = node.rawsource
    assert seac._convert_literal_block(node) == [('directive', ['# >>> f()'])]


def test_convert_doctest_blocks_split_after_output():
    doctree = _parse('>>> a = 1\n>>> a\n1\n\n>>> b = 2\n>>> b\n2\n')
    segments = [seg for block in doctree for seg in seac._convert_doctest_block(block)]
    assert seac._join_segments(segments) == ['a = 1', 'a', '', 'b = 2', 'b']
    assert seac._segments_to_cells(segments) == [
        ('code', ['a = 1', 'a']),
        ('code', ['b = 2', 'b']),
    ]


@pytest.mark.parametrize(
    ('source', 'expected'),
    [
        ('>>> a = 1\n>>> a\n1', ['a = 1', 'print(repr(a))']),
        ('>>> a = 1; a\n1', ['a = 1; print(repr(a))']),
        ('>>> f(1,\n...   2)  # note\n3', ['print(repr(f(1,', '  2)))  # note']),
        (">>> s = 'é'; s\n'é'", ["s = 'é'; print(repr(s))"]),
        ('>>> a\n1\n>>> b\n>>> c\n3', ['print(repr(a))', 'b', 'print(repr(c))']),
        (
            '>>> mesh.find_closest_point((0, 0, 1))\n7',
            ['print(repr(mesh.find_closest_point((0, 0, 1))))'],
        ),
        ('>>> a, b\n(1, 2)', ['print(repr((a, b)))']),
        ('>>> (a, b)\n(1, 2)', ['print(repr((a, b)))']),
        ('>>> (a), (b)\n(1, 2)', ['print(repr(((a), (b))))']),
        ('>>> *a, b\n(1, 2)', ['print(repr((*a, b)))']),
        ('>>> a,\n(1,)', ['print(repr((a,)))']),
        ('>>> print(1)\n1', ['print(1)']),
        ('>>> a = f()\nwarning', ['a = f()']),
        ('>>> for i in r:\n...     i\n0', ['for i in r:', '    i']),
        ('>>> a)\n1', ['a)']),
    ],
)
def test_convert_doctest_source_print_output(source: str, expected: list[str]):
    segments = seac._convert_doctest_source(source, print_output=True)
    assert seac._join_segments(segments) == expected


class _RecordingChecker(doctest.OutputChecker):
    """Accept any output, keeping what each example actually displayed."""

    def __init__(self) -> None:
        self.got: list[str] = []

    def check_output(self, want: str, got: str, optionflags: int) -> bool:
        self.got.append(got)
        return True


_HEX_ADDRESS = re.compile(r'0x[0-9a-fA-F]+')


def _doctest_display(source: str) -> str:
    """Run ``source`` as doctest does and return everything it displayed."""
    checker = _RecordingChecker()
    runner = doctest.DocTestRunner(checker=checker)
    test = doctest.DocTestParser().get_doctest(source, {}, 'example', None, 0)
    with contextlib.redirect_stdout(io.StringIO()):
        runner.run(test, out=lambda _text: None)
    assert runner.failures == 0
    return _HEX_ADDRESS.sub('0x', ''.join(checker.got))


def _script_display(source: str) -> str:
    """Run the Python script converted from ``source`` and return its stdout."""
    lines = seac._join_segments(seac._convert_doctest_source(source, print_output=True))
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        exec(compile('\n'.join(lines), '<script>', 'exec'), {})  # noqa: S102
    return _HEX_ADDRESS.sub('0x', stdout.getvalue())


_PYVISTA_DOCTESTS = {
    'mesh': """
>>> import pyvista as pv
>>> mesh = pv.Sphere()
>>> mesh
PolyData (...)
>>> mesh.n_points
842
>>> mesh.n_points, mesh.n_cells
(842, 1680)
>>> mesh.bounds
BoundsTuple(...)
""",
    'arrays': """
>>> import pyvista as pv
>>> mesh = pv.Sphere()
>>> mesh.point_data
pyvista DataSetAttributes
...
>>> mesh.active_normals[:2]
pyvista_ndarray(...)
>>> mesh.point_data.active_normals_name
'Normals'
>>> mesh.get_array_association('Normals')
<FieldAssociation.POINT: 0>
""",
    'method_calls': """
>>> import pyvista as pv
>>> mesh = pv.Sphere()
>>> mesh.find_closest_point((0, 0, 1))
0
>>> mesh.find_closest_cell((0, 0, 1))
0
>>> mesh.compute_cell_sizes(length=False, volume=False).cell_data['Area'][:3]
pyvista_ndarray(...)
""",
    'plotter': """
>>> import pyvista as pv
>>> pl = pv.Plotter(off_screen=True)
>>> actor = pl.add_mesh(pv.Cube(), color='red')
>>> actor
Actor (...)
>>> actor.prop.color
Color(name='red', hex='#ff0000ff', opacity=255)
>>> pl.renderer.actors
{...}
>>> pl.close()
""",
    'validate_mesh': """
>>> import pyvista as pv
>>> report = pv.Sphere().validate_mesh()
>>> report.is_valid
True
>>> print(report)
Mesh Validation Report
...
>>> report
MeshValidationReport(...)
""",
}


@pytest.mark.parametrize('name', _PYVISTA_DOCTESTS)
def test_script_displays_pyvista_doctest_output(name: str):
    source = _PYVISTA_DOCTESTS[name]
    expected = _doctest_display(source)
    assert expected.strip()
    assert _script_display(source) == expected


@pytest.mark.parametrize(
    'name',
    [
        'DataSet.get_array',
        'DataSet.find_closest_point',
        'DataSet.point_data',
        'DataSet.active_scalars_name',
    ],
)
def test_script_displays_pyvista_docstring_output(name: str):
    owner, attribute = name.split('.')
    source = inspect.getdoc(getattr(getattr(pv, owner), attribute))
    assert _script_display(source) == _doctest_display(source)


def test_convert_node_prints_doctest_output_in_python_only():
    doctree = _parse('>>> a\n1\n')
    assert seac._convert_node(doctree[0], _ctx(fmt='python'))[0] == ('code', ['print(repr(a))'])
    assert seac._convert_node(doctree[0], _ctx(fmt='jupyter'))[0] == ('code', ['a'])


@pytest.mark.parametrize(('fmt', 'expected'), [('python', 'print(repr(a))'), ('jupyter', 'a')])
def test_convert_node_literal_block_doctest_print_output(fmt: str, expected: str):
    node = nodes.literal_block('', '>>> a\n1', language='python')
    assert seac._convert_node(node, _ctx(fmt=fmt))[0] == ('code', [expected])


def test_convert_doctest_source_split_cells():
    segments = seac._convert_doctest_source('>>> a = 1\n>>> a\n1\n\n>>> a = 2\n>>> a\n2')
    assert seac._segments_to_cells([('text', ['# prose']), *segments]) == [
        ('markdown', ['prose']),
        ('code', ['a = 1', 'a']),
        ('code', ['a = 2', 'a']),
    ]


# ---------------------------------------------------------------------------
# _convert_literal_block
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('language', ['python', 'py'])
def test_convert_literal_block_python_doctest_style(language: str):
    node = nodes.literal_block('', '>>> import math\n>>> math.floor(8.5)\n8')
    node['language'] = language
    assert seac._convert_literal_block(node) == [
        ('code', ['import math', 'math.floor(8.5)']),
        ('end', []),
    ]


def test_convert_literal_block_python():
    # Sphinx's own code-block directive sets a ``language`` attribute
    # (unlike plain docutils', which uses CSS classes instead), so this
    # node is built directly to match what a real Sphinx build produces.
    node = nodes.literal_block('', 'x = 1')
    node['language'] = 'python'
    segments = seac._convert_literal_block(node)
    assert segments == [('code', ['x = 1'])]


def test_convert_literal_block_capitalized_python():
    # sphinx-gallery emits ``.. code-block:: Python`` (capitalized) -- the
    # language match must not be case-sensitive, or gallery code blocks
    # would silently turn into comments instead of staying real code.
    node = nodes.literal_block('', 'x = 1')
    node['language'] = 'Python'
    assert seac._convert_literal_block(node) == [('code', ['x = 1'])]


def test_convert_literal_block_non_python_becomes_comment():
    # 'directive' kind (not 'text'): set off with blank lines on both sides,
    # since it's a distinct preformatted block in its original source, not
    # ordinary prose that happens to sit next to it
    node = nodes.literal_block('', 'echo hi')
    node['language'] = 'bash'
    segments = seac._convert_literal_block(node)
    assert segments == [('directive', ['# echo hi'])]


def test_convert_literal_block_empty_non_python():
    node = nodes.literal_block('', '')
    node['language'] = 'bash'
    assert seac._convert_literal_block(node) == []


def test_convert_literal_block_python_whitespace_only():
    node = nodes.literal_block('', '   \n   ')
    node['language'] = 'python'
    assert seac._convert_literal_block(node) == []


# ---------------------------------------------------------------------------
# _convert_literal_block: sphinx-gallery's own code-block node
# ---------------------------------------------------------------------------


def _token(text: str, css_class: str | None = None) -> nodes.Node:
    """Build one pygments token, as sphinx-gallery emits it.

    A classified token becomes an ``inline`` carrying the pygments short
    class; the root token type is left unwrapped, as bare text.
    """
    if css_class is None:
        return nodes.Text(text)
    return nodes.inline(text, text, classes=[css_class])


def _linked_token(text: str, css_class: str) -> nodes.reference:
    """Build a name sphinx-gallery resolved to a documented object, so wrapped in a link."""
    return nodes.reference('', '', _token(text, css_class), refuri='index.html#int')


def _gallery_code_block(*children: nodes.Node, lang: str = 'Python') -> nodes.Element:
    """Build one of sphinx-gallery's tokenized code blocks out of ``children``."""
    node = code_links_block(lang=lang)
    node += list(children)
    return node


def test_gallery_code_block_contract():
    """Pin down what the extension assumes about sphinx-gallery's own node.

    It is private to sphinx-gallery, and it replaces every Python code block
    on a gallery page before this extension ever sees the doctree -- so a
    change to any of these three leaves each example a block of comments
    with no download link at all. Asserted here, where a failure names the
    assumption that moved, rather than only surfacing further downstream as
    a mangled download.
    """
    node = code_links_block(lang='Python')
    node += [nodes.inline('x', 'x', classes=['n']), nodes.Text(' = 1')]

    assert node.tagname == seac._GALLERY_CODE_BLOCK_TAGNAME
    assert node['lang'] == 'Python'  # not 'language', as a literal_block spells it
    assert node.astext() == 'x = 1'  # children concatenate, with nothing between


def test_convert_literal_block_gallery_code_block():
    # The source arrives as a stream of per-token nodes of three different
    # kinds -- bare text, a classified inline, and a reference around a name
    # that resolved -- so it has to be stitched back together rather than
    # just read off the node.
    node = _gallery_code_block(
        _token('x', 'n'),
        _token(' = '),
        _token('1', 'mi'),
        _token('\n', 'w'),
        _token('print', 'nb'),
        _token('(', 'p'),
        _linked_token('x', 'n'),
        _token(')', 'p'),
        _token('\n', 'w'),
    )
    assert seac._convert_literal_block(node) == [('code', ['x = 1', 'print(x)'])]


def test_convert_literal_block_gallery_code_block_reads_lang_not_language():
    # Read from 'language' (which this node type doesn't set) the language
    # comes back empty, and real code quietly degrades into comments.
    node = _gallery_code_block(_token('x = 1'))
    assert 'language' not in node
    assert seac._convert_literal_block(node) == [('code', ['x = 1'])]


def test_convert_literal_block_gallery_code_block_drops_line_numbers():
    # With line numbers on, sphinx-gallery interleaves them as inline nodes
    # of their own -- page furniture that was never part of the source, so
    # it must not be baked into the generated script.
    node = _gallery_code_block(
        _token(' 9', 'linenos'),
        _token('x', 'n'),
        _token(' = 1\n'),
        _token('10', 'linenos'),
        _token('y', 'n'),
        _token(' = 2\n'),
    )
    assert seac._convert_literal_block(node) == [('code', ['x = 1', 'y = 2'])]


# ---------------------------------------------------------------------------
# _clean_stray_rst_markup / _clean_code_comment
# ---------------------------------------------------------------------------


def test_clean_stray_hyperlink_with_url():
    text = '# See `Ext <https://example.com>`_.'
    assert seac._clean_stray_rst_markup(text) == '# See Ext <https://example.com>.'


def test_clean_stray_hyperlink_without_url():
    text = '# see `target`_ here'
    assert seac._clean_stray_rst_markup(text) == '# see target here'


def test_clean_stray_xref_explicit_title():
    text = '# :func:`short <pyvista.long.path>`.'
    assert seac._clean_stray_rst_markup(text) == '# short.'


def test_clean_stray_xref_plain():
    text = '# :class:`pyvista.Plotter`.'
    assert seac._clean_stray_rst_markup(text) == '# pyvista.Plotter.'


def test_clean_code_comment_ignores_real_code():
    line = "x = '`not a ref`_'"
    assert seac._clean_code_comment(line) == line


def test_clean_code_comment_cleans_comment_lines():
    line = '# see `target`_'
    assert seac._clean_code_comment(line) == '# see target'


@pytest.mark.parametrize(('unicode_char', 'ascii_char'), seac.ASCII_REPLACEMENTS.items())
def test_clean_code_comment_replaces_non_ascii_chars(unicode_char: int, ascii_char: str):
    line = f'# comment {chr(unicode_char)} text'
    assert seac._clean_code_comment(line) == f'# comment {ascii_char} text'


# ---------------------------------------------------------------------------
# _indent_comment_line / _indent_label_content
# ---------------------------------------------------------------------------


def test_indent_comment_line_indents_content():
    assert seac._indent_comment_line('# hello') == '#     hello'


def test_indent_comment_line_bare_hash_unchanged():
    assert seac._indent_comment_line('#') == '#'


def test_indent_comment_line_blank_separator_unchanged():
    assert seac._indent_comment_line('') == ''


def test_indent_comment_line_code_line_unchanged():
    # no '#' prefix at all -- indenting it would change real Python source
    assert seac._indent_comment_line('x = 1') == 'x = 1'


def test_indent_label_content_python_indents_everything_after_the_first_line():
    lines = ['# NOTE:', '# hello', '# world']
    assert seac._indent_label_content(lines, 'python') == ['# NOTE:', '#     hello', '#     world']


def test_indent_label_content_jupyter_unchanged():
    lines = ['# NOTE:', '# hello', '# world']
    assert seac._indent_label_content(lines, 'jupyter') == lines


def test_indent_label_content_empty_list_unchanged():
    assert seac._indent_label_content([], 'python') == []


def test_indent_label_content_skips_only_the_first_line():
    # a lone label with no content: nothing after it to indent
    assert seac._indent_label_content(['# NOTE:'], 'python') == ['# NOTE:']


def test_indent_label_content_fills_gap_between_two_comment_lines():
    # a forced blank between a paragraph and a following list (see
    # _join_segments) must not read as the comment block ending partway
    # through
    lines = ['# SEE ALSO:', '# intro', '', '# - item one']
    assert seac._indent_label_content(lines, 'python') == [
        '# SEE ALSO:',
        '#     intro',
        '#',
        '#     - item one',
    ]


def test_indent_label_content_keeps_real_blank_next_to_code():
    # a blank line bordering raw, uncommented code (see
    # test_convert_node_note_with_code_indents_text_not_code) stays a real
    # blank line -- turning it into '#' would misrepresent it as a comment
    lines = ['# NOTE:', '# intro', '', 'x = 1']
    assert seac._indent_label_content(lines, 'python') == ['# NOTE:', '#     intro', '', 'x = 1']


# ---------------------------------------------------------------------------
# _fill_comment_gaps
# ---------------------------------------------------------------------------


def test_fill_comment_gaps_between_comments_becomes_hash():
    assert seac._fill_comment_gaps(['# a', '', '# b']) == ['# a', '#', '# b']


def test_fill_comment_gaps_next_to_code_stays_blank():
    assert seac._fill_comment_gaps(['# a', '', 'x = 1']) == ['# a', '', 'x = 1']
    assert seac._fill_comment_gaps(['x = 1', '', '# a']) == ['x = 1', '', '# a']


def test_fill_comment_gaps_leading_and_trailing_blank():
    assert seac._fill_comment_gaps(['', '# a']) == ['#', '# a']
    assert seac._fill_comment_gaps(['# a', '']) == ['# a', '#']


def test_fill_comment_gaps_no_blanks_unchanged():
    lines = ['# a', '# b']
    assert seac._fill_comment_gaps(lines) == lines


# ---------------------------------------------------------------------------
# _is_raw_code_line
# ---------------------------------------------------------------------------


def test_is_raw_code_line_true_for_code():
    assert seac._is_raw_code_line('x = 1')


def test_is_raw_code_line_false_for_comment():
    assert not seac._is_raw_code_line('# x = 1')


def test_is_raw_code_line_false_for_blank():
    assert not seac._is_raw_code_line('')


# ---------------------------------------------------------------------------
# _definition_segment
# ---------------------------------------------------------------------------


def _definition_list_item(term_text: str, definition_text: str) -> nodes.definition_list_item:
    item = nodes.definition_list_item()
    term = nodes.term('', term_text)
    definition = nodes.definition()
    definition += nodes.paragraph('', definition_text)
    item += term
    item += definition
    return item


def test_definition_segment_python_indents_content():
    item = _definition_list_item('Bunny Dataset', 'See the gallery for more info.')
    definition = item[1]
    assert seac._convert_node(definition, _ctx(fmt='python')) == [
        ('text', ['#     See the gallery for more info.'])
    ]


def test_definition_segment_jupyter_not_indented():
    item = _definition_list_item('Bunny Dataset', 'See the gallery for more info.')
    definition = item[1]
    assert seac._convert_node(definition, _ctx(fmt='jupyter')) == [
        ('text', ['# See the gallery for more info.'])
    ]


def test_definition_segment_empty_returns_empty():
    assert seac._convert_node(nodes.definition(), _ctx()) == []


def test_definition_segment_python_fills_gap_before_nested_list():
    # a paragraph followed by a nested bullet list inside one definition --
    # the forced blank line between them (see _join_segments) must not
    # break the definition out of its own '#'-commented block
    definition = nodes.definition()
    definition += nodes.paragraph('', 'intro text')
    bullet_list = nodes.bullet_list()
    item = nodes.list_item()
    item += nodes.paragraph('', 'first item')
    bullet_list += item
    definition += bullet_list

    assert seac._convert_node(definition, _ctx(fmt='python')) == [
        ('text', ['#     intro text', '#', '#     - first item'])
    ]


def test_convert_node_definition_list_item_term_not_indented_definition_is():
    # the term itself stays at the surrounding indent level -- only its
    # definition (the body nested under it) gets the extra indent
    item = _definition_list_item('Bunny Dataset', 'See the gallery for more info.')
    segments = seac._convert_node(item, _ctx(fmt='python'))
    lines = seac._join_segments(segments)
    assert lines == ['# Bunny Dataset', '#     See the gallery for more info.']


# ---------------------------------------------------------------------------
# _list_segment
# ---------------------------------------------------------------------------


def _bullet_list(*item_texts: str) -> nodes.bullet_list:
    blist = nodes.bullet_list()
    for text in item_texts:
        item = nodes.list_item()
        item += nodes.paragraph('', text)
        blist += item
    return blist


def _enumerated_list(*item_texts: str) -> nodes.enumerated_list:
    elist = nodes.enumerated_list()
    for text in item_texts:
        item = nodes.list_item()
        item += nodes.paragraph('', text)
        elist += item
    return elist


def test_list_segment_bullet_list_marks_each_item():
    blist = _bullet_list('Load and Plot from a File', 'Clipping with a Surface')
    assert seac._convert_node(blist, _ctx()) == [
        ('directive', ['# - Load and Plot from a File', '# - Clipping with a Surface'])
    ]


def test_list_segment_enumerated_list_numbers_each_item():
    elist = _enumerated_list('First step', 'Second step')
    assert seac._convert_node(elist, _ctx()) == [
        ('directive', ['# 1. First step', '# 2. Second step'])
    ]


def test_list_segment_is_directive_kind_for_blank_lines_both_sides():
    blist = _bullet_list('Only item')
    kind, _lines = seac._convert_node(blist, _ctx())[0]
    assert kind == 'directive'


def test_list_segment_empty_bullet_list_returns_empty():
    assert seac._convert_node(nodes.bullet_list(), _ctx()) == []


def test_list_segment_empty_item_skipped():
    # a list item with no real content contributes no line -- doesn't
    # leave a bare, unmarked entry behind
    blist = _bullet_list('Real item')
    blist += nodes.list_item()  # empty
    assert seac._convert_node(blist, _ctx()) == [('directive', ['# - Real item'])]


def test_list_segment_non_list_item_child_skipped():
    blist = _bullet_list('Real item')
    blist += nodes.comment()
    assert seac._convert_node(blist, _ctx()) == [('directive', ['# - Real item'])]


def test_list_segment_jupyter_link_item_renders_as_markdown_link():
    item = nodes.list_item()
    paragraph = nodes.paragraph()
    reference = nodes.reference('', refuri='https://example.com/read')
    reference += nodes.Text('Load and Plot from a File')
    paragraph += reference
    item += paragraph
    blist = nodes.bullet_list()
    blist += item
    assert seac._convert_node(blist, _ctx(fmt='jupyter')) == [
        ('directive', ['# - [Load and Plot from a File](https://example.com/read)'])
    ]


# ---------------------------------------------------------------------------
# _table_segment
# ---------------------------------------------------------------------------

_SIMPLE_TABLE = """
.. list-table::
   :header-rows: 1

   * - Style
     - Description
   * - ``"-"``
     - Solid
"""

_IMAGE_COLUMN_TABLE = """
.. list-table::
   :header-rows: 1

   * - Style
     - Example
   * - Solid
     - .. image:: solid.png
"""

_BLANK_BODY_TABLE = """
.. list-table::
   :header-rows: 1

   * - Style
     - Example
   * -
     -
"""

_SPANNING_TABLE = """
+------+------+
| a    | b    |
+------+------+
| spans both  |
+------+------+
"""


def test_table_segment_python_is_an_rst_simple_table():
    doctree = _parse(_SIMPLE_TABLE)
    assert seac._convert_node(doctree[0], _ctx()) == [
        (
            'directive',
            [
                '# =====  ===========',
                '# Style  Description',
                '# =====  ===========',
                '# `"-"`  Solid',
                '# =====  ===========',
            ],
        )
    ]


def test_table_segment_jupyter_is_a_markdown_table():
    doctree = _parse(_SIMPLE_TABLE)
    assert seac._convert_node(doctree[0], _ctx(fmt='jupyter')) == [
        (
            'directive',
            [
                '# | Style | Description |',
                '# | ----- | ----------- |',
                '# | `"-"` | Solid       |',
            ],
        )
    ]


def test_table_segment_caption_sits_above_the_table():
    doctree = _parse('.. list-table:: Line styles\n\n   * - one\n')
    kind, lines = seac._convert_node(doctree[0], _ctx())[0]
    assert kind == 'directive'
    assert lines[:2] == ['# Line styles', '#']


def test_table_segment_header_less_table_has_no_inner_border():
    doctree = _parse('.. list-table::\n\n   * - a\n     - b\n   * - c\n     - d\n')
    assert seac._convert_node(doctree[0], _ctx()) == [
        ('directive', ['# =  =', '# a  b', '# c  d', '# =  ='])
    ]


def test_table_segment_header_less_table_gets_a_blank_markdown_header():
    doctree = _parse('.. list-table::\n\n   * - a\n     - b\n')
    assert seac._convert_node(doctree[0], _ctx(fmt='jupyter')) == [
        ('directive', ['# |     |     |', '# | --- | --- |', '# | a   | b   |'])
    ]


def test_table_segment_image_only_column_is_dropped():
    doctree = _parse(_IMAGE_COLUMN_TABLE)
    _kind, lines = seac._convert_node(doctree[0], _ctx())[0]
    assert lines == ['# =====', '# Style', '# =====', '# Solid', '# =====']


def test_table_segment_blank_body_row_is_dropped_with_every_column_kept():
    doctree = _parse(_BLANK_BODY_TABLE)
    _kind, lines = seac._convert_node(doctree[0], _ctx())[0]
    assert lines == ['# =====  =======', '# Style  Example', '# =====  =======']


def test_table_segment_column_span_pads_with_empty_cells():
    doctree = _parse(_SPANNING_TABLE)
    _kind, lines = seac._convert_node(doctree[0], _ctx())[0]
    assert lines == ['# ==========  =', '# a           b', '# spans both', '# ==========  =']


def test_table_segment_markdown_escapes_a_pipe_in_a_cell():
    doctree = _parse('.. list-table::\n\n   * - ``a | b``\n')
    assert seac._convert_node(doctree[0], _ctx(fmt='jupyter')) == [
        ('directive', ['# |          |', '# | -------- |', r'# | `a \| b` |'])
    ]


def test_table_segment_list_in_a_cell_separates_items():
    doctree = _parse('.. list-table::\n\n   * - - first\n       - second\n')
    assert seac._convert_node(doctree[0], _ctx()) == [
        ('directive', ['# =============', '# first; second', '# ============='])
    ]


def test_table_segment_empty_table_returns_nothing():
    assert seac._convert_node(nodes.table(), _ctx()) == []


# ---------------------------------------------------------------------------
# _convert_admonition / _convert_node dispatch
# ---------------------------------------------------------------------------


def test_convert_node_note():
    doctree = _parse('.. note::\n\n   hello')
    assert seac._convert_node(doctree[0], _ctx(fmt='python')) == [
        ('directive', ['# NOTE:', '#     hello'])
    ]


def test_convert_node_note_jupyter_not_indented():
    # unlike .py, .ipynb content isn't indented under the label -- once
    # rendered as markdown, leading whitespace within a paragraph collapses
    # to nothing anyway
    doctree = _parse('.. note::\n\n   hello')
    assert seac._convert_node(doctree[0], _ctx(fmt='jupyter')) == [
        ('directive', ['# NOTE:', '# hello'])
    ]


def test_convert_node_seealso_always_dropped():
    node = addnodes.seealso()
    node += nodes.paragraph('', 'See X')
    assert seac._convert_node(node, _ctx()) == []


def test_convert_node_see_also_section_always_dropped():
    doctree = _parse('Intro\n-----\n\nintro\n\nSee Also\n--------\n\n>>> x = 1')
    see_also_section = doctree[1]
    assert seac._convert_node(see_also_section, _ctx()) == []


def test_convert_node_generic_admonition_uses_title():
    doctree = _parse('.. admonition:: Custom Title\n\n   body text')
    assert seac._convert_node(doctree[0], _ctx(fmt='python')) == [
        ('directive', ['# Custom Title:', '#     body text'])
    ]


def test_convert_node_generic_admonition_no_title_defaults_to_note():
    node = nodes.admonition()
    p = nodes.paragraph()
    p += nodes.Text('body')
    node += p
    assert seac._convert_node(node, _ctx(fmt='python')) == [
        ('directive', ['# NOTE:', '#     body'])
    ]


def test_convert_node_admonition_with_no_body_keeps_label():
    node = nodes.note()
    assert seac._convert_node(node, _ctx()) == [('directive', ['# NOTE:'])]


def test_convert_node_note_with_code_indents_text_not_code():
    # a doctest example inside a note: the surrounding prose is indented
    # under the label, but the code itself is left flush -- indenting it
    # would be invalid Python (it isn't actually nested inside anything)
    doctree = _parse('.. note::\n\n   See below.\n\n   >>> x = 1')
    assert seac._convert_node(doctree[0], _ctx(fmt='python')) == [
        ('directive', ['# NOTE:', '#     See below.', 'x = 1'])
    ]


def test_convert_node_skip_subtree_class():
    node = nodes.container(classes=['sd-dropdown'])
    p = nodes.paragraph()
    p += nodes.Text('hidden')
    node += p
    assert seac._convert_node(node, _ctx()) == []


def test_convert_node_drops_sphinx_tags_paragraph():
    # sphinx-tags' ".. tags:: load" compiles to a plain paragraph with
    # class "tags" -- site navigation, not documentation content
    node = nodes.paragraph(classes=['tags'])
    node += nodes.inline('', 'Tags: ')
    node += nodes.reference('', 'load', refuri='_tags/load.html')
    assert seac._convert_node(node, _ctx()) == []


def test_convert_node_ignored_type():
    doctree = _parse('.. image:: foo.png')
    assert seac._convert_node(doctree[0], _ctx()) == []


def test_convert_node_versionmodified():
    node = addnodes.versionmodified()
    p = nodes.paragraph()
    p += nodes.Text('Added in version 1.0.')
    node += p
    assert seac._convert_node(node, _ctx()) == [('text', ['# Added in version 1.0.'])]


def test_convert_node_container_recurses():
    # a block_quote is a pure structural wrapper -- no marker, no indent,
    # unlike bullet/enumerated lists (see _list_segment) which need both
    doctree = _parse('Intro\n\n   quoted text')
    segments = seac._convert_node(doctree[1], _ctx())
    assert segments == [('text', ['# quoted text'])]


def test_convert_node_empty_paragraph_returns_empty():
    assert seac._convert_node(nodes.paragraph(), _ctx()) == []


def test_convert_node_section_title_becomes_heading_and_children_recurse():
    # gallery mode: a "# %%" cell's own sibling section, nested one section
    # inside the page's own title section -- the common case, where the
    # cell heading's underline character differs from the page title's own
    page_section = nodes.section()
    section = nodes.section()
    section += nodes.title('', 'A subsection')
    section += nodes.paragraph('', 'prose here')
    code_block = nodes.literal_block('', 'x = 1')
    code_block['language'] = 'Python'
    section += code_block
    page_section += section

    assert seac._convert_node(section, _ctx()) == [
        ('directive', ['# A subsection', '# ------------']),
        ('text', ['# prose here']),
        ('code', ['x = 1']),
    ]


def test_convert_node_literal_block_dispatch():
    node = nodes.literal_block('', 'x = 1')
    node['language'] = 'python'

    assert seac._convert_node(node, _ctx()) == [('code', ['x = 1'])]


def test_convert_node_gallery_code_block_dispatch():
    # Unrecognized, this node falls through to the prose branch and the whole
    # example turns into comments -- leaving nothing the extension counts as
    # real code, and so no download link at all.
    node = _gallery_code_block(_token('x', 'n'), _token(' = '), _token('1', 'mi'))

    assert seac._convert_node(node, _ctx()) == [('code', ['x = 1'])]


def test_convert_node_gallery_code_block_script_out_still_skipped():
    # sphinx-gallery copies the original block's classes onto the node it
    # swaps in, so captured output it happened to rewrite stays excluded.
    node = _gallery_code_block(_token('3'))
    node['classes'] = ['sphx-glr-script-out']

    assert seac._convert_node(node, _ctx()) == []


# ---------------------------------------------------------------------------
# _has_real_code
# ---------------------------------------------------------------------------


def test_has_real_code_true():
    assert seac._has_real_code('x = 1\n')


def test_has_real_code_syntax_error():
    assert not seac._has_real_code('def (:\n')


def test_has_real_code_only_constant_expression():
    assert not seac._has_real_code('"just a comment string"\n')


def test_has_real_code_empty():
    assert not seac._has_real_code('')


# ---------------------------------------------------------------------------
# _span_from / _examples_spans
# ---------------------------------------------------------------------------


def test_span_from_stops_at_boundary():
    doctree = _parse('.. rubric:: Examples\n\ntext\n\n.. rubric:: Notes\n\nmore')
    end = seac._span_from(doctree, 1)
    assert end == 2  # only the paragraph, not the second rubric or beyond


def test_span_from_does_not_stop_at_see_also_rubric():
    doctree = _parse('.. rubric:: Examples\n\ntext\n\n.. rubric:: See Also\n\nmore')
    end = seac._span_from(doctree, 1)
    assert end == len(doctree.children)


def test_span_from_does_not_stop_at_see_also_section():
    # a hand-written "See Also\n--------" heading nests as its own section
    # rather than staying a flat sibling -- still shouldn't truncate the span
    doctree = _parse('.. rubric:: Examples\n\ntext\n\nSee Also\n--------\n\nmore')
    end = seac._span_from(doctree, 1)
    assert end == len(doctree.children)


def test_is_see_also_section_true():
    doctree = _parse('Intro\n-----\n\nintro text\n\nSee Also\n--------\n\nsome text')
    see_also_section = doctree[1]
    assert seac._is_see_also_section(see_also_section)


def test_is_see_also_section_false_for_other_heading():
    doctree = _parse('Intro\n-----\n\nintro text\n\nNotes\n-----\n\nsome text')
    other_section = doctree[1]
    assert not seac._is_see_also_section(other_section)


def test_is_see_also_type_true_for_seealso_admonition():
    assert seac._is_see_also_type(addnodes.seealso())


def test_is_see_also_type_false_for_other_admonition():
    assert not seac._is_see_also_type(nodes.note())


def test_span_from_runs_to_end_of_parent():
    doctree = _parse('.. rubric:: Examples\n\ntext one\n\ntext two')
    end = seac._span_from(doctree, 1)
    assert end == len(doctree.children)


def test_examples_spans_finds_multiple_headings():
    doctree = _parse('.. rubric:: Examples\n\ncode here')
    spans = seac._examples_spans(doctree)
    assert len(spans) == 1
    parent, start, _, _ = spans[0]
    assert parent is doctree
    assert start == 1


# ---------------------------------------------------------------------------
# _qualified_name_for
# ---------------------------------------------------------------------------


def test_qualified_name_for_desc_ancestor():
    desc = addnodes.desc()
    sig = addnodes.desc_signature(ids=['pkg.mod.func'])
    desc += sig
    content = addnodes.desc_content()
    heading = nodes.rubric()
    content += heading
    desc += content
    assert seac._qualified_name_for(heading, 'page', 1) == 'pkg.mod.func'


@pytest.mark.parametrize(('desc_id', 'expected'), [('pkg.mod.func', 'mod.func'), ('func', 'func')])
def test_download_stem_drops_top_level_package(desc_id: str, expected: str):
    desc = addnodes.desc()
    desc += addnodes.desc_signature(ids=[desc_id])
    content = addnodes.desc_content()
    heading = nodes.rubric()
    content += heading
    desc += content
    assert seac._download_stem(heading, 'page', 1) == expected


def test_download_stem_keeps_dotted_fallback_name():
    section = nodes.section()
    heading = nodes.rubric()
    section += heading
    assert seac._download_stem(heading, 'release.0.44', 1) == 'release.0.44-example-1'


def test_qualified_name_for_fallback_no_desc_ancestor():
    section = nodes.section()
    heading = nodes.rubric()
    section += heading
    assert seac._qualified_name_for(heading, 'mypage', 3) == 'mypage-example-3'


def test_qualified_name_for_desc_signature_without_ids_falls_back():
    desc = addnodes.desc()
    sig = addnodes.desc_signature()  # no ids set
    desc += sig
    content = addnodes.desc_content()
    heading = nodes.rubric()
    content += heading
    desc += content
    assert seac._qualified_name_for(heading, 'mypage', 2) == 'mypage-example-2'


def test_qualified_name_for_examples_section_sibling_of_desc():
    r"""A real ``Examples\n--------`` heading, not a bare rubric.

    Matches an actual numpydoc-rendered autosummary page: docutils can't
    nest a new section inside the non-sectioning ``desc_content`` a
    docstring's other fields render into, so it promotes "Examples" to a
    section of its own, sitting as a *sibling* of the object's ``desc`` --
    not an ancestor of the heading the way the plain-rubric case above is.
    Confirmed against a real pyvista build, where this exact structure
    produced a nonsensical ``<docname>-example-1`` header for a page that
    unambiguously documents one function.
    """
    page_section = nodes.section()
    page_section += nodes.title('', 'download_bunny')
    desc = addnodes.desc()
    desc += addnodes.desc_signature(ids=['pyvista.examples.downloads.download_bunny'])
    page_section += desc
    examples_section = nodes.section()
    heading = nodes.title('', 'Examples')
    examples_section += heading
    page_section += examples_section

    assert (
        seac._qualified_name_for(heading, 'page', 1) == 'pyvista.examples.downloads.download_bunny'
    )


def test_qualified_name_for_examples_section_sibling_no_desc_falls_back():
    # a promoted sibling section with nothing resembling a desc anywhere
    # nearby -- e.g. a plain prose page's own "Examples\n--------" heading
    page_section = nodes.section()
    page_section += nodes.title('', 'Some Guide Page')
    examples_section = nodes.section()
    heading = nodes.title('', 'Examples')
    examples_section += heading
    page_section += examples_section

    assert seac._qualified_name_for(heading, 'mypage', 4) == 'mypage-example-4'


# ---------------------------------------------------------------------------
# _header_segment
# ---------------------------------------------------------------------------


def test_header_title_format():
    assert seac._header_title('pyvista.read') == 'Examples from pyvista.read'


# ---------------------------------------------------------------------------
# _title_underline_segment
# ---------------------------------------------------------------------------

# The full level -> underline character convention, for .py -- same
# sequence Sphinx's own documentation uses for sections through
# sub-paragraphs.
_LEVEL_UNDERLINE_CHARS = {1: '=', 2: '-', 3: '~', 4: '^', 5: '"', 6: "'"}


@pytest.mark.parametrize('level', [1, 2, 3, 4, 5, 6])
def test_title_underline_segment_python_uses_level_specific_underline(level):
    kind, lines = seac._title_underline_segment('A Title', level, 'python')
    assert kind == 'directive'
    char = _LEVEL_UNDERLINE_CHARS[level]
    assert lines == ['# A Title', '# ' + char * len('A Title')]


@pytest.mark.parametrize('level', [1, 2, 3, 4, 5, 6])
def test_title_underline_segment_jupyter_always_uses_atx(level):
    kind, lines = seac._title_underline_segment('A Title', level, 'jupyter')
    assert kind == 'directive'
    assert lines == [f'# {"#" * level} A Title']


def test_title_underline_segment_python_level_beyond_6_clamped():
    kind, lines = seac._title_underline_segment('A Title', 9, 'python')
    assert kind == 'directive'
    assert lines == ['# A Title', "# '''''''"]


def test_title_underline_segment_jupyter_level_beyond_6_clamped():
    kind, lines = seac._title_underline_segment('A Title', 9, 'jupyter')
    assert kind == 'directive'
    assert lines == ['# ###### A Title']


# ---------------------------------------------------------------------------
# _heading_level
# ---------------------------------------------------------------------------


def test_heading_level_one_section_deep_is_level_2():
    page_section = nodes.section()
    section = nodes.section()
    title = nodes.title('', 'A subsection')
    section += title
    page_section += section
    assert seac._heading_level(title) == 2


def test_heading_level_two_sections_deep_is_3():
    page_section = nodes.section()
    section = nodes.section()
    subsection = nodes.section()
    title = nodes.title('', 'A sub-subsection')
    subsection += title
    section += subsection
    page_section += section
    assert seac._heading_level(title) == 3


def test_heading_level_clamped_to_6():
    current = nodes.section()
    for _ in range(8):
        nested = nodes.section()
        current += nested
        current = nested
    title = nodes.title('', 'Very deeply nested')
    current += title
    assert seac._heading_level(title) == 6


def test_heading_level_not_nested_under_anything_is_level_1():
    # a section reusing the enclosing document's own top-level underline
    # character starts a new section at that same level, per RST -- rather
    # than nesting under whatever section precedes it
    section = nodes.section()
    title = nodes.title('', 'A reused-level heading')
    section += title
    assert seac._heading_level(title) == 1


def test_heading_level_reused_top_level_char_then_nested_subsection():
    # e.g. two page-level sections back to back, the second with its own
    # nested subsection -- the subsection is level 2 relative to *its own*
    # enclosing section, not to whatever came before it
    top_level_section = nodes.section()
    nested_section = nodes.section()
    title = nodes.title('', 'Nested under the second section')
    nested_section += title
    top_level_section += nested_section
    assert seac._heading_level(title) == 2


def _nest_title_one_deep(text: str) -> nodes.title:
    # nested one section inside a page's own title section -- the common
    # case for a gallery sibling section's heading
    page_section = nodes.section()
    section = nodes.section()
    title = nodes.title('', text)
    section += title
    page_section += section
    return title


def test_convert_node_title_uses_underline_treatment():
    title = _nest_title_one_deep('A subsection')
    assert seac._convert_node(title, _ctx(fmt='python')) == [
        ('directive', ['# A subsection', '# ------------'])
    ]


def test_convert_node_title_one_deep_jupyter_uses_atx():
    title = _nest_title_one_deep('A subsection')
    assert seac._convert_node(title, _ctx(fmt='jupyter')) == [('directive', ['# ## A subsection'])]


def test_convert_node_title_not_nested_uses_level_1():
    section = nodes.section()
    title = nodes.title('', 'A subsection')
    section += title
    assert seac._convert_node(title, _ctx(fmt='python')) == [
        ('directive', ['# A subsection', '# ============'])
    ]


def test_convert_node_title_not_nested_jupyter_uses_atx():
    section = nodes.section()
    title = nodes.title('', 'A subsection')
    section += title
    assert seac._convert_node(title, _ctx(fmt='jupyter')) == [('directive', ['# # A subsection'])]


def _nest_title_three_deep(text: str) -> nodes.title:
    # e.g. a "# %%" cell's own heading nested inside another sibling
    # section's heading, rather than directly under the page's own title
    page_section = nodes.section()
    section = nodes.section()
    subsection = nodes.section()
    title = nodes.title('', text)
    subsection += title
    section += subsection
    page_section += section
    return title


def test_convert_node_title_two_sections_deep_python_uses_tilde():
    title = _nest_title_three_deep('A sub-subsection')
    assert seac._convert_node(title, _ctx(fmt='python')) == [
        ('directive', ['# A sub-subsection', '# ~~~~~~~~~~~~~~~~'])
    ]


def test_convert_node_title_two_sections_deep_jupyter_uses_atx():
    title = _nest_title_three_deep('A sub-subsection')
    assert seac._convert_node(title, _ctx(fmt='jupyter')) == [
        ('directive', ['# ### A sub-subsection'])
    ]


def test_convert_node_empty_title_returns_empty():
    assert seac._convert_node(nodes.title(), _ctx()) == []


# ---------------------------------------------------------------------------
# _footer_segment
# ---------------------------------------------------------------------------


def _footer_app(*, base_url: str | None = None) -> Mock:
    """Build a minimal mocked Sphinx app, sufficient for ``_footer_segment``."""
    app = Mock()
    app.config.html_baseurl = base_url
    app.builder.get_target_uri.side_effect = lambda d: f'{d}.html'
    return app


def test_footer_segment_none_returns_empty():
    assert seac._footer_segment(None, 'python', _footer_app(), 'page') == []


def test_footer_segment_empty_string_returns_empty():
    assert seac._footer_segment('', 'python', _footer_app(), 'page') == []


_FOOTER_SEP_LINE = f'# {seac._FOOTER_SEPARATOR}'


def test_footer_segment_starts_with_the_separator():
    segments = seac._footer_segment('Generated file.', 'python', _footer_app(), 'page')
    assert segments[0][1][0] == _FOOTER_SEP_LINE


def test_footer_segment_plain_text_single_line():
    # no RST markup at all -- the common case for a custom footer
    segments = seac._footer_segment('Generated file.', 'python', _footer_app(), 'page')
    assert segments == [('directive', [_FOOTER_SEP_LINE, '# Generated file.'])]


def test_footer_segment_plain_text_multiline_becomes_one_comment_per_line():
    # a single newline (no blank line) stays one RST paragraph, with the
    # line break preserved in its text
    segments = seac._footer_segment('line one\nline two', 'python', _footer_app(), 'page')
    kind, lines = segments[0]
    assert kind == 'directive'
    assert lines == [_FOOTER_SEP_LINE, '# line one', '# line two']


def test_footer_segment_blank_line_separated_paragraphs_both_kept():
    segments = seac._footer_segment('first\n\nsecond', 'python', _footer_app(), 'page')
    kind, lines = segments[0]
    assert kind == 'directive'
    assert lines == [_FOOTER_SEP_LINE, '# first', '# second']


def test_footer_segment_bare_url_recognized_by_docutils_natively():
    # no custom regex needed for this: docutils' standard RST parser
    # already auto-recognizes a bare http(s) URL as a hyperlink on its own.
    # There's no custom link text here though, so it's still shown as both
    # the label and the target -- an RST hyperlink with its own text (the
    # tests above) reads better, which is why _DEFAULT_FOOTER uses one.
    footer = 'https://example.com/issues'
    _kind, lines = seac._footer_segment(footer, 'jupyter', _footer_app(), 'page')[0]
    assert lines == [
        _FOOTER_SEP_LINE,
        '# [https://example.com/issues](https://example.com/issues)',
    ]


def test_footer_segment_link_mid_sentence_in_python_stays_inline():
    # a footer link doesn't force its own line -- a link sitting
    # mid-sentence keeps reading as one line
    footer = 'See https://example.com/issues for details.'
    _kind, lines = seac._footer_segment(footer, 'python', _footer_app(), 'page')[0]
    assert lines == [
        _FOOTER_SEP_LINE,
        '# See https://example.com/issues https://example.com/issues for details.',
    ]


def test_footer_segment_rst_hyperlink_python_shows_text_and_url():
    # rendered with in_footer=True -- reuses the same resolve/render
    # machinery as "See Also", just without its own-line wrapping
    footer = '`Report issues <https://example.com/issues>`_'
    _kind, lines = seac._footer_segment(footer, 'python', _footer_app(), 'page')[0]
    assert lines == [_FOOTER_SEP_LINE, '# Report issues https://example.com/issues']


def test_footer_segment_rst_hyperlink_jupyter_becomes_clickable_link():
    footer = '`Report issues <https://example.com/issues>`_'
    _kind, lines = seac._footer_segment(footer, 'jupyter', _footer_app(), 'page')[0]
    assert lines == [_FOOTER_SEP_LINE, '# [Report issues](https://example.com/issues)']


def test_footer_segment_default_footer_python():
    lines = seac._footer_segment(seac._DEFAULT_FOOTER, 'python', _footer_app(), 'page')[0][1]
    assert lines == [
        _FOOTER_SEP_LINE,
        '# Generated by sphinx-examples-as-code https://github.com/pyvista/sphinx-examples-as-code',
    ]


def test_footer_segment_default_footer_jupyter_links_clickable():
    lines = seac._footer_segment(seac._DEFAULT_FOOTER, 'jupyter', _footer_app(), 'page')[0][1]
    line0 = '# Generated by [sphinx-examples-as-code](https://github.com/pyvista/sphinx-examples-as-code)'
    assert lines == [_FOOTER_SEP_LINE, line0]
    # the repo name is a real link, not just inline code with no link at all
    assert '`sphinx-examples-as-code`' not in ''.join(lines)


# ---------------------------------------------------------------------------
# _write_python_script / _make_download_node
# ---------------------------------------------------------------------------


def test_write_python_script_writes_file_with_32_char_digest(tmp_path: Path):
    app = _mock_app(tmp_path)
    rel_path = seac._write_python_script(app, 'pkg.func', 'x = 1\n')
    digest, filename = rel_path.split('/')
    assert len(digest) == 32
    assert filename == 'pkg_func.py'
    assert (tmp_path / '_downloads' / digest / filename).read_text() == 'x = 1\n'


def test_write_python_script_empty_name_fallback(tmp_path: Path):
    app = _mock_app(tmp_path)
    rel_path = seac._write_python_script(app, '', 'x = 1\n')
    assert rel_path.endswith('/example.py')


def test_export_downloads_copies_per_format_and_warns_on_clash(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    app = _mock_app(tmp_path)
    first = seac._write_python_script(app, 'read', 'x = 1\n')
    notebook = seac._write_jupyter_notebook(app, 'read', {'cells': []})
    second = seac._write_python_script(app, 'read', 'x = 2\n')
    folder = tmp_path / 'exported'
    seac._reset_exports(app)

    entries = [('Python', first), ('Jupyter', notebook)]
    seac._export_downloads(app, 'api/a', ['jupyter', 'python'], entries, folder)
    assert (folder / 'python' / 'api' / 'read.py').read_text() == 'x = 1\n'
    assert (folder / 'jupyter' / 'api' / 'read.ipynb').is_file()
    assert 'replaces' not in caplog.text

    seac._export_downloads(app, 'api/b', ['python'], [('Python', second)], folder)
    assert (folder / 'python' / 'api' / 'read.py').read_text() == 'x = 2\n'
    assert f'Download {second} replaces {first}' in caplog.text

    seac._reset_exports(app)
    assert not seac._EXPORTED


def test_make_download_node_single_entry():
    node = seac._make_download_node([('Download Python script', 'abc123/foo.py')])
    assert isinstance(node, nodes.paragraph)

    reference = node.children[0]
    assert isinstance(reference, addnodes.download_reference)
    assert reference['filename'] == 'abc123/foo.py'
    assert reference.astext() == 'Download Python script'


def test_make_download_node_multiple_entries_separated():
    node = seac._make_download_node(
        [
            ('Download Python script', 'abc123/foo.py'),
            ('Download Jupyter notebook', 'def456/foo.ipynb'),
        ]
    )
    assert len(node.children) == 3  # reference, separator text, reference
    assert isinstance(node.children[0], addnodes.download_reference)
    assert node.children[1].astext() == ' | '
    assert isinstance(node.children[2], addnodes.download_reference)
    assert node.children[2]['filename'] == 'def456/foo.ipynb'


# ---------------------------------------------------------------------------
# _strip_comment_prefix / _segments_to_cells / _cell_source / _build_notebook
# ---------------------------------------------------------------------------


def test_strip_comment_prefix_with_space():
    assert seac._strip_comment_prefix('# hello') == 'hello'


def test_strip_comment_prefix_bare_hash():
    assert seac._strip_comment_prefix('#') == ''


def test_strip_comment_prefix_no_space_after_hash():
    assert seac._strip_comment_prefix('#hello') == 'hello'


def test_segments_to_cells_groups_by_kind():
    segments = [
        ('directive', ['# Examples from x', '# --------------']),
        ('text', ['# prose here']),
        ('code', ['import sys']),
        ('code', ['x = 1']),
    ]
    cells = seac._segments_to_cells(segments)
    assert cells == [
        ('markdown', ['Examples from x', '--------------', '', 'prose here']),
        ('code', ['import sys', '', 'x = 1']),
    ]


def test_segments_to_cells_empty_input():
    assert seac._segments_to_cells([]) == []


def test_segments_to_cells_skips_empty_lines_segment():
    # a segment with no lines at all (e.g. a no-op admonition) shouldn't
    # start a new cell or otherwise affect grouping
    segments = [
        ('text', ['# prose']),
        ('text', []),
        ('code', ['x = 1']),
    ]
    cells = seac._segments_to_cells(segments)
    assert cells == [
        ('markdown', ['prose']),
        ('code', ['x = 1']),
    ]


def test_cell_source_code_no_hard_break():
    assert seac._cell_source(['a', 'b', 'c'], 'code') == ['a\n', 'b\n', 'c']


def test_cell_source_markdown_adds_hard_break():
    assert seac._cell_source(['a', 'b', 'c'], 'markdown') == ['a  \n', 'b  \n', 'c  ']


def test_cell_source_markdown_blank_line_no_hard_break():
    # a genuinely blank line stays blank -- adding trailing spaces there
    # wouldn't be a meaningful hard break, just stray whitespace
    assert seac._cell_source(['a', '', 'b'], 'markdown') == ['a  \n', '\n', 'b  ']


def test_cell_source_markdown_fenced_block_no_hard_break():
    lines = ['a', '```bash', 'cmd', '', 'more', '```', 'b']
    assert seac._cell_source(lines, 'markdown') == [
        'a  \n',
        '```bash\n',
        'cmd\n',
        '\n',
        'more\n',
        '```\n',
        'b  ',
    ]


def test_cell_source_markdown_backtick_led_prose_is_not_a_fence():
    lines = ['```a``` starts a sentence', 'b', 'c']
    assert seac._cell_source(lines, 'markdown') == [
        '```a``` starts a sentence  \n',
        'b  \n',
        'c  ',
    ]


def test_cell_source_markdown_indented_fence():
    lines = ['   ```text', 'cmd', '   ```', 'b']
    assert seac._cell_source(lines, 'markdown') == ['   ```text\n', 'cmd\n', '   ```\n', 'b  ']


def test_cell_source_empty():
    assert seac._cell_source([], 'code') == []


def test_build_notebook_structure():
    cells = [('markdown', ['# Title']), ('code', ['x = 1'])]
    notebook = seac._build_notebook(cells)
    assert notebook['nbformat'] == 4
    assert notebook['nbformat_minor'] == 5
    assert len(notebook['cells']) == 2
    assert notebook['cells'][0]['cell_type'] == 'markdown'
    assert notebook['cells'][0]['id'] == 'cell-0'
    assert 'execution_count' not in notebook['cells'][0]
    assert notebook['cells'][1]['cell_type'] == 'code'
    assert notebook['cells'][1]['execution_count'] is None
    assert notebook['cells'][1]['outputs'] == []
    assert notebook['cells'][1]['id'] == 'cell-1'


def test_build_notebook_valid_nbformat():
    nbformat = pytest.importorskip('nbformat')
    cells = [('markdown', ['# Title']), ('code', ['import sys'])]
    notebook = seac._build_notebook(cells)
    node = nbformat.from_dict(notebook)
    nbformat.validate(node)  # raises if invalid


@pytest.mark.parametrize(
    ('name', 'fmt', 'expected'),
    [
        ('ImageDataFilters.resample', 'marimo', 'ImageDataFilters_resample_marimo.py'),
        ('plot_vtk9.4', 'python', 'plot_vtk9_4.py'),
        ('', 'jupyter', 'example.ipynb'),
    ],
)
def test_download_filename(name: str, fmt: str, expected: str):
    assert seac._download_filename(name, fmt) == expected


# ---------------------------------------------------------------------------
# _write_jupyter_notebook
# ---------------------------------------------------------------------------


def test_write_jupyter_notebook_writes_valid_json(tmp_path: Path):
    app = _mock_app(tmp_path)
    notebook = seac._build_notebook([('code', ['x = 1'])])
    rel_path = seac._write_jupyter_notebook(app, 'pkg.func', notebook)
    digest, filename = rel_path.split('/')
    assert len(digest) == 32
    assert filename == 'pkg_func.ipynb'
    written = (tmp_path / '_downloads' / digest / filename).read_text()
    assert json.loads(written) == notebook


# ---------------------------------------------------------------------------
# _process_span / _process_doctree / setup
# ---------------------------------------------------------------------------


def _mock_app(tmp_path: Path, base_url: str | None = None) -> Mock:
    """Build a mocked Sphinx app that writes downloads under ``tmp_path``."""
    app = Mock(outdir=str(tmp_path))
    app.config.html_baseurl = base_url
    app.builder.get_target_uri.side_effect = lambda docname: f'{docname}.html'
    return app


def _build_examples_doctree(rst: str):
    doctree = _parse(rst)
    heading = doctree[0]
    parent = heading.parent
    start = parent.index(heading) + 1
    end = seac._span_from(parent, start)
    return doctree, parent, start, end, heading


def test_build_segments_bare_rubric_see_also_and_everything_after_dropped():
    _doctree, parent, start, end, _heading = _build_examples_doctree(
        '.. rubric:: Examples\n\n>>> x = 1\n\n.. rubric:: See Also\n\n>>> y = 2'
    )
    nodes_in_span = list(parent.children[start:end])
    segments = seac._build_segments(nodes_in_span, _ctx())
    assert segments == [('code', ['x = 1'])]


def test_process_span_no_code_no_download(tmp_path: Path):
    app = _mock_app(tmp_path)
    _doctree, parent, start, end, heading = _build_examples_doctree(
        '.. rubric:: Examples\n\njust prose, no code'
    )
    original_len = len(parent.children)
    seac._process_span(
        app,
        'page',
        parent,
        start,
        end,
        heading,
        1,
        'bottom',
        ['python', 'jupyter'],
        None,
        seac._DEFAULT_LINK_LABELS,
    )
    assert len(parent.children) == original_len


def test_process_span_links_notebook_title_to_page(tmp_path: Path):
    app = _mock_app(tmp_path, 'https://docs.example.com/')
    _, parent, start, end, heading = _build_examples_doctree('.. rubric:: Examples\n\n>>> x = 1')
    seac._process_span(
        app,
        'api/page',
        parent,
        start,
        end,
        heading,
        1,
        'bottom',
        ['python', 'jupyter'],
        None,
        seac._DEFAULT_LINK_LABELS,
    )
    (nb_path,) = tmp_path.rglob('*.ipynb')
    title = json.loads(nb_path.read_text(encoding='utf-8'))['cells'][0]['source'][0].rstrip()
    assert title == '# Examples from [page-example-1](https://docs.example.com/api/page.html)'
    (python_path,) = tmp_path.rglob('*.py')
    assert python_path.read_text(encoding='utf-8').startswith('# Examples from page-example-1\n')


def test_process_span_code_segment_but_not_real_code(tmp_path: Path):
    # a doctest block containing only a comment line: has a 'code' segment
    # (it matched the >>> prompt), but ast.parse finds no real statements
    app = _mock_app(tmp_path)
    _, parent, start, end, heading = _build_examples_doctree(
        '.. rubric:: Examples\n\n>>> # just a comment'
    )
    original_len = len(parent.children)
    seac._process_span(
        app,
        'page',
        parent,
        start,
        end,
        heading,
        1,
        'bottom',
        ['python', 'jupyter'],
        None,
        seac._DEFAULT_LINK_LABELS,
    )
    assert len(parent.children) == original_len


def test_process_span_inserts_at_bottom(tmp_path: Path):
    app = _mock_app(tmp_path)
    _doctree, parent, start, end, heading = _build_examples_doctree(
        '.. rubric:: Examples\n\n>>> x = 1'
    )
    seac._process_span(
        app,
        'page',
        parent,
        start,
        end,
        heading,
        1,
        'bottom',
        ['python', 'jupyter'],
        None,
        seac._DEFAULT_LINK_LABELS,
    )
    assert isinstance(parent.children[end], nodes.paragraph)


def test_process_span_inserts_at_top(tmp_path: Path):
    app = _mock_app(tmp_path)
    _doctree, parent, start, end, heading = _build_examples_doctree(
        '.. rubric:: Examples\n\n>>> x = 1'
    )
    seac._process_span(
        app,
        'page',
        parent,
        start,
        end,
        heading,
        1,
        'top',
        ['python', 'jupyter'],
        None,
        seac._DEFAULT_LINK_LABELS,
    )
    assert isinstance(parent.children[start], nodes.paragraph)


def test_process_span_never_pulls_in_see_also_outside_the_span(tmp_path: Path):
    # numpydoc's own "See Also" field sits before "Examples", outside the
    # normal span -- _process_span never reaches outside the span for
    # anything, so it's left untouched rather than folded into the output
    app = _mock_app(tmp_path)
    doctree = _parse('.. rubric:: Examples\n\n>>> x = 1')
    seealso_node = addnodes.seealso()
    seealso_node += nodes.paragraph('', 'related info')
    doctree.insert(0, seealso_node)

    heading = doctree[1]
    parent = heading.parent
    start = parent.index(heading) + 1
    end = seac._span_from(parent, start)

    seac._process_span(
        app,
        'page',
        parent,
        start,
        end,
        heading,
        1,
        'bottom',
        ['python'],
        None,
        seac._DEFAULT_LINK_LABELS,
    )

    written = next((tmp_path / '_downloads').rglob('*.py'))
    content = written.read_text()
    assert '# SEE ALSO:' not in content
    assert 'related info' not in content


def test_process_span_appends_footer_with_blank_line_before(tmp_path: Path):
    app = _mock_app(tmp_path)
    _doctree, parent, start, end, heading = _build_examples_doctree(
        '.. rubric:: Examples\n\n>>> x = 1'
    )
    seac._process_span(
        app,
        'page',
        parent,
        start,
        end,
        heading,
        1,
        'bottom',
        ['python'],
        'Generated footer text.',
        seac._DEFAULT_LINK_LABELS,
    )

    written = next((tmp_path / '_downloads').rglob('*.py'))
    lines = written.read_text().splitlines()
    sep_idx = lines.index(_FOOTER_SEP_LINE)
    assert lines[sep_idx - 1] == ''  # blank line before the footer's separator
    assert lines[sep_idx + 1] == '# Generated footer text.'


def test_process_span_no_footer_configured_omits_it(tmp_path: Path):
    app = _mock_app(tmp_path)
    _doctree, parent, start, end, heading = _build_examples_doctree(
        '.. rubric:: Examples\n\n>>> x = 1'
    )
    seac._process_span(
        app,
        'page',
        parent,
        start,
        end,
        heading,
        1,
        'bottom',
        ['python'],
        None,
        seac._DEFAULT_LINK_LABELS,
    )

    written = next((tmp_path / '_downloads').rglob('*.py'))
    assert 'Generated' not in written.read_text()


def test_process_span_footer_in_notebook_is_linkified(tmp_path: Path):
    app = _mock_app(tmp_path)
    _doctree, parent, start, end, heading = _build_examples_doctree(
        '.. rubric:: Examples\n\n>>> x = 1'
    )
    seac._process_span(
        app,
        'page',
        parent,
        start,
        end,
        heading,
        1,
        'bottom',
        ['jupyter'],
        'Report to https://example.com/issues',
        seac._DEFAULT_LINK_LABELS,
    )

    written = next((tmp_path / '_downloads').rglob('*.ipynb'))
    notebook = json.loads(written.read_text())
    all_source = ''.join(''.join(cell['source']) for cell in notebook['cells'])
    assert '[https://example.com/issues](https://example.com/issues)' in all_source


@pytest.mark.parametrize(
    ('formats', 'expected_extensions'),
    [
        (['python'], ['.py']),
        (['jupyter'], ['.ipynb']),
        (['python', 'jupyter'], ['.py', '.ipynb']),
        (['jupyter', 'python'], ['.py', '.ipynb']),  # canonical order regardless of config order
        (['marimo'], ['_marimo.py']),
        (['marimo', 'python', 'jupyter'], ['.py', '.ipynb', '_marimo.py']),
        ([], []),
    ],
)
def test_process_span_respects_formats_config(
    tmp_path: Path, formats: list[str], expected_extensions: list[str]
):
    app = _mock_app(tmp_path)
    _doctree, parent, start, end, heading = _build_examples_doctree(
        '.. rubric:: Examples\n\n>>> x = 1'
    )
    original_len = len(parent.children)
    seac._process_span(
        app,
        'page',
        parent,
        start,
        end,
        heading,
        1,
        'bottom',
        formats,
        None,
        seac._DEFAULT_LINK_LABELS,
    )

    if not expected_extensions:
        assert len(parent.children) == original_len
        return

    download_paragraph = parent.children[end]
    references = [
        c for c in download_paragraph.children if isinstance(c, addnodes.download_reference)
    ]
    assert len(references) == len(expected_extensions)
    for reference, ext in zip(references, expected_extensions, strict=True):
        assert reference['filename'].endswith(ext)


@pytest.mark.parametrize(
    ('source', 'expected'),
    [
        (['from __future__ import annotations\n', 'x = 1'], ['x = 1']),
        (
            ['from __future__ import (\n', '    annotations,\n', ')\n', 'x = 1'],
            ['x = 1'],
        ),
        (['x = 1\n', 'from __future__ import annotations'], ['x = 1\n']),
        (['%matplotlib inline\n', 'from __future__ import annotations'], None),
        (['from __future__ import annotations; x = 1\n', 'print(x)'], None),
    ],
)
def test_drop_future_imports(source: list[str], expected: list[str] | None):
    assert seac._drop_future_imports(source) == (source if expected is None else expected)


def test_process_span_custom_link_labels_used_in_download_node(tmp_path: Path):
    app = _mock_app(tmp_path)
    _doctree, parent, start, end, heading = _build_examples_doctree(
        '.. rubric:: Examples\n\n>>> x = 1'
    )
    custom_labels = {'python': 'Get the script', 'jupyter': 'Get the notebook'}
    seac._process_span(
        app,
        'page',
        parent,
        start,
        end,
        heading,
        1,
        'bottom',
        ['python', 'jupyter'],
        None,
        custom_labels,
    )

    text = parent.children[end].astext()
    assert 'Get the script' in text
    assert 'Get the notebook' in text
    assert 'Download Python script' not in text


def test_process_doctree_skips_when_no_download_support():
    app = Mock()
    app.builder.download_support = False
    doctree = _parse('.. rubric:: Examples\n\n>>> x = 1')
    original = doctree.pformat()
    seac._process_doctree(app, doctree, 'page')
    assert doctree.pformat() == original


@pytest.mark.parametrize(
    ('position', 'expected_index'),
    [('top', 1), ('bottom', 2)],
)
def test_process_doctree_processes_spans(tmp_path: Path, position: str, expected_index: int):
    app = _mock_app(tmp_path)
    app.builder.download_support = True
    app.config.sphinx_examples_as_code_conf = {
        'link_position': position,
        'formats': ['python', 'jupyter'],
        'gallery_downloads': False,
        'footer': None,
        'link_labels': seac._DEFAULT_LINK_LABELS,
        'script_metadata': False,
        'export_dir': None,
    }

    doctree = _parse('.. rubric:: Examples\n\n>>> x = 1')

    seac._process_doctree(app, doctree, 'page')

    assert isinstance(doctree[expected_index], nodes.paragraph)
    assert isinstance(doctree[expected_index][0], addnodes.download_reference)


@pytest.mark.parametrize(
    ('gallery_downloads', 'doctree_factory', 'source'),
    [
        (True, lambda: _build_gallery_doctree(), 'gallery'),
        (False, lambda: _parse('.. rubric:: Examples\n\n>>> x = 1'), 'docstrings'),
    ],
)
def test_process_doctree_exports_by_source(
    tmp_path: Path, gallery_downloads: bool, doctree_factory, source: str
):
    app = Mock(outdir=str(tmp_path / 'html'), confdir=str(tmp_path / 'src'))
    app.config.html_baseurl = None
    app.builder.download_support = True
    app.config.sphinx_examples_as_code_conf = {
        **seac._CONF_DEFAULTS,
        'formats': ['python'],
        'gallery_downloads': gallery_downloads,
        'footer': None,
        'export_dir': '../exported',
        'export_sources': list(seac._SOURCE_ORDER),
    }
    seac._reset_exports(app)

    seac._process_doctree(app, doctree_factory(), 'examples/plot_minimal')

    exported = tmp_path / 'exported'
    assert [p.relative_to(exported).parts[:3] for p in exported.rglob('*.py')] == [
        (source, 'python', 'examples')
    ]


def test_setup_registers_connect_and_config():
    app = Mock()
    result = seac.setup(app)
    app.connect.assert_any_call('builder-inited', seac._reset_exports)
    app.connect.assert_any_call('doctree-resolved', seac._process_doctree)
    app.connect.assert_any_call('config-inited', seac._finalize_conf)
    app.connect.assert_any_call('config-inited', seac._disable_gallery_notebooks, priority=5)
    app.add_config_value.assert_called_once_with('sphinx_examples_as_code_conf', {}, 'env')
    assert result['version'] == seac.__version__
    assert result['parallel_read_safe'] is True
    assert result['parallel_write_safe'] is True


# ---------------------------------------------------------------------------
# sphinx-gallery integration (sphinx_examples_as_code_conf['gallery_downloads'])
#
# Node shapes below mirror a real sphinx-gallery build, confirmed by
# building one with sphinx-gallery installed and dumping its doctree --
# see e.g. ``language='Python'`` (capitalized), the download-link note
# sitting *outside* the page's section, and the footer/timing/signature
# nested at the end of it.
# ---------------------------------------------------------------------------


def _gallery_note() -> nodes.note:
    note = nodes.note(classes=[seac._GALLERY_NOTE_CLASS])
    note += nodes.paragraph('', 'Go to the end to download the full example code.')
    return note


def _gallery_footer() -> nodes.container:
    footer = nodes.container(classes=[seac._GALLERY_FOOTER_CLASS, 'sphx-glr-footer-example'])
    footer += nodes.container(classes=['sphx-glr-download', 'sphx-glr-download-python'])
    return footer


def _gallery_timing() -> nodes.paragraph:
    timing = nodes.paragraph(classes=[seac._GALLERY_TIMING_CLASS])
    timing += nodes.strong('', 'Total running time of the script:')
    return timing


def _gallery_signature() -> nodes.paragraph:
    signature = nodes.paragraph(classes=[seac._GALLERY_SIGNATURE_CLASS])
    signature += nodes.reference(
        '', 'Gallery generated by Sphinx-Gallery', refuri='https://sphinx-gallery.github.io'
    )
    return signature


def _gallery_output_block() -> nodes.literal_block:
    output = nodes.literal_block('', '2', classes=['sphx-glr-script-out'])
    output['language'] = 'none'
    return output


def _build_gallery_doctree(*, with_code: bool = True, with_title: bool = True) -> nodes.document:
    """Build a doctree shaped like a real sphinx-gallery page."""
    doctree = _parse('')
    doctree += _gallery_note()  # a sibling of the section, not nested inside it

    section = nodes.section(classes=['sphx-glr-example-title'], ids=['ex'])
    if with_title:
        section += nodes.title('', 'An example')
    section += nodes.paragraph('', 'Some intro text.')
    if with_code:
        code_block = nodes.literal_block('', 'x = 1')
        code_block['language'] = 'Python'
        section += code_block
        section += _gallery_output_block()
    section += _gallery_timing()
    section += _gallery_footer()
    section += _gallery_signature()
    doctree += section
    return doctree


def test_strip_gallery_furniture_removes_note_and_footer():
    doctree = _build_gallery_doctree()
    assert seac._strip_gallery_furniture(doctree) is True

    remaining_classes = {
        cls
        for node in doctree.findall()
        for cls in getattr(node, 'get', lambda *_a: [])('classes', [])
    }
    assert seac._GALLERY_NOTE_CLASS not in remaining_classes
    assert seac._GALLERY_FOOTER_CLASS not in remaining_classes


def test_strip_gallery_furniture_keeps_timing_and_signature():
    # unlike the note/footer, these stay on the rendered page -- they're
    # only excluded from the *generated* file, via _SKIP_SUBTREE_CLASSES
    doctree = _build_gallery_doctree()
    seac._strip_gallery_furniture(doctree)

    remaining_classes = {
        cls
        for node in doctree.findall()
        for cls in getattr(node, 'get', lambda *_a: [])('classes', [])
    }
    assert seac._GALLERY_TIMING_CLASS in remaining_classes
    assert seac._GALLERY_SIGNATURE_CLASS in remaining_classes


def test_strip_gallery_furniture_leaves_the_rest_untouched():
    doctree = _build_gallery_doctree()
    seac._strip_gallery_furniture(doctree)
    section = next(doctree.findall(nodes.section))
    assert section[0].astext() == 'An example'
    assert any(isinstance(n, nodes.literal_block) for n in section.children)


def test_strip_gallery_furniture_not_a_gallery_page_returns_false():
    doctree = _parse('Some ordinary page\n\nwith a paragraph.')
    original = doctree.pformat()
    assert seac._strip_gallery_furniture(doctree) is False
    assert doctree.pformat() == original  # nothing removed


def test_convert_node_drops_gallery_output_block():
    # sphx-glr-script-out is captured stdout, not documentation -- same
    # treatment as doctest output, via the generic skip-subtree mechanism.
    assert seac._convert_node(_gallery_output_block(), _ctx()) == []


def test_convert_node_drops_gallery_timing_block():
    assert seac._convert_node(_gallery_timing(), _ctx()) == []


def test_convert_node_drops_gallery_signature_block():
    assert seac._convert_node(_gallery_signature(), _ctx()) == []


def test_gallery_body_spans_from_first_section_to_end_of_document():
    # _gallery_body's parent is always the document itself now -- title
    # exclusion is _process_gallery_page's job (only the *first* section's
    # title gets dropped; sibling sections keep theirs, see below)
    doctree = _build_gallery_doctree()
    seac._strip_gallery_furniture(doctree)
    parent, start, end = seac._gallery_body(doctree)
    assert parent is doctree
    section = next(doctree.findall(nodes.section))
    assert start == doctree.index(section)
    assert end == len(doctree.children)


def _gallery_subsection(title: str, code: str) -> nodes.section:
    """Build a sibling section for a second ``# %%`` cell with its own heading."""
    section = nodes.section(ids=[title.lower().replace(' ', '-')])
    section += nodes.title('', title)
    section += nodes.paragraph('', 'Some prose.')
    code_block = nodes.literal_block('', code)
    code_block['language'] = 'Python'
    section += code_block
    return section


def _build_gallery_doctree_with_sibling_sections() -> nodes.document:
    """Build a doctree shaped like a real multi-``# %%``-cell gallery page.

    Each ``# %%`` cell with its own heading becomes a *sibling* section at
    the document level, not nested inside the page's outer section --
    what _gallery_body/_process_gallery_page must span across, rather than
    just the first section's children.
    """
    doctree = _parse('')
    doctree += _gallery_note()

    first = nodes.section(classes=['sphx-glr-example-title'], ids=['ex'])
    first += nodes.title('', 'An example')
    first += nodes.paragraph('', 'Intro text.')
    import_block = nodes.literal_block('', 'import sys')
    import_block['language'] = 'Python'
    first += import_block
    doctree += first

    second = _gallery_subsection('Second cell', 'x = 1')
    second += _gallery_timing()
    second += _gallery_footer()
    second += _gallery_signature()
    doctree += second

    return doctree


def test_gallery_body_spans_multiple_sibling_sections():
    doctree = _build_gallery_doctree_with_sibling_sections()
    seac._strip_gallery_furniture(doctree)
    parent, start, end = seac._gallery_body(doctree)
    assert parent is doctree
    spanned = doctree.children[start:end]
    assert len(spanned) == 2  # both sibling sections included
    assert all(isinstance(c, nodes.section) for c in spanned)


def test_gallery_body_falls_back_to_document_without_a_section():
    doctree = _parse('just a paragraph, no section')
    parent, start, end = seac._gallery_body(doctree)
    assert parent is doctree
    assert start == 0
    assert end == len(doctree.children)


@pytest.mark.parametrize(
    ('docname', 'expected'),
    [
        ('auto_examples/plot_minimal', 'plot_minimal'),
        ('plot_minimal', 'plot_minimal'),
        ('auto_examples/nested/plot_foo', 'plot_foo'),
    ],
)
def test_gallery_example_name(docname: str, expected: str):
    assert seac._gallery_example_name(docname) == expected


def test_gallery_page_title_extracts_text():
    section = nodes.section()
    section += nodes.title('', 'Create Circular Arcs')
    section += nodes.paragraph('', 'intro')
    assert seac._gallery_page_title(section) == 'Create Circular Arcs'


def test_gallery_page_title_no_title_returns_none():
    section = nodes.section()
    section += nodes.paragraph('', 'no title here')
    assert seac._gallery_page_title(section) is None


def test_gallery_page_title_empty_title_returns_none():
    section = nodes.section()
    section += nodes.title()
    assert seac._gallery_page_title(section) is None


def test_process_gallery_page_not_a_gallery_page_is_a_no_op(tmp_path: Path):
    app = _mock_app(tmp_path)
    doctree = _parse('Some ordinary page\n\nwith a paragraph.')
    original = doctree.pformat()
    seac._process_gallery_page(
        app, 'page', doctree, 'bottom', ['python', 'jupyter'], None, seac._DEFAULT_LINK_LABELS
    )
    assert doctree.pformat() == original


def test_process_gallery_page_header_uses_the_pages_own_title(tmp_path: Path):
    # not "# Examples from plot_minimal" -- gallery mode converts the whole
    # page, so its own title reads far better than a docname-derived name
    app = _mock_app(tmp_path)
    doctree = _build_gallery_doctree()  # title: 'An example'
    seac._process_gallery_page(
        app,
        'auto_examples/plot_minimal',
        doctree,
        'bottom',
        ['python'],
        None,
        seac._DEFAULT_LINK_LABELS,
    )

    written = next((tmp_path / '_downloads').rglob('*.py'))
    lines = written.read_text(encoding='utf-8').splitlines()
    assert lines[0] == '# An example'
    assert lines[1] == '# ' + '=' * len('An example')
    assert not lines[0].startswith('# Examples from')


def test_process_gallery_page_no_title_falls_back_to_examples_from_header(tmp_path: Path):
    app = _mock_app(tmp_path)
    doctree = _build_gallery_doctree(with_title=False)
    seac._process_gallery_page(
        app,
        'auto_examples/plot_minimal',
        doctree,
        'bottom',
        ['python'],
        None,
        seac._DEFAULT_LINK_LABELS,
    )

    written = next((tmp_path / '_downloads').rglob('*.py'))
    assert written.read_text(encoding='utf-8').startswith('# Examples from plot_minimal')


def test_process_gallery_page_strips_furniture_and_inserts_download(tmp_path: Path):
    app = _mock_app(tmp_path)
    doctree = _build_gallery_doctree()
    seac._process_gallery_page(
        app,
        'auto_examples/plot_minimal',
        doctree,
        'bottom',
        ['python'],
        None,
        seac._DEFAULT_LINK_LABELS,
    )

    assert not any(seac._has_class(n, seac._GALLERY_FOOTER_CLASS) for n in doctree.findall())
    assert not any(seac._has_class(n, seac._GALLERY_NOTE_CLASS) for n in doctree.findall())
    # timing/signature stay on the rendered page ...
    assert any(seac._has_class(n, seac._GALLERY_TIMING_CLASS) for n in doctree.findall())
    assert any(seac._has_class(n, seac._GALLERY_SIGNATURE_CLASS) for n in doctree.findall())

    # 'bottom' -> a sibling of the section, at the end of the document
    download_paragraphs = [
        n
        for n in doctree.children
        if isinstance(n, nodes.paragraph)
        and any(isinstance(c, addnodes.download_reference) for c in n.children)
    ]
    assert len(download_paragraphs) == 1
    assert doctree.children[-1] is download_paragraphs[0]
    reference = download_paragraphs[0].children[0]
    assert reference['filename'].endswith('/plot_minimal.py')

    # ... but never leak into the generated file itself
    written = (tmp_path / '_downloads' / reference['filename']).read_text(encoding='utf-8')
    assert 'Total running time' not in written
    assert 'Gallery generated by Sphinx-Gallery' not in written


def test_process_gallery_page_includes_code_from_sibling_sections(tmp_path: Path):
    # the actual bug this guards against: a "# %%" cell with its own
    # heading becomes a *sibling* section (not nested inside the first),
    # and its code must not be silently dropped
    app = _mock_app(tmp_path)
    doctree = _build_gallery_doctree_with_sibling_sections()
    seac._process_gallery_page(
        app,
        'auto_examples/plot_multi',
        doctree,
        'bottom',
        ['python'],
        None,
        seac._DEFAULT_LINK_LABELS,
    )

    written = next((tmp_path / '_downloads').rglob('*.py'))
    content = written.read_text(encoding='utf-8')
    assert 'import sys' in content
    assert '# Second cell' in content  # the sibling section's own title
    assert 'x = 1' in content  # the sibling section's own code


def test_process_gallery_page_respects_top_position(tmp_path: Path):
    app = _mock_app(tmp_path)
    doctree = _build_gallery_doctree()
    seac._process_gallery_page(
        app, 'plot_minimal', doctree, 'top', ['python'], None, seac._DEFAULT_LINK_LABELS
    )

    section = next(doctree.findall(nodes.section))
    # right after the title (index 0), before the intro paragraph
    assert isinstance(section[1], nodes.paragraph)
    assert isinstance(section[1][0], addnodes.download_reference)


def test_process_gallery_page_no_real_code_strips_furniture_but_no_download(tmp_path: Path):
    app = _mock_app(tmp_path)
    doctree = _build_gallery_doctree(with_code=False)
    seac._process_gallery_page(
        app,
        'plot_minimal',
        doctree,
        'bottom',
        ['python', 'jupyter'],
        None,
        seac._DEFAULT_LINK_LABELS,
    )

    assert not any(seac._has_class(n, seac._GALLERY_FOOTER_CLASS) for n in doctree.findall())
    assert not any(isinstance(n, addnodes.download_reference) for n in doctree.findall())


def test_process_gallery_page_empty_after_stripping_is_a_no_op(tmp_path: Path):
    # contrived, but defensive: a doctree that's *only* the footer -- once
    # stripped there's nothing left to span at all
    app = _mock_app(tmp_path)
    doctree = _parse('')
    doctree += _gallery_footer()
    seac._process_gallery_page(
        app, 'page', doctree, 'bottom', ['python'], None, seac._DEFAULT_LINK_LABELS
    )
    assert not any(isinstance(n, addnodes.download_reference) for n in doctree.findall())


def test_process_gallery_page_no_wrapping_section_still_works(tmp_path: Path):
    # defensive fallback: a gallery footer with no enclosing section at all
    app = _mock_app(tmp_path)
    doctree = _parse('')
    code_block = nodes.literal_block('', 'x = 1')
    code_block['language'] = 'Python'
    doctree += code_block
    doctree += _gallery_footer()

    seac._process_gallery_page(
        app, 'weird_page', doctree, 'bottom', ['python'], None, seac._DEFAULT_LINK_LABELS
    )

    written = next((tmp_path / '_downloads').rglob('*.py'))
    assert 'x = 1' in written.read_text(encoding='utf-8')


def test_process_doctree_gallery_mode_disabled_by_default(tmp_path: Path):
    app = _mock_app(tmp_path)
    app.builder.download_support = True
    app.config.sphinx_examples_as_code_conf = {
        'link_position': 'bottom',
        'formats': ['python'],
        'gallery_downloads': False,
        'footer': None,
        'link_labels': seac._DEFAULT_LINK_LABELS,
        'script_metadata': False,
        'export_dir': None,
    }

    doctree = _build_gallery_doctree()
    seac._process_doctree(app, doctree, 'plot_minimal')

    # untouched: the sphinx-gallery footer is still there, no download added
    assert any(seac._has_class(n, seac._GALLERY_FOOTER_CLASS) for n in doctree.findall())
    assert not any(isinstance(n, addnodes.download_reference) for n in doctree.findall())


def test_process_doctree_gallery_mode_enabled(tmp_path: Path):
    app = _mock_app(tmp_path)
    app.builder.download_support = True
    app.config.sphinx_examples_as_code_conf = {
        'link_position': 'bottom',
        'formats': ['python'],
        'gallery_downloads': True,
        'footer': None,
        'link_labels': seac._DEFAULT_LINK_LABELS,
        'script_metadata': False,
        'export_dir': None,
    }

    doctree = _build_gallery_doctree()
    seac._process_doctree(app, doctree, 'plot_minimal')

    assert not any(seac._has_class(n, seac._GALLERY_FOOTER_CLASS) for n in doctree.findall())
    assert any(isinstance(n, addnodes.download_reference) for n in doctree.findall())


def test_process_doctree_gallery_mode_script_metadata(tmp_path: Path):
    app = _mock_app(tmp_path)
    app.builder.download_support = True
    app.config.sphinx_examples_as_code_conf = {
        **seac._CONF_DEFAULTS,
        'formats': ['python'],
        'gallery_downloads': True,
        'footer': None,
        'script_metadata': True,
    }
    app.config.project = None

    seac._process_doctree(app, _build_gallery_doctree(), 'plot_minimal')

    written = next((tmp_path / '_downloads').rglob('*.py'))
    assert written.read_text(encoding='utf-8').startswith('# /// script\n')


# ---------------------------------------------------------------------------
# _normalized_html_baseurl
# ---------------------------------------------------------------------------


def _app_with_baseurl(base_url: str | None) -> Mock:
    app = Mock()
    app.config.html_baseurl = base_url
    return app


@pytest.mark.parametrize(
    ('base_url', 'anchor', 'expected'),
    [
        ('https://docs.example.com', None, 'https://docs.example.com/api/page.html'),
        (
            'https://docs.example.com/v1/',
            'pkg.f',
            'https://docs.example.com/v1/api/page.html#pkg.f',
        ),
        (None, 'pkg.f', None),
        ('docs.example.com', None, None),
    ],
)
def test_page_url(base_url: str | None, anchor: str | None, expected: str | None):
    app = _app_with_baseurl(base_url)
    app.builder.get_target_uri.side_effect = lambda docname: f'{docname}.html'
    assert seac._page_url(app, 'api/page', anchor) == expected


def test_markdown_link():
    assert seac._markdown_link('pkg.f', 'https://e.com/#pkg.f') == '[pkg.f](https://e.com/#pkg.f)'
    assert seac._markdown_link('pkg.f', None) == 'pkg.f'
    assert (
        seac._markdown_link('a[0] (part 1]', 'https://e.com/')
        == r'[a\[0\] (part 1\]](https://e.com/)'
    )
    assert seac._markdown_link('a[0]', None) == 'a[0]'


def test_normalized_html_baseurl_unset_is_none():
    assert seac._normalized_html_baseurl(_app_with_baseurl(None)) is None


def test_normalized_html_baseurl_empty_string_is_none():
    assert seac._normalized_html_baseurl(_app_with_baseurl('')) is None


def test_normalized_html_baseurl_missing_scheme_is_none():
    assert seac._normalized_html_baseurl(_app_with_baseurl('docs.example.com/')) is None


def test_normalized_html_baseurl_garbage_is_none():
    assert seac._normalized_html_baseurl(_app_with_baseurl('not a url at all')) is None


def test_normalized_html_baseurl_non_http_scheme_is_none():
    assert seac._normalized_html_baseurl(_app_with_baseurl('ftp://docs.example.com/')) is None


def test_normalized_html_baseurl_adds_missing_trailing_slash():
    app = _app_with_baseurl('https://docs.example.com/en/stable')
    assert seac._normalized_html_baseurl(app) == 'https://docs.example.com/en/stable/'


def test_normalized_html_baseurl_leaves_trailing_slash_alone():
    app = _app_with_baseurl('https://docs.example.com/en/stable/')
    assert seac._normalized_html_baseurl(app) == 'https://docs.example.com/en/stable/'


def test_normalized_html_baseurl_bare_domain_gets_trailing_slash():
    app = _app_with_baseurl('https://docs.example.com')
    assert seac._normalized_html_baseurl(app) == 'https://docs.example.com/'


# ---------------------------------------------------------------------------
# _coerce_conf_value
# ---------------------------------------------------------------------------


def test_coerce_conf_value_non_string_passes_through():
    # already the real type (set directly in conf.py) -- untouched
    assert seac._coerce_conf_value('formats', ['python']) == ['python']
    assert seac._coerce_conf_value('gallery_downloads', True) is True


def test_coerce_conf_value_formats_splits_on_comma():
    assert seac._coerce_conf_value('formats', 'python,jupyter') == ['python', 'jupyter']


def test_coerce_conf_value_formats_single_value_no_comma():
    assert seac._coerce_conf_value('formats', 'python') == ['python']


@pytest.mark.parametrize(('raw', 'expected'), [('0', False), ('1', True)])
def test_coerce_conf_value_gallery_downloads_bool_strings(raw: str, expected: bool):
    assert seac._coerce_conf_value('gallery_downloads', raw) is expected


def test_coerce_conf_value_gallery_downloads_invalid_string_raises():
    with pytest.raises(ConfigError, match="must be '0' or '1'"):
        seac._coerce_conf_value('gallery_downloads', 'yes')


def test_coerce_conf_value_link_position_string_passes_through():
    assert seac._coerce_conf_value('link_position', 'bottom') == 'bottom'


# ---------------------------------------------------------------------------
# _finalize_conf
# ---------------------------------------------------------------------------


def test_finalize_conf_empty_dict_fills_in_all_defaults():
    config = Mock(sphinx_examples_as_code_conf={})
    seac._finalize_conf(Mock(), config)
    assert config.sphinx_examples_as_code_conf == seac._CONF_DEFAULTS


def test_finalize_conf_partial_dict_keeps_the_rest_default():
    config = Mock(sphinx_examples_as_code_conf={'link_position': 'bottom'})
    seac._finalize_conf(Mock(), config)
    conf = config.sphinx_examples_as_code_conf
    assert conf['link_position'] == 'bottom'
    assert conf['formats'] == ['python', 'jupyter', 'marimo']
    assert conf['gallery_downloads'] is False
    assert conf['footer'] == seac._DEFAULT_FOOTER


def test_finalize_conf_default_footer_text():
    # pinned explicitly, not just via dict equality against _CONF_DEFAULTS --
    # this is user-facing text, so a change to its wording should be a
    # deliberate, visible diff here rather than an incidental one. One line,
    # one link (see _footer_segment/_DEFAULT_FOOTER's own comment for why).
    assert seac._DEFAULT_FOOTER == (
        'Generated by `sphinx-examples-as-code <https://github.com/pyvista/sphinx-examples-as-code>`_'
    )


def test_finalize_conf_footer_none_disables_it():
    config = Mock(sphinx_examples_as_code_conf={'footer': None})
    seac._finalize_conf(Mock(), config)
    assert config.sphinx_examples_as_code_conf['footer'] is None


def test_finalize_conf_footer_custom_string():
    config = Mock(sphinx_examples_as_code_conf={'footer': 'Custom footer.'})
    seac._finalize_conf(Mock(), config)
    assert config.sphinx_examples_as_code_conf['footer'] == 'Custom footer.'


def test_finalize_conf_unknown_key_raises():
    config = Mock(sphinx_examples_as_code_conf={'link_postion': 'bottom'})  # typo
    with pytest.raises(ConfigError, match=r'unknown key\(s\).*link_postion'):
        seac._finalize_conf(Mock(), config)


def test_finalize_conf_unknown_key_error_lists_valid_keys():
    config = Mock(sphinx_examples_as_code_conf={'nope': 1})
    with pytest.raises(ConfigError, match='link_position'):
        seac._finalize_conf(Mock(), config)


def test_finalize_conf_coerces_cli_override_style_strings():
    # what a ``-D sphinx_examples_as_code_conf.key=value`` override looks
    # like by the time it reaches config-inited -- see _coerce_conf_value
    config = Mock(
        sphinx_examples_as_code_conf={'formats': 'python,jupyter', 'gallery_downloads': '1'}
    )
    seac._finalize_conf(Mock(), config)
    conf = config.sphinx_examples_as_code_conf
    assert conf['formats'] == ['python', 'jupyter']
    assert conf['gallery_downloads'] is True


def test_finalize_conf_marimo_format_without_marimo_raises(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(seac.importlib.util, 'find_spec', lambda _name: None)
    config = Mock(sphinx_examples_as_code_conf={'formats': ['python', 'marimo']})
    with pytest.raises(ConfigError, match=r"includes 'marimo', which needs marimo 0.14 or newer"):
        seac._finalize_conf(Mock(), config)


def test_finalize_conf_unknown_format_raises():
    config = Mock(sphinx_examples_as_code_conf={'formats': ['python', 'pdf']})
    with pytest.raises(ConfigError, match=r"unknown format\(s\) \['pdf'\]") as excinfo:
        seac._finalize_conf(Mock(), config)
    assert 'Renamed' not in str(excinfo.value)


def test_finalize_conf_old_format_names_raise_with_new_names():
    config = Mock(sphinx_examples_as_code_conf={'formats': 'py,ipynb'})
    with pytest.raises(
        ConfigError, match=r"Renamed: 'py' is now 'python', 'ipynb' is now 'jupyter'\."
    ):
        seac._finalize_conf(Mock(), config)


def test_finalize_conf_default_formats_skip_marimo_when_not_installed(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(seac.importlib.util, 'find_spec', lambda _name: None)
    config = Mock(sphinx_examples_as_code_conf={'link_position': 'bottom'})
    seac._finalize_conf(Mock(), config)
    assert config.sphinx_examples_as_code_conf['formats'] == ['python', 'jupyter']
    assert seac._CONF_DEFAULTS['formats'] == ['python', 'jupyter', 'marimo']


def test_finalize_conf_marimo_format_with_marimo_installed():
    config = Mock(sphinx_examples_as_code_conf={'formats': 'python,marimo'})
    seac._finalize_conf(Mock(), config)
    assert config.sphinx_examples_as_code_conf['formats'] == ['python', 'marimo']


def test_finalize_conf_base_url_is_an_unknown_key():
    config = Mock(sphinx_examples_as_code_conf={'base_url': 'https://docs.example.com'})
    with pytest.raises(ConfigError, match=r'unknown key\(s\).*base_url'):
        seac._finalize_conf(Mock(), config)


def test_finalize_conf_link_labels_defaults_when_unset():
    config = Mock(sphinx_examples_as_code_conf={})
    seac._finalize_conf(Mock(), config)
    assert config.sphinx_examples_as_code_conf['link_labels'] == seac._DEFAULT_LINK_LABELS


def test_finalize_conf_link_labels_partial_override_keeps_other_default():
    config = Mock(sphinx_examples_as_code_conf={'link_labels': {'python': 'Get the script'}})
    seac._finalize_conf(Mock(), config)
    link_labels = config.sphinx_examples_as_code_conf['link_labels']
    assert link_labels['python'] == 'Get the script'
    assert link_labels['jupyter'] == seac._DEFAULT_LINK_LABELS['jupyter']


def test_finalize_conf_link_labels_not_a_dict_raises():
    config = Mock(sphinx_examples_as_code_conf={'link_labels': 'nope'})
    with pytest.raises(ConfigError, match=r"link_labels'\] must be a dict"):
        seac._finalize_conf(Mock(), config)


def test_finalize_conf_link_labels_old_key_names_raise_with_new_names():
    config = Mock(sphinx_examples_as_code_conf={'link_labels': {'py': 'Get the script'}})
    with pytest.raises(ConfigError, match=r"Renamed: 'py' is now 'python'\."):
        seac._finalize_conf(Mock(), config)


def test_marimo_converter_available_without_marimo(monkeypatch: pytest.MonkeyPatch):
    def find_spec(name):
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(seac.importlib.util, 'find_spec', find_spec)
    assert seac._marimo_converter_available() is False


def test_marimo_converter_available_with_marimo():
    assert seac._marimo_converter_available() is True


def test_finalize_conf_link_labels_unknown_format_key_raises():
    config = Mock(sphinx_examples_as_code_conf={'link_labels': {'pdf': 'Download PDF'}})
    with pytest.raises(ConfigError, match=r"link_labels'\] has unknown key\(s\).*pdf"):
        seac._finalize_conf(Mock(), config)


def test_finalize_conf_does_not_mutate_the_defaults():
    # a regression guard for accidentally sharing/mutating _CONF_DEFAULTS
    # across builds instead of writing a fresh merged dict each time
    original = dict(seac._CONF_DEFAULTS)
    config = Mock(sphinx_examples_as_code_conf={'link_position': 'bottom'})
    seac._finalize_conf(Mock(), config)
    assert original == seac._CONF_DEFAULTS


def test_finalize_conf_link_labels_override_does_not_mutate_the_defaults():
    original = dict(seac._DEFAULT_LINK_LABELS)
    config = Mock(sphinx_examples_as_code_conf={'link_labels': {'python': 'Get the script'}})
    seac._finalize_conf(Mock(), config)
    assert original == seac._DEFAULT_LINK_LABELS


# ---------------------------------------------------------------------------
# ASCII_REPLACEMENTS (smart quotes -> ASCII)
# ---------------------------------------------------------------------------


def test_add_comment_normalizes_smart_quotes():
    # _add_comment is what prose (via _render_inline) goes through; without
    # this, only doctest-code-comment lines (via _clean_code_comment) were
    # normalized, leaving ordinary prose comments with curly quotes.
    lines: list[str] = []
    seac._add_comment(lines, 'an array\u2019s \u201cvalues\u201d')
    assert lines == ['# an array\'s "values"']


def test_convert_node_paragraph_normalizes_smart_quotes():
    doctree = _parse('an array\u2019s \u201cvalues\u201d')
    assert seac._convert_node(doctree[0], _ctx()) == [('text', ['# an array\'s "values"'])]


def test_convert_node_paragraph_is_one_line_in_jupyter():
    doctree = _parse('first line\nsecond line\nthird line')
    assert seac._convert_node(doctree[0], _ctx(fmt='jupyter')) == [
        ('text', ['# first line second line third line'])
    ]
    assert seac._convert_node(doctree[0], _ctx(fmt='python')) == [
        ('text', ['# first line', '# second line', '# third line'])
    ]


def _notebook_lines(rst: str) -> list[str]:
    """Return the lines of the single markdown cell ``rst`` converts to."""
    segments = [
        seg for node in _parse(rst) for seg in seac._convert_node(node, _ctx(fmt='jupyter'))
    ]
    ((kind, lines),) = seac._segments_to_cells(segments)
    assert kind == 'markdown'
    return lines


@pytest.mark.parametrize(
    ('rst', 'expected'),
    [
        ('see ``a +\nb`` here', ['see `a + b` here']),
        ('keep ``a  b``\nspacing', ['keep `a  b` spacing']),
        ('some *very\nlong* text', ['some very long text']),
        ('a `long\nlink <https://e.com>`_ here', ['a [long link](https://e.com) here']),
        ('count the\n# of items\n- not a list', ['count the # of items - not a list']),
        ('para one\nline two\n\npara two\nline two', ['para one line two', 'para two line two']),
        ('intro\n\n    quoted one\n    quoted two', ['intro', 'quoted one quoted two']),
        ('term\n    defined one\n    defined two', ['term', 'defined one defined two']),
        (
            '- item one\n  item two\n\n  second one\n  second two',
            ['- item one item two', '    second one second two'],
        ),
    ],
)
def test_jupyter_paragraph_joining(rst: str, expected: list[str]):
    assert _notebook_lines(rst) == expected


@pytest.mark.parametrize(
    'rst',
    [
        'see ``a +\nb`` here',
        'count the\n# of items\n- not a list',
        'term\n    defined one\n    defined two',
        '- item one\n  item two\n\n  second one\n  second two',
    ],
)
def test_python_paragraph_lines_match_source(rst: str):
    segments = [seg for node in _parse(rst) for seg in seac._convert_node(node, _ctx())]
    words = ' '.join(line.removeprefix('#').strip() for line in seac._join_segments(segments))
    assert len(seac._join_segments(segments)) == len(rst.replace('\n\n', '\n').splitlines())
    assert words.replace('`', '') == ' '.join(rst.replace('`', '').split())


def test_jupyter_rubric_keeps_its_lines():
    assert _notebook_lines('.. rubric:: A rubric\n   title') == ['A rubric', 'title']


@pytest.mark.parametrize('fmt', ['jupyter', 'python'])
def test_footer_keeps_one_line_per_line_of_text(fmt: str):
    (segment,) = seac._footer_segment('line one\nline two', fmt, _ctx().app, 'page')
    assert segment[1][1:] == ['# line one', '# line two']


@pytest.mark.parametrize('fmt', ['jupyter', 'python'])
def test_table_cell_spanning_lines_is_one_row(fmt: str):
    rst = '=====  =====\nA      B\n=====  =====\ncell   more\n       text\n=====  ====='
    ((_kind, lines),) = seac._convert_node(_parse(rst)[0], _ctx(fmt=fmt))
    (row,) = [line for line in lines if 'cell' in line]
    assert 'more text' in row


def test_jupyter_joins_paragraphs_inside_note_and_list():
    doctree = _parse('.. note::\n\n   wraps\n   here\n\n- item\n  one\n- two')
    segments = [seg for node in doctree for seg in seac._convert_node(node, _ctx(fmt='jupyter'))]
    assert seac._segments_to_cells(segments) == [
        ('markdown', ['NOTE:', 'wraps here', '', '- item one', '- two'])
    ]


# ---------------------------------------------------------------------------
# _disable_gallery_notebooks
# ---------------------------------------------------------------------------


def _gallery_config(gallery_downloads: object, gallery_conf: object) -> Mock:
    """Build a config stub with both extensions' settings."""
    config = Mock(spec=['sphinx_examples_as_code_conf', 'sphinx_gallery_conf'])
    config.sphinx_examples_as_code_conf = {'gallery_downloads': gallery_downloads}
    config.sphinx_gallery_conf = gallery_conf
    return config


@pytest.mark.parametrize('gallery_downloads', [False, '0'])
def test_disable_gallery_notebooks_off_leaves_gallery_conf(gallery_downloads: object):
    gallery_conf = {'pypandoc': True}
    seac._disable_gallery_notebooks(Mock(), _gallery_config(gallery_downloads, gallery_conf))
    assert gallery_conf == {'pypandoc': True}


def test_disable_gallery_notebooks_without_sphinx_gallery():
    config = Mock(spec=['sphinx_examples_as_code_conf'])
    config.sphinx_examples_as_code_conf = {'gallery_downloads': True}
    seac._disable_gallery_notebooks(Mock(), config)


def test_disable_gallery_notebooks_unset_conf_key():
    config = Mock(spec=['sphinx_examples_as_code_conf', 'sphinx_gallery_conf'])
    config.sphinx_examples_as_code_conf = {}
    config.sphinx_gallery_conf = {'pypandoc': True}
    seac._disable_gallery_notebooks(Mock(), config)
    assert config.sphinx_gallery_conf == {'pypandoc': True}


@pytest.mark.parametrize('gallery_downloads', [True, '1'])
def test_disable_gallery_notebooks_on_overrides_quietly(
    gallery_downloads: object, caplog: pytest.LogCaptureFixture
):
    gallery_conf = {'examples_dirs': 'examples', 'notebook_extensions': set()}
    config = _gallery_config(gallery_downloads, gallery_conf)
    seac._disable_gallery_notebooks(Mock(), config)
    assert config.sphinx_gallery_conf == {
        'examples_dirs': 'examples',
        'pypandoc': False,
        'notebook_extensions': set(),
    }
    assert gallery_conf == {'examples_dirs': 'examples', 'notebook_extensions': set()}
    assert caplog.records == []


def test_disable_gallery_notebooks_on_with_gallery_defaults(caplog: pytest.LogCaptureFixture):
    defaults = copy.deepcopy(
        {key: DEFAULT_GALLERY_CONF[key] for key in seac._GALLERY_NOTEBOOK_KEYS}
    )
    config = _gallery_config(True, DEFAULT_GALLERY_CONF)
    seac._disable_gallery_notebooks(Mock(), config)
    assert caplog.records == []
    assert defaults == {key: DEFAULT_GALLERY_CONF[key] for key in seac._GALLERY_NOTEBOOK_KEYS}
    assert config.sphinx_gallery_conf['notebook_extensions'] == set()
    assert config.sphinx_gallery_conf['pypandoc'] is False


def test_disable_gallery_notebooks_on_warns_about_set_keys(caplog: pytest.LogCaptureFixture):
    gallery_conf = {
        'pypandoc': {},
        'notebook_extensions': {'.py', '.txt'},
        'first_notebook_cell': '%matplotlib inline',
        'last_notebook_cell': None,
        'notebook_images': True,
    }
    config = _gallery_config(True, gallery_conf)
    seac._disable_gallery_notebooks(Mock(), config)
    assert config.sphinx_gallery_conf['pypandoc'] is False
    assert config.sphinx_gallery_conf['notebook_extensions'] == set()
    [record] = caplog.records
    assert record.levelname == 'WARNING'
    expected = "'pypandoc', 'notebook_extensions', 'first_notebook_cell', 'notebook_images'"
    assert f'{expected} have no effect' in record.getMessage()


# ---------------------------------------------------------------------------
# script_metadata (PEP 723 dependencies and run lines)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('requirement', 'expected'),
    [('numpy', 'numpy'), ('PyVista[jupyter]>=0.46', 'pyvista'), ('Foo_Bar.baz', 'foo-bar-baz')],
)
def test_canonical_name(requirement: str, expected: str):
    assert seac._canonical_name(requirement) == expected


def test_imported_distributions_skips_stdlib_relative_and_unknown():
    source = (
        'from __future__ import annotations\n'
        'import json, os.path\n'
        'import numpy as np\n'
        'from docutils.nodes import Text\n'
        'from . import sibling\n'
        'import not_a_real_module_xyz\n'
    )
    assert seac._imported_distributions(source) == ['docutils', 'numpy']


def test_imported_distributions_finds_nested_imports():
    assert seac._imported_distributions('def f():\n    import numpy\n') == ['numpy']


def test_imported_distributions_syntax_error_is_empty():
    assert seac._imported_distributions('import (') == []


def test_distribution_for_ambiguous_module_is_none(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(seac, '_module_distributions', lambda: {'shared': ['a', 'b']})
    assert seac._distribution_for('shared') is None


def test_distribution_for_falls_back_to_distribution_name(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(seac, '_module_distributions', dict)
    assert seac._distribution_for('numpy') == 'numpy'


def test_script_dependencies_extra_overrides_detected():
    deps = seac._script_dependencies('import numpy\n', ['NumPy>=2', 'pooch'])
    assert deps == ['NumPy>=2', 'pooch']


def test_script_metadata_header():
    header = seac._script_metadata_header(['numpy', 'a[b]'], '>=3.10', 'Run this script with:', 'x')
    assert header == (
        '# /// script\n'
        '# requires-python = ">=3.10"\n'
        '# dependencies = [\n'
        '#     "numpy",\n'
        '#     "a[b]",\n'
        '# ]\n'
        '# ///\n'
        '# Run this script with:\n'
        '#     x\n'
        '# Install uv first: https://docs.astral.sh/uv/getting-started/installation/\n'
        '\n'
    )


@pytest.fixture
def fake_classifiers(monkeypatch: pytest.MonkeyPatch):
    """Serve classifiers from a dict, every listed distribution compiled unless ``pure``."""

    def install(classifiers: dict[str, list[str] | None], pure: tuple[str, ...] = ()) -> None:
        def metadata(name: str) -> Mock:
            if name not in classifiers:
                raise seac.importlib.metadata.PackageNotFoundError(name)
            return Mock(get_all=lambda _key: classifiers[name])

        monkeypatch.setattr(seac.importlib.metadata, 'metadata', metadata)
        monkeypatch.setattr(
            seac,
            '_ships_version_specific_wheel',
            lambda name: name in classifiers and name not in pure,
        )

    monkeypatch.setattr(seac, '_BUILD_PYTHON_MINOR', 10)
    seac._newest_python_minor.cache_clear()
    yield install
    seac._newest_python_minor.cache_clear()


def test_python_upper_bound_takes_lowest_newest_version(fake_classifiers):
    fake_classifiers(
        {
            'pyvista': [f'Programming Language :: Python :: 3.{n}' for n in range(10, 15)],
            'numpy': [
                'Programming Language :: Python :: 3',
                'Programming Language :: Python :: 3.15',
            ],
            'vtk': None,
        }
    )
    assert seac._python_upper_bound(['numpy', 'PyVista[jupyter]', 'vtk', 'missing']) == '<3.15'


def test_python_upper_bound_build_python_without_classifiers(fake_classifiers):
    fake_classifiers({'vtk': []})
    assert seac._python_upper_bound(['vtk', 'missing']) == '<3.11'


def test_python_upper_bound_none_without_counted_dependencies(fake_classifiers):
    fake_classifiers({'cycler': ['Programming Language :: Python :: 3.12']}, pure=('cycler',))
    assert seac._python_upper_bound(['cycler', 'missing']) is None


def test_python_upper_bound_not_below_build_python(
    fake_classifiers, monkeypatch: pytest.MonkeyPatch
):
    fake_classifiers({'vtk': ['Programming Language :: Python :: 3.13']})
    monkeypatch.setattr(seac, '_BUILD_PYTHON_MINOR', 14)
    assert seac._python_upper_bound(['vtk']) == '<3.15'
    monkeypatch.setattr(seac, '_BUILD_PYTHON_MINOR', 12)
    assert seac._python_upper_bound(['vtk']) == '<3.14'


def test_python_upper_bound_skips_pure_dependencies_except_project(fake_classifiers):
    fake_classifiers(
        {
            'pyvista': ['Programming Language :: Python :: 3.14'],
            'cycler': ['Programming Language :: Python :: 3.12'],
            'numpy': ['Programming Language :: Python :: 3.15'],
        },
        pure=('pyvista', 'cycler'),
    )
    deps = ['cycler', 'numpy', 'pyvista']
    assert seac._python_upper_bound(deps) == '<3.16'
    assert seac._python_upper_bound(deps, project='pyvista') == '<3.15'


def test_ships_version_specific_wheel():
    seac._ships_version_specific_wheel.cache_clear()
    assert seac._ships_version_specific_wheel('numpy')
    assert not seac._ships_version_specific_wheel('docutils')
    assert not seac._ships_version_specific_wheel('not-an-installed-project')


@pytest.mark.parametrize(
    ('tags', 'expected'),
    [
        (['cp314-cp314-macosx_14_0_arm64'], True),
        (['py3-none-macosx_11_0_arm64'], False),
        (['cp312-abi3-manylinux_2_17_x86_64'], False),
        (['py3-none-any'], False),
    ],
)
def test_ships_version_specific_wheel_reads_abi_tag(
    monkeypatch: pytest.MonkeyPatch, tags: list[str], expected: bool
):
    wheel = ''.join(f'Tag: {tag}\n' for tag in tags)
    monkeypatch.setattr(
        seac.importlib.metadata, 'distribution', lambda _name: Mock(read_text=lambda _f: wheel)
    )
    seac._ships_version_specific_wheel.cache_clear()
    assert seac._ships_version_specific_wheel('dist') is expected
    seac._ships_version_specific_wheel.cache_clear()


@pytest.mark.parametrize(
    ('floor', 'cap', 'expected'),
    [
        ('>=3.10', '<3.15', '>=3.10,<3.15'),
        ('>=3.10', '<3.10', '>=3.10'),
        ('>=3.13', '<3.13', '>=3.13'),
        (None, '<3.15', '<3.15'),
        ('>=3.10', None, '>=3.10'),
        (None, None, None),
    ],
)
def test_python_range(floor: str | None, cap: str | None, expected: str | None):
    assert seac._python_range(floor, cap) == expected


def test_newest_python_minor_missing_distribution(fake_classifiers):
    fake_classifiers({})
    assert seac._newest_python_minor('missing') is None


def test_newest_python_minor_is_cached(fake_classifiers):
    fake_classifiers({'numpy': ['Programming Language :: Python :: 3.14']})
    assert seac._newest_python_minor('numpy') == 14
    fake_classifiers({'numpy': ['Programming Language :: Python :: 3.15']})
    assert seac._newest_python_minor('numpy') == 14


def test_script_metadata_derives_requires_python(tmp_path: Path, fake_classifiers):
    fake_classifiers({'numpy': ['Programming Language :: Python :: 3.14']})
    app = _mock_app(tmp_path)
    app.builder.download_support = True
    app.config.sphinx_examples_as_code_conf = {
        **seac._CONF_DEFAULTS,
        'formats': ['python'],
        'script_metadata': True,
    }
    app.config.project = None
    seac._process_doctree(app, _parse('.. rubric:: Examples\n\n>>> import numpy'), 'page')
    written = next((tmp_path / '_downloads').rglob('*.py'))
    assert '# requires-python = "<3.15"\n' in written.read_text(encoding='utf-8')


def test_script_metadata_header_no_dependencies():
    header = seac._script_metadata_header([], None, 'Run:', 'run')
    assert header == (
        '# /// script\n# dependencies = []\n# ///\n'
        f'# Run:\n#     run\n# {seac._UV_INSTALL_LINE}\n\n'
    )


def test_jupyter_run_segments_blank_line_before_prose():
    segments = [
        ('directive', ['# # Title']),
        *seac._jupyter_run_segments('cmd'),
        ('text', ['# Prose.']),
    ]
    ((kind, lines),) = seac._segments_to_cells(segments)
    assert kind == 'markdown'
    assert lines == [
        '# Title',
        '',
        'Open this notebook with:',
        '',
        '```bash',
        'cmd',
        '```',
        '',
        seac._UV_INSTALL_LINE,
        '',
        'Prose.',
    ]


def test_jupyter_run_segments_without_command():
    assert seac._jupyter_run_segments(None) == []


def test_jupyter_run_command_quotes_extras():
    command = seac._jupyter_run_command(['numpy', 'pyvista[jupyter]'], None, 'x.ipynb')
    assert command == (
        'uvx --from jupyterlab --with numpy --with "pyvista[jupyter]" jupyter-lab x.ipynb'
    )


def test_jupyter_run_command_passes_requires_python():
    command = seac._jupyter_run_command(['numpy'], '<3.15', 'x.ipynb')
    assert command == 'uvx --python "<3.15" --from jupyterlab --with numpy jupyter-lab x.ipynb'


def test_jupyter_run_command_marker_double_quotes_become_single():
    command = seac._jupyter_run_command(['numpy; python_version<"3.12"'], None, 'x.ipynb')
    assert '--with "numpy; python_version<\'3.12\'" ' in command


@pytest.mark.parametrize(
    ('arg', 'expected'),
    [
        ('numpy', 'numpy'),
        ('numpy>=2', '"numpy>=2"'),
        ('pyvista[jupyter]', '"pyvista[jupyter]"'),
        ('==3.12', '"==3.12"'),
        ('numpy!=2.0.0', '"numpy!=2.0.0"'),
        ('a^b', '"a^b"'),
        ('a!b', "'a!b'"),
        ('pkg @ https://x.org/a%20b.whl', "'pkg @ https://x.org/a%20b.whl'"),
    ],
)
def test_quote_shell_arg(arg: str, expected: str):
    assert seac._quote_shell_arg(arg) == expected


def _write_with_metadata(tmp_path: Path, formats: list[str]) -> tuple[str, str]:
    app = _mock_app(tmp_path)
    _doctree, parent, start, end, heading = _build_examples_doctree(
        '.. rubric:: Examples\n\n>>> import json\n>>> import numpy as np\n>>> x = np.zeros(3)'
    )
    script_metadata = {
        'dependencies': {'jupyter': ['ipywidgets']},
        'requires_python': '>=3.10',
        'project': None,
    }
    seac._process_span(
        app,
        'page',
        parent,
        start,
        end,
        heading,
        1,
        'top',
        formats,
        None,
        seac._DEFAULT_LINK_LABELS,
        script_metadata,
    )
    (path,) = (p for p in (tmp_path / '_downloads').rglob('*') if p.is_file())
    return path.name, path.read_text(encoding='utf-8')


def test_script_metadata_python(tmp_path: Path):
    name, source = _write_with_metadata(tmp_path, ['python'])
    assert source.startswith(
        '# /// script\n# requires-python = ">=3.10"\n# dependencies = [\n#     "numpy",\n# ]\n'
        f'# ///\n# Run this script with:\n#     uv run {name}\n# {seac._UV_INSTALL_LINE}\n\n'
        '# Examples from page-example-1\n'
    )


def test_script_metadata_jupyter(tmp_path: Path):
    name, source = _write_with_metadata(tmp_path, ['jupyter'])
    first_cell = json.loads(source)['cells'][0]
    command = (
        f'uvx --python ">=3.10" --from jupyterlab --with ipywidgets --with numpy jupyter-lab {name}'
    )
    assert [line.removesuffix('\n') for line in first_cell['source']][:8] == [
        '# Examples from page-example-1  ',
        '',
        'Open this notebook with:  ',
        '',
        '```bash',
        command,
        '```',
        '',
    ]
    assert first_cell['source'][8].rstrip() == seac._UV_INSTALL_LINE


def test_script_metadata_marimo(tmp_path: Path):
    name, source = _write_with_metadata(tmp_path, ['marimo'])
    header = (
        '# /// script\n# requires-python = ">=3.10"\n# dependencies = [\n'
        '#     "marimo",\n#     "numpy",\n# ]\n'
        f'# ///\n# Open this notebook with:\n#     uvx marimo edit --sandbox {name}\n'
        f'# {seac._UV_INSTALL_LINE}\n\n'
    )
    assert source.startswith(header)
    assert 'Open this notebook' not in source.removeprefix(header)
    assert source.index('mo.md(') < source.index('import marimo as mo')


@pytest.mark.parametrize(('fmt', 'listed'), [('jupyter', False), ('marimo', True)])
def test_script_metadata_drops_covered_except_marimo(
    tmp_path: Path, fake_requires, fmt: str, listed: bool
):
    fake_requires({'ipywidgets': ['numpy'], 'marimo': ['numpy']})
    _name, source = _write_with_metadata(tmp_path, [fmt])
    header = source.split('///', 2)[1] if fmt == 'marimo' else json.loads(source)['cells'][0]
    assert ('numpy' in str(header)) is listed


def test_write_marimo_notebook_keeps_percent_lines(tmp_path: Path):
    code = ['art = """\n', '% %\n', '%%  %\n', '"""\n', 'x = 5 % 3']
    notebook = {
        'cells': [{'cell_type': 'code', 'metadata': {}, 'source': code}],
        'metadata': {},
        'nbformat': 4,
        'nbformat_minor': 5,
    }
    rel_path = seac._write_marimo_notebook(Mock(outdir=str(tmp_path)), 'art', notebook)
    source = (tmp_path / '_downloads' / rel_path).read_text(encoding='utf-8')
    assert 'magic command' not in source
    assert seac._PERCENT_MARK not in source
    assert '    art = """\n    % %\n    %%  %\n    """\n    x = 5 % 3\n' in source


def test_write_marimo_notebook_split_doctest_runs(tmp_path: Path):
    segments = seac._convert_doctest_source('>>> x = 1\n>>> x\n1\n>>> x = x + 1\n>>> x\n2')
    notebook = seac._build_notebook(seac._segments_to_cells(segments))
    rel_path = seac._write_marimo_notebook(Mock(outdir=str(tmp_path)), 'split', notebook)
    marimo_path = tmp_path / '_downloads' / rel_path
    assert marimo_path.read_text(encoding='utf-8').count('@app.cell') == 2
    result = subprocess.run(
        [sys.executable, str(marimo_path)],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=marimo_path.parent,
        check=False,
    )
    assert result.returncode == 0, f'{result.stdout}\n{result.stderr}'


@pytest.mark.parametrize(
    ('codes', 'expected'),
    [
        (['import marimo as mo', 'mo.md("# T")', 'x = 1'], [1, 0, 2]),
        (['import marimo as mo', 'x = 1'], [0, 1]),
        (['mo.md("# T")', 'import marimo as mo'], [0, 1]),
        (['import marimo as mo'], [0]),
    ],
)
def test_title_first(codes: list[str], expected: list[int]):
    cells = [SimpleNamespace(code=code) for code in codes]
    assert seac._title_first(cells) == [cells[i] for i in expected]


def test_process_doctree_script_metadata_enabled(tmp_path: Path):
    app = _mock_app(tmp_path)
    app.builder.download_support = True
    app.config.sphinx_examples_as_code_conf = {
        **seac._CONF_DEFAULTS,
        'formats': ['python'],
        'script_metadata': True,
    }
    app.config.project = None
    seac._process_doctree(app, _parse('.. rubric:: Examples\n\n>>> import numpy'), 'page')
    written = next((tmp_path / '_downloads').rglob('*.py'))
    assert '#     "numpy",' in written.read_text(encoding='utf-8')


@pytest.mark.parametrize(('raw', 'expected'), [('0', False), ('1', True)])
def test_coerce_conf_value_script_metadata_bool_strings(raw: str, expected: bool):
    assert seac._coerce_conf_value('script_metadata', raw) is expected


@pytest.mark.parametrize(
    ('dependencies', 'match'),
    [
        (['numpy'], 'must be a dict'),
        ({'pdf': ['numpy']}, r"unknown format\(s\) \['pdf'\]"),
        ({'ipynb': ['numpy']}, "'ipynb' is now 'jupyter'"),
        ({'python': 'numpy'}, r"\['python'\] must be a list of requirement strings"),
        ({'python': [1]}, r"\['python'\] must be a list of requirement strings"),
        ({'python': [' ']}, r"\['python'\] must be a list of requirement strings"),
        ({'python': ['git+https://x.org/a']}, r"\['python'\] must be a list of requirement"),
    ],
)
def test_finalize_conf_invalid_dependencies_raises(dependencies: object, match: str):
    config = Mock(sphinx_examples_as_code_conf={'dependencies': dependencies})
    with pytest.raises(ConfigError, match=match):
        seac._finalize_conf(Mock(), config)


def test_finalize_conf_accepts_dependencies():
    dependencies = {'jupyter': ['pyvista[jupyter]', 'numpy; python_version<"3.12"']}
    config = Mock(sphinx_examples_as_code_conf={'dependencies': dependencies})
    seac._finalize_conf(Mock(), config)
    assert config.sphinx_examples_as_code_conf['dependencies'] == dependencies


@pytest.mark.parametrize('requires_python', [3.10, '', ['>=3.10'], '3.10'])
def test_finalize_conf_invalid_requires_python_raises(requires_python: object):
    config = Mock(sphinx_examples_as_code_conf={'requires_python': requires_python})
    with pytest.raises(ConfigError, match=r"\['requires_python'\] must be a specifier string"):
        seac._finalize_conf(Mock(), config)


def test_finalize_conf_accepts_requires_python_string():
    config = Mock(sphinx_examples_as_code_conf={'requires_python': '>=3.10'})
    seac._finalize_conf(Mock(), config)
    assert config.sphinx_examples_as_code_conf['requires_python'] == '>=3.10'


@pytest.mark.parametrize('export_dir', ['', 1, ['out']])
def test_finalize_conf_invalid_export_dir_raises(export_dir: object):
    config = Mock(sphinx_examples_as_code_conf={'export_dir': export_dir})
    with pytest.raises(ConfigError, match=r"\['export_dir'\] must be a path"):
        seac._finalize_conf(Mock(), config)


@pytest.mark.parametrize('export_sources', [['pages'], 'gallery,pages', ('gallery',)])
def test_finalize_conf_invalid_export_sources_raises(export_sources: object):
    config = Mock(sphinx_examples_as_code_conf={'export_sources': export_sources})
    with pytest.raises(ConfigError, match=r"\['export_sources'\] must be a list"):
        seac._finalize_conf(Mock(), config)


@pytest.mark.parametrize(
    ('export_sources', 'expected'),
    [('gallery,docstrings', ['gallery', 'docstrings']), (['docstrings'], ['docstrings']), ([], [])],
)
def test_finalize_conf_accepts_export_sources(export_sources: object, expected: list[str]):
    config = Mock(sphinx_examples_as_code_conf={'export_sources': export_sources})
    seac._finalize_conf(Mock(), config)
    assert config.sphinx_examples_as_code_conf['export_sources'] == expected


@pytest.mark.parametrize('export_dir', ['_build/examples-as-code', Path('out'), None])
def test_finalize_conf_accepts_export_dir(export_dir: object):
    config = Mock(sphinx_examples_as_code_conf={'export_dir': export_dir})
    seac._finalize_conf(Mock(), config)
    assert config.sphinx_examples_as_code_conf['export_dir'] == export_dir


@pytest.fixture
def clear_documented_project():
    seac._documented_project.cache_clear()
    yield
    seac._documented_project.cache_clear()


def _installed_numpy() -> seac._DocumentedProject:
    dist = seac.importlib.metadata.distribution('numpy')
    major, minor = dist.version.split('.')[:2]
    return seac._DocumentedProject(
        'numpy', f'numpy>={major}.{minor}', dist.metadata['Requires-Python']
    )


@pytest.mark.parametrize('project', [None, '', 'Not An Installed Project'])
def test_documented_project_missing(project: str | None, clear_documented_project):
    assert seac._documented_project(project) is None


def test_documented_project_installed(clear_documented_project):
    assert seac._documented_project('NumPy') == _installed_numpy()


@pytest.mark.parametrize(
    ('version', 'pin'),
    [
        ('0.50.dev0', None),
        ('0.49.3.dev12+g1234abc', None),
        ('1.0rc1', None),
        ('not a version', None),
        ('0.49.2', 'pyvista>=0.49'),
        ('1.2.post1', 'pyvista>=1.2'),
        ('0.49.0+cu121', 'pyvista>=0.49'),
        ('2', 'pyvista>=2.0'),
    ],
)
def test_documented_project_pin(
    version: str, pin: str | None, monkeypatch: pytest.MonkeyPatch, clear_documented_project
):
    dist = Mock(version=version, metadata={'Requires-Python': '>=3.10'})
    dist.name = 'pyvista'
    monkeypatch.setattr(seac.importlib.metadata, 'distribution', lambda _name: dist)
    assert seac._documented_project('PyVista') == seac._DocumentedProject('pyvista', pin, '>=3.10')


def test_script_dependencies_extra_without_version_keeps_pin():
    pins = {'pyvista': 'pyvista>=0.49'}
    deps = seac._script_dependencies('import pyvista\n', ['pyvista[jupyter]'], pins)
    assert deps == ['pyvista[jupyter]>=0.49']


def test_script_dependencies_pins_only_imported_projects():
    pins = {'numpy': 'numpy>=2.0', 'pyvista': 'pyvista>=0.49'}
    assert seac._script_dependencies('import numpy\n', [], pins) == ['numpy>=2.0']


def test_script_dependencies_extra_overrides_pin():
    pins = {'numpy': 'numpy>=2.0'}
    assert seac._script_dependencies('import numpy\n', ['numpy<2'], pins) == ['numpy<2']


def _python_source_for(tmp_path: Path, project: str | None, rst: str) -> str:
    app = _mock_app(tmp_path)
    app.builder.download_support = True
    app.config.project = project
    app.config.sphinx_examples_as_code_conf = {
        **seac._CONF_DEFAULTS,
        'formats': ['python'],
        'script_metadata': True,
    }
    seac._process_doctree(app, _parse(rst), 'page')
    return next((tmp_path / '_downloads').rglob('*.py')).read_text(encoding='utf-8')


def test_script_metadata_documented_project_floor_and_pin(
    tmp_path: Path, fake_classifiers, clear_documented_project
):
    fake_classifiers({'numpy': ['Programming Language :: Python :: 3.14']})
    numpy = _installed_numpy()
    source = _python_source_for(tmp_path, 'NumPy', '.. rubric:: Examples\n\n>>> import numpy')
    assert f'# requires-python = "{numpy.requires_python},<3.15"\n' in source
    assert f'#     "{numpy.pin}",\n' in source


def test_script_metadata_documented_project_not_imported(
    tmp_path: Path, fake_classifiers, clear_documented_project
):
    fake_classifiers({'docutils': ['Programming Language :: Python :: 3.14']})
    source = _python_source_for(tmp_path, 'NumPy', '.. rubric:: Examples\n\n>>> import docutils')
    assert '# requires-python = "<3.15"\n' in source
    assert 'numpy' not in source


@pytest.fixture
def fake_requires(monkeypatch: pytest.MonkeyPatch):
    """Serve installed requirements from a dict."""

    def install(requires: dict[str, list[str]]) -> None:
        def fake(name: str) -> list[str]:
            if name not in requires:
                raise seac.importlib.metadata.PackageNotFoundError(name)
            return requires[name]

        monkeypatch.setattr(seac.importlib.metadata, 'requires', fake)

    seac._installed_requirements.cache_clear()
    yield install
    seac._installed_requirements.cache_clear()


def test_drop_covered_follows_extras_transitively(fake_requires):
    fake_requires(
        {
            'pyvista': ['numpy>=1.21', 'trame-pyvista[marimo]>=0.3; extra == "marimo"'],
            'trame-pyvista': ['marimo; extra == "marimo"'],
        }
    )
    deps = ['marimo', 'numpy', 'pyvista[marimo]', 'scipy']
    assert seac._drop_covered(deps) == ['pyvista[marimo]', 'scipy']
    assert seac._drop_covered(['marimo', 'numpy', 'pyvista']) == ['marimo', 'pyvista']


def test_drop_covered_keeps_pinned_platform_specific_and_cycles(fake_requires):
    fake_requires(
        {
            'pyvista': ['numpy', 'pooch; sys_platform == "linux"', 'cycle'],
            'cycle': ['pyvista'],
        }
    )
    deps = ['cycle', 'numpy>=2', 'pooch', 'pyvista']
    assert seac._drop_covered(deps) == deps


def test_drop_covered_without_metadata_keeps_everything(fake_requires):
    fake_requires({})
    assert seac._drop_covered(['numpy', 'pyvista']) == ['numpy', 'pyvista']
