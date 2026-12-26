# orix

Python library for handling crystal orientation mapping data.
The contributor guide in `doc/dev/` is the full reference; this file covers what is easy to
get wrong.

## Commands

```bash
pip install --editable ".[dev]"                         # Tests, docs and formatting
pytest orix/tests/test_vector3d/test_miller.py          # Focused tests
pytest --pyargs orix -n auto                            # All tests, in parallel
pytest --pyargs orix -n auto --slow                     # Include tests marked slow, as in CI
pytest orix --doctest-modules --ignore-glob=orix/tests  # Docstring examples
black . && isort .                                      # Format
cd doc && make html                                     # Build docs, runs notebooks and examples
```

- Some docstring examples already fail, and CI doesn't fail on them. Compare with the
  result before your change.
- Some `orix.data` tests download small datasets.

## Code

- Add public imports to `__init__.pyi`, including `__all__`, not to `__init__.py`. The
  latter only sets up lazy loading. See `doc/dev/importing.rst`.
- Some imports are ordered to avoid circular imports. Keep the `isort: off`/`isort: skip`
  comments.
- Limit comments and docstrings to 72 characters where possible, and code to 88.
- Write numpydoc docstrings with types in the signature only, not in the docstring. Use
  `X | None` and `list[]`, not `Optional` and `List`.
- Follow the notation for rotations, vectors etc. in
  `doc/dev/building_writing_documentation.rst`.
- Don't break public API without a deprecation in a prior minor release. Use `deprecated`
  and `deprecated_argument` from `orix/utils/_deprecation.py`.
- Optional dependencies are listed in both `pyproject.toml` and
  `orix/utils/_constants.py`. Guard their use with `installed` or
  `verify_dependency_or_raise()` from the latter.
- New files get the GPL header in `.license.tmpl`. Files with a BSD header must not import
  GPL code, including other parts of orix. See `doc/dev/licensing_considerations.rst`.

## Tests

- Cover all new lines. Reuse the fixtures in `orix/tests/conftest.py`.
- Test Numba functions both directly, `func()`, and as Python, `func.py_func()`. Only the
  latter counts towards coverage.

## Documentation

- Add user-facing changes to "Unreleased" in `CHANGELOG.rst`.
- Notebooks are ignored by git, so add them with `git add -f`. Store them without cell
  output unless they are too expensive to run on Read the Docs. Format them with
  `black --line-length 77`.
- Don't edit `doc/examples/` or `doc/reference/generated/`, which are generated. Edit
  `examples/` or the docstrings instead.

## Commits and pull requests

- Branch off `develop` for features and `main` for bug fixes, and target the same branch.
- Add the trailer `Assisted-by: <tool-name>:<model-version>` to every AI-assisted commit.
  Never add an AI tool as `Co-authored-by`; a commit hook and CI check for this. See
  `doc/dev/coding_with_ai_assistants.rst`.
- Fill out `.github/pull_request_template.md`. The contributor must review, understand and
  take responsibility for all changes.