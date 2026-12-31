### Requirements
- Read the [contributing guide](https://orix.readthedocs.io/en/stable/dev/index.html).
- Filling out the template; it helps the review process and it is useful to summarise the PR.
- This template can be updated during the progression of the PR to summarise its status.

*You can delete this section after you've read it.*

### Description of the change


### Progress of the PR
- [ ] [Docstrings for all functions](https://numpydoc.readthedocs.io/en/latest/example.html)
- [ ] Unit tests with pytest for all lines
- [ ] Clean code style by [running black via pre-commit](https://orix.readthedocs.io/en/latest/dev/code_style.html)

### Minimal example of the bug fix or new feature
```python
>>> import orix.vector as ove
>>> v = ove.Vector3d([1, 1, 1])
>>> # Your new feature...
```

*Note that this example can be useful to update the user guide.*

### AI-assisted contribution?
See the [orix AI policy](https://github.com/pyxem/orix/blob/main/AI-POLICY.md).

- [ ] Human-only contribution
- [ ] AI-assisted contribution: every AI-assisted commit carries `Assisted-by: <tool>:<model>` and no AI `Co-authored-by:` trailer

### For reviewers
<!-- Don't remove the checklist below. -->
- [ ] The PR title is short, concise, and will make sense 1 year later.
- [ ] New functions are imported in corresponding `__init__.pyi`.
- [ ] New features, API changes, and deprecations are mentioned in the unreleased
      section in `CHANGELOG.rst`.
- [ ] Files with a BSD 3-Clause license do not import from GPLv3+ software.
- [ ] Contributor(s) are listed correctly in `__credits__` in `orix/__init__.py` and in
      `.zenodo.json`.