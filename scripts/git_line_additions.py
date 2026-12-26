#
# Copyright 2018-2026 the orix developers
#
# This file is part of orix.
#
# orix is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# orix is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with orix. If not, see <http://www.gnu.org/licenses/>.
#

"""Print historical line additions per contributor, in descending order.

Notebook files are excluded, and contributor names are merged using
.mailmap. Use this to check the order of ``__credits__`` in
orix/__init__.py.

Run with::

    python scripts/git_line_additions.py
"""

from pathlib import Path
import subprocess


def git_line_additions() -> dict[str, int]:
    """Return the number of lines added per author in the git history.

    Returns
    -------
    additions
        Number of lines added per author, sorted in descending order.

    Notes
    -----
    Every line added in a commit counts, also if it was later changed or
    removed. Merge commits, notebooks, and binary files are not counted.
    """
    process = subprocess.run(
        ["git", "log", "--numstat", "--format=@%aN", "--", ":!*.ipynb"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        check=True,
        encoding="utf-8",
    )

    additions = {}
    author = ""
    for line in process.stdout.splitlines():
        if line.startswith("@"):
            author = line[1:]
            additions.setdefault(author, 0)
        elif line:
            # Added, deleted and path, separated by tabs. The number of
            # added lines is "-" for binary files.
            added = line.split("\t")[0]
            if added != "-":
                additions[author] += int(added)

    return dict(sorted(additions.items(), key=lambda item: item[1], reverse=True))


if __name__ == "__main__":
    for author, n_lines in git_line_additions().items():
        print(f"{n_lines:>7} {author}")
