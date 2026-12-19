.. _coding_with_ai_assistants:

=========================
Coding with AI assistants
=========================

orix welcomes contributions produced with the help of AI assistants, as long as
contributors review, understand, and take full responsibility for the code they submit.
All contributions, regardless of how they were authored, must pass the same quality bar.

The HyperSpy project has a great guide on how to
:doc:`code with AI assistants <hyperspy:dev_guide/coding_with_ai>`, detailing what the
developers see as the advantages of AI assistants in code development, as well as the
asymmetric burden AI tools can place on reviewers.
This guide also applies to how development with AI assistants is done in orix.

If AI tools assist in producing a commit, an ``Assisted-by:`` git trailer must be
included::

    Assisted-by: <tool-name>:<model-version>

Examples::

    Assisted-by: OpenCode:deepseek-4.0-pro
    Assisted-by: Kilo Code:kimi-2.6

The ``<tool-name>`` is the code-generating tool you are directly interacting with, your
editor's AI assistant.
If you use an orchestration layer or wrapper on top of that tool, attribute to the
underlying tool, not the wrapper.
