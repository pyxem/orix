.. _ai_policy-label:

Policy for reporting AI-assisted contributions
==============================================

For the time being, ORIX has chosen to adopt a similar AI policy to the
Linux Kernel. If AI tools assist in producing a commit, an ``Assisted-by:``
git trailer must be included.

**Format**::

    Assisted-by: <tool-name>:<model-version>

**Examples**::

    Assisted-by: OpenCode:deepseek-4.0-pro
    Assisted-by: Kilo Code:kimi-2.6

The ``<tool-name>`` is the code-generating tool you are directly
interacting with — your editor's AI assistant.  If you use an orchestration
layer or wrapper on top of that tool, attribute to the underlying tool, not the
wrapper.

As of version 2.5.0, the HyperSpy project has included 
`the following page <https://hyperspy.org/hyperspy-doc/v2.5.0/dev_guide/coding_with_ai.html>`_
in their Contributing Guide detailing what the developers see as the
advantages of AI-assistants in code development, as well as the asymmetric
burden AI tools can place on reviewers when used a certain way. The ORIX
developers are generally in agreement with the opinions expressed there, and
have chosen to also adopt the same AI reporting policy, which in turn is
based off the Linux Kernel/

If AI tools assist in producing a commit, an ``Assisted-by:`` git trailer
must be included.

**Format**::

    Assisted-by: <tool-name>:<model-version>

**Examples**::

    Assisted-by: OpenCode:deepseek-4.0-pro
    Assisted-by: Kilo Code:kimi-2.6

The ``<tool-name>`` is the code-generating tool you are directly
interacting with — your editor's AI assistant.  If you use an orchestration
layer or wrapper on top of that tool, attribute to the underlying tool, not the
wrapper.

As more AI-Assisted commits become a part of ORIX, contributors can expect
this policy to be updated and refined. please check back regularly if you
are interested in contributing to ORIX with the help of agentic AI.

