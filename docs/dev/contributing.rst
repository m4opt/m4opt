.. highlight:: sh

Contributing
============

AI policy
---------

Contributions must adhere to `Astropy's policy on the use of generative AI
<https://github.com/astropy/astropy-project/blob/main/policies/ai-policy.md>`_.

Code formatting
---------------

This project uses `pre-commit <https://pre-commit.com>`_ to automatically check
and fix code formatting each time that you make a commit. Before preparing a
pull request, please install pre-commit and configure it by running the
following commands once while in the directory where you have cloned the source
code::

    $ pip install pre-commit
    $ pre-commit install

If you like, you can use `prek <https://prek.j178.dev>`_ as a faster drop-in
replacement for the pre-commit tool.
