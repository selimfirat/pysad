Installation
============

.. container:: actions

   .. image:: https://img.shields.io/badge/Hugging%20Face-PySAD%20Space-00757a?style=flat-square&logo=huggingface&logoColor=white&labelColor=0d1b22
      :target: https://huggingface.co/spaces/selimfirat/pysad-space
      :alt: Open PySAD Space on Hugging Face

   .. image:: https://img.shields.io/badge/Playground-WebAssembly-00757a?style=flat-square&logo=huggingface&logoColor=white&labelColor=0d1b22
      :target: https://selimfirat-pysad-space.static.hf.space/?tab=playground
      :alt: Open Playground in PySAD Space

   .. image:: https://img.shields.io/badge/JupyterLite-Notebooks-00757a?style=flat-square&logo=jupyter&logoColor=white&labelColor=0d1b22
      :target: https://selimfirat-pysad-space.static.hf.space/?tab=notebooks&path=nyc_taxi_alerts.ipynb
      :alt: Open in JupyterLite

   .. image:: https://img.shields.io/badge/Colab-Open%20Notebook-00757a?style=flat-square&logo=googlecolab&logoColor=white&labelColor=0d1b22
      :target: https://colab.research.google.com/github/selimfirat/pysad/blob/master/examples/quickstart.ipynb
      :alt: Open in Colab

PySAD supports Python 3.11 to 3.14 on Linux, macOS and Windows.

Install from PyPI
-----------------

.. code-block:: console

   $ pip install pysad

To upgrade an existing installation, add ``-U``:

.. code-block:: console

   $ pip install -U pysad

Install from conda-forge
------------------------

To install with conda:

.. code-block:: console

   $ conda install -c conda-forge pysad

Or with mamba:

.. code-block:: console

   $ mamba install -c conda-forge pysad

Or with pixi:

.. code-block:: console

   $ pixi add pysad

Install from source
-------------------

To use the newest unreleased changes, install from the ``master`` branch on GitHub:

.. code-block:: console

   $ pip install git+https://github.com/selimfirat/pysad.git

To change the code, see :doc:`contributing`.

Dependencies
------------

pip and conda install the runtime dependencies listed below. Optional extras add the MCP server and Rust kernels. Integrations with external libraries require those libraries separately. See `Install integration libraries`_ below.

.. list-table::
   :header-rows: 1
   :widths: 25 20 55

   * - Package
     - Minimum version
     - Used for
   * - NumPy
     - 1.23
     - Arrays in every component
   * - scikit-learn
     - 1.4.2
     - Random state handling, random projections, random Fourier features, metrics and the Isolation Forest in :class:`~pysad.models.IForestASD`
   * - SciPy
     - 1.13.0
     - Statistical tests, distances, the error function and loading the benchmark datasets

Optional extras
---------------

PySAD provides two optional extras:

- ``pip install "pysad[mcp]"`` installs the ``mcp`` package (``>=2.0.0,<3``) for the :doc:`MCP server <guides/mcp>`.
- ``pip install "pysad[kernels]"`` installs ``pysad_kernels`` (``>=0.2.0``), which provides 89 Rust engines accelerating 63 detectors, 9 preprocessors/projectors/parsers, 7 postprocessors/filters, 5 probability calibrators, 4 drift meters, 2 metrics, and fused pipelines automatically (see :doc:`benchmarks/kernels`).

Other languages
---------------

PySAD's Rust streaming engine is also packaged outside Python:

- **Rust**: ``cargo add pysad`` installs the native crate from crates.io.
- **C11 and C++20**: ``brew install selimfirat/tap/pysad`` installs headers, shared/static libraries, CMake config, and ``pkg-config`` metadata; prebuilt archives for Linux, macOS, and Windows are published on GitHub Releases.
- **JavaScript and TypeScript (WebAssembly)**: ``npm install pysad`` installs universal Node.js and browser ESM bindings built with ``wasm-bindgen``.

Install integration libraries
-----------------------------

To run a PyOD detector through :mod:`pysad.integrations`, install PyOD with ``pip install pyod`` or ``conda install -c conda-forge pyod``. See :doc:`guides/pyod` for usage.

To run a River forecaster through :class:`~pysad.integrations.PredictiveAnomalyDetector`, install River with ``pip install river``.

Test the installation
---------------------

To test the installation, run this command. It prints the installed version:

.. code-block:: console

   $ python -c "import pysad; print(pysad.__version__)"
   |release|
