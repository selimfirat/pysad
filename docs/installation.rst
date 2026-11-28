Installation
============

.. container:: actions

   .. image:: https://img.shields.io/badge/Hugging%20Face-Playground-00757a?style=flat-square&logo=huggingface&logoColor=white&labelColor=0d1b22
      :target: https://huggingface.co/spaces/selimfirat/pysad-playground
      :alt: Open in Hugging Face Spaces

   .. image:: https://img.shields.io/badge/Hugging%20Face-Benchmarks%20%26%20Selector-00757a?style=flat-square&logo=huggingface&logoColor=white&labelColor=0d1b22
      :target: https://huggingface.co/spaces/selimfirat/pysad-benchmark
      :alt: Open Benchmarks and Detector Selector

   .. image:: https://img.shields.io/badge/JupyterLite-Notebooks-00757a?style=flat-square&logo=jupyter&logoColor=white&labelColor=0d1b22
      :target: https://selimfirat-pysad-playground.static.hf.space/notebooks/lab/index.html?path=nyc_taxi_alerts.ipynb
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

pip and conda install the runtime dependencies listed below. PySAD has no optional extras. Integrations with external libraries require those libraries separately. See `Install integration libraries`_ below.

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
