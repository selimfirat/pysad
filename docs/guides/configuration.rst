.. meta::
   :description: Configure pysad-live, the pysad.mcp server, and the optional PyO3 kernels.

Configure PySAD
===============

This guide brings together configuration for three parts of PySAD: the ``pysad-live`` command, the ``pysad.mcp`` server, and the optional PyO3 kernels. Each section links to the guide with the full details.

pysad-live
----------

Install PySAD to get the ``pysad-live`` command:

.. code-block:: console

   $ pip install pysad

Run it without options to score the built-in synthetic stream with LODA in the terminal:

.. code-block:: console

   $ pysad-live

Pass extra detector or calibrator constructor arguments as JSON strings with ``--detector-kwargs`` and ``--calibrator-kwargs``. Use ``--detector-seed`` to set the random seed (default is 42).

See :doc:`/guides/live_dashboard` for the full option list (data source, detector and calibrator, display, web dashboard, and output) and :doc:`/api/live` for the command reference.

pysad.mcp
---------

The :mod:`pysad.mcp` module exposes PySAD detectors, drift meters, and explainability through the Model Context Protocol (MCP). Install the optional extra:

.. code-block:: console

   $ pip install pysad[mcp]

Run the server:

.. code-block:: console

   $ pysad-mcp

Or run the module directly:

.. code-block:: console

   $ python -m pysad.mcp.server

The server uses stdio transport, so it needs no network port or host. Connect an MCP client such as Claude Desktop, Cursor, or VS Code. See :doc:`/guides/mcp` for the client configuration and the list of tools.

Optional PyO3 kernels
---------------------

PySAD works with pure NumPy. Install the ``pysad[kernels]`` extra to speed up the traversal hot path of some detectors:

.. code-block:: console

   $ pip install "pysad[kernels]"

HalfSpaceTrees and RobustRandomCutForest use the available tree kernels automatically. LODA and StreamKMPlusPlus use NumPy by default. Set ``use_rust=True`` to use the density kernel for LODA or the weighted Lloyd kernel for StreamKMPlusPlus.

.. code-block:: python

   from pysad.models import LODA, StreamKMPlusPlus

   model = LODA(use_rust=True, random_state=0)
   model = StreamKMPlusPlus(use_rust=True, random_state=0)

If a kernel is unavailable, the detector uses NumPy. Pickles store the option and model arrays, so they also work without the extension.

See :doc:`/benchmarks/kernels` for the traversal timings of the optional kernels.

Next steps
----------

- :doc:`/guides/live_dashboard` shows how to watch streaming scores and alerts as points arrive.
- :doc:`/guides/mcp` explains the MCP client configuration and tools.
- :doc:`/guides/production` covers warm-up from history, per-source detectors, and latency measurement.
- :doc:`/benchmarks/kernels` times the optional kernels.
