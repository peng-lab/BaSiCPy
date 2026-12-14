Installation
============

Starting from version **2.0.0**, BaSiCPy uses `PyTorch <https://pytorch.org/>`_ as its backend.
This is the recommended version of BaSiCPy. The earlier JAX-based versions (1.x) are no longer
maintained.

BaSiCPy requires Python >= 3.9. We highly recommend using a ``conda`` virtual environment to
install and run BaSiCPy.

PyPI
----

CPU version
~~~~~~~~~~~

To use BaSiCPy with CPU, install BaSiCPy using:

.. code-block:: bash

   conda create -n basicpy python=3.11
   conda activate basicpy
   pip install basicpy

BaSiCPy has been tested on Linux, Windows and macOS.

GPU version
~~~~~~~~~~~

To use BaSiCPy with GPU:

* Set up PyTorch according to your own system setting, following the
  `official guideline <https://pytorch.org/get-started/locally/>`_.
* Install BaSiCPy following the instructions under Section `CPU version`_.

To check whether PyTorch can access your GPU, run:

.. code-block:: bash

   python -c "import torch; print(torch.cuda.is_available())"

Development version
-------------------

To work with the latest development version, install from GitHub using:

.. code-block:: bash

   pip install git+https://github.com/peng-lab/BaSiCPy.git

To install with development dependencies (e.g., for testing or contributing), use:

.. code-block:: bash

   git clone https://github.com/peng-lab/BaSiCPy.git
   cd BaSiCPy
   pip install -e '.[dev]'

Legacy JAX version
------------------

.. note::

   The JAX-based versions of BaSiCPy (1.x) are **no longer maintained**, and we recommend
   using version 2.0.0 or later. If you still need the JAX-based implementation, e.g., to
   reproduce earlier results, you can install the last JAX-based release with:

   .. code-block:: bash

      pip install "basicpy<2.0.0"
