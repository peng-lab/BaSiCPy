.. BaSiCPy documentation master file, created by
   sphinx-quickstart on Wed Jan 12 11:41:50 2022.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

|Docs|

BaSiCPy
=======

**Background and Shading Correction for Optical Microscopy.**

:mod:`BaSiCPy` is a microscopy image correction package in python (`MATLAB
<https://github.com/marrlab/BaSiC>`_ and `FIJI/ImageJ versions
<http://sites.imagej.net/BaSiC/>`_  are also available). It achieves high-accuracy with
significantly fewer input images, and works for diverse imaging conditions with no
manual parameters required. Moreover, :mod:`BaSiCPy` can correct temporal drift in
time-lapse microscopy data and thus improve continuous single-cell quantification.

.. Statement on updated algorith, GPU acceleration when available

.. image:: _static/img/outline.png
    :alt: BaSiCPy title figure
    :width: 900px
    :align: center
    :target: https://www.biorxiv.org/content/10.64898/2026.04.28.721386v2


Manuscript
----------

To learn more about BaSiCPy, please read our `preprint on bioRxiv
<https://www.biorxiv.org/content/10.64898/2026.04.28.721386v2>`_. If you use BaSiCPy in
your research, please cite this bioRxiv preprint rather than the original BaSiC paper in
*Nature Communications*:

    Liu, Y. *et al.* BaSiCPy: Scalable and Robust Shading Correction for Optical
    Microscopy Images. *bioRxiv* (2026). doi: `10.64898/2026.04.28.721386
    <https://www.biorxiv.org/content/10.64898/2026.04.28.721386v2>`_


Contributing to BaSiCPy
-----------------------

We are happy about any contributions! Before you start, check out our :doc:`contributing guide <contributing>`.

Please check our :doc:`code of conduct <codeofconduct>` before you contribute.

.. toctree::
   :caption: General
   :maxdepth: 2
   :hidden:

   installation
   tutorials
   api
   release_notes
   contributors
   contributing
   codeofconduct


.. |Docs| image:: https://img.shields.io/readthedocs/basicpy
    :target: https://basicpy.readthedocs.io/en/latest/
    :alt: Documentation
