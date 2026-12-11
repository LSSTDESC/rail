***********************
Pipeline Mode Notebooks
***********************

RAIL comes with several notebooks that demonstrate how to use it to analyze data in a
number of different ways.

Here we describe the various notebooks and suggest other ways in which you might study
the data.

================================
Starting out, overview notebooks
================================

We recommend starting with the :doc:`Goldenspike <../../pipeline_examples/rendered/goldenspike_examples/Goldenspike>`
notebook, which demonstrates a relatively simple end-to-end analysis.  This analysis
starts off by making a model that can be used to generate synthetic catalogs of
photometric data.  It then uses that model to create sets of synthetic data to train and
test per-object redshift estimators, i.e., estimators that compute p(z).  From there it
trains and tests a few estimators using some common algorithms.   It then evaluates the
performance of those estimators.   Finally, it shows a few methods that converts p(z)
for a set of objects to an ensemble distribution n(z).

The :doc:`estimation <../../pipeline_examples/rendered/estimation_examples/00_Quick_Start_in_Estimation>`
notebook focuses more on the estimation parts of the analysis, and demonstrates a few
additional estimation algorithms.

The :doc:`evaluation <../../pipeline_examples/rendered/evaluation_examples/01_Evaluation_by_Type>`
of the estimator performance is described in more depth in its own notebook.

Finally, we have collected demonstrations of :doc:`useful utilities <../../pipeline_examples/rendered/core_examples/index>`
to explore which packages and algorithms are available in the current RAIL installation.


=========================================
Deeper dives into synthetic data creation
=========================================

The notebooks in the :doc:`creation directory <../../pipeline_examples/rendered/creation_examples/index>`
demonstrate how how to generate synthetic photometric data, and also how to
"degrade" the synthetic data by applying various effects to the data.

These notebooks demonstrate utilities that can be used to prepare data for analysis,
e.g., by converting fluxes to magnitudes and applying dereddening,
and by :doc:`converting fluxes to hyperbolic magnitudes <../../pipeline_examples/rendered/core_examples/03_Hyperbolic_Magnitude>`.


=====================================
Examples of using specific estimators
=====================================

The notebooks in :doc:`this directory <../../pipeline_examples/rendered/estimation_examples/index>`
demonstrate specific p(z) estimators in more detail. For example,
the :doc:`CMNN <../../pipeline_examples/rendered/estimation_examples/04_CMNN>`,
:doc:`GPz <../../pipeline_examples/rendered/estimation_examples/06_GPz>`
and :doc:`NZDIR <../../pipeline_examples/rendered/estimation_examples/07_NZDir>`
algorithms.

These two notebooks demonstrate self-organizing map (SOM) based algorithms that estimate
the ensemble n(z) distribution: :doc:`the first <../../pipeline_examples/rendered/estimation_examples/11_SomocluSOM>`
works with the SOM directly, while :doc:`the second <../../pipeline_examples/rendered/estimation_examples/12_SomocluSOM_Quality_Control>`
clusters the SOM cells to reduce statistical fluctuations.

Finally, the :doc:`test_sampled_summarizers notebook <../../pipeline_examples/rendered/estimation_examples/13_Sampled_Summarizers>`
demonstrates converting collections of per-object p(z) estimates to ensemble n(z)
estimates.


====================================
Deeper explanations of rail concepts
====================================

This notebook demonstrates how to :doc:`convert a notebook into a ceci analysis pipeline <../../pipeline_examples/rendered/core_examples/05_Build_Save_Load_Run_Pipeline>`.

.. Removed because of updates to the DataStore that no longer require user interaction
.. This notebook explains the concept of the Data Store
.. that keeps track of the data being used in an analysis pipeline, and which can be used
.. to interactively access data.

Additionally, the :doc:`Iterate_Tabular_Data notebook <../../pipeline_examples/rendered/core_examples/04_Iterate_Tabular_Data>`
demonstrates the mechanisms we use to iterate over tabular data, which is needed to
avoid reading entire object catalogs into memory.

.. toctree::
   :hidden:
   :maxdepth: 3
   :caption: Pipeline Notebooks

   ../../pipeline_examples/rendered/core_examples/index
   ../../pipeline_examples/rendered/creation_examples/index
   ../../pipeline_examples/rendered/estimation_examples/index
   ../../pipeline_examples/rendered/evaluation_examples/index
   ../../pipeline_examples/rendered/goldenspike_examples/index
