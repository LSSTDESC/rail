Test Sampled Summarizers
========================

**Author:** Sam Schmidt

**Last successfully run:** April 26, 2023

June 28 update: I modified the summarizers to output not just N sample
N(z) distributions (saved to the file specified via the ``output``
keyword), but also the single fiducial N(z) estimate (saved to the file
specified via the ``single_NZ`` keyword). I also updated NZDir and
included it in this example notebook

**NOTE:** This notebook takes a lot of memory and may not be able to run
on your laptop

**Note:** If you’re planning to run this in a notebook, you may want to
use interactive mode instead. See
`Sampled_Summarizers.ipynb <https://github.com/LSSTDESC/rail/blob/main/interactive_examples/estimation_examples/Sampled_Summarizers.ipynb>`__
in the ``interactive_examples/estimation_examples/`` folder for a
version of this notebook in interactive mode.

.. code:: ipython3

    import os
    import rail
    import numpy as np
    import pandas as pd
    import tables_io
    import matplotlib.pyplot as plt
    %matplotlib inline

.. code:: ipython3

    from rail.estimation.algos.k_nearneigh import KNearNeighInformer, KNearNeighEstimator

.. code:: ipython3

    from rail.estimation.algos.var_inf import VarInfStackSummarizer
    from rail.estimation.algos.naive_stack import NaiveStackSummarizer
    from rail.estimation.algos.point_est_hist import PointEstHistSummarizer
    from rail.estimation.algos.nz_dir import NZDirInformer, NZDirSummarizer
    from rail.core.data import TableHandle, QPHandle
    from rail.core.stage import RailStage

.. code:: ipython3

    import qp

To create some N(z) distributions, we’ll want some PDFs to work with
first, for a quick demo let’s just run some photo-z’s using the
KNearNeighEstimator estimator using the 10,000 training galaxies to
generate ~20,000 PDFs using data from healpix 9816 of cosmoDC2_v1.1.4
that are included in the RAIL repo:

.. code:: ipython3

    knn_dict = dict(zmin=0.0, zmax=3.0, nzbins=301, trainfrac=0.75,
                    sigma_grid_min=0.01, sigma_grid_max=0.07, ngrid_sigma=10,
                    nneigh_min=3, nneigh_max=7, hdf5_groupname='photometry')

.. code:: ipython3

    pz_train = KNearNeighInformer.make_stage(name='inform_KNN', model='demo_knn.pkl', **knn_dict)

.. code:: ipython3

    # Load up the example healpix 9816 data and stick in the DataStore
    from rail.utils.path_utils import find_rail_file
    trainFile = find_rail_file('examples_data/testdata/test_dc2_training_9816.hdf5')
    testFile = find_rail_file('examples_data/testdata/test_dc2_validation_9816.hdf5')
    training_data = tables_io.read(trainFile)
    test_data = tables_io.read(testFile)

.. code:: ipython3

    # train knnpz
    pz_train.inform(training_data)


.. parsed-literal::

    [2m2026-12-09 19:21:57[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, inform_KNN[0m


.. parsed-literal::

    [2m2026-12-09 19:21:58[0m [[32m[1minfo     [0m] [1msplit into 7669 training and 2556 validation samples[0m


.. parsed-literal::

    [2m2026-12-09 19:21:58[0m [[32m[1minfo     [0m] [1mfinding best fit sigma and NNeigh...[0m


.. parsed-literal::

    [2m2026-12-09 19:22:04[0m [[32m[1minfo     [0m] [1m
    
    
    best fit values are sigma=0.023333333333333334 and numneigh=7
    
    
    [0m


.. parsed-literal::

    [2m2026-12-09 19:22:04[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model_inform_KNN: inprogress_demo_knn.pkl, inform_KNN[0m




.. parsed-literal::

    <rail.core.data.ModelHandle at 0x312461e80>



.. code:: ipython3

    pz = KNearNeighEstimator.make_stage(name='KNN', hdf5_groupname='photometry',
                                  model=pz_train.get_handle('model'))
    qp_data = pz.estimate(test_data)


.. parsed-literal::

    [2m2026-12-09 19:22:04[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, KNN[0m


.. parsed-literal::

    [2m2026-12-09 19:22:04[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model_inform_KNN: <class 'rail.core.data.ModelHandle'> demo_knn.pkl, (wd), KNN[0m


.. parsed-literal::

    [2m2026-12-09 19:22:04[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 20,449[0m


.. parsed-literal::

    [2m2026-12-09 19:22:04[0m [[32m[1minfo     [0m] [1mProcess 0 estimating PZ PDF for rows 0 - 20,449[0m


.. parsed-literal::

    [2m2026-12-09 19:22:06[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_KNN: inprogress_output_KNN.hdf5, KNN[0m


So, ``qp_data`` now contains the 20,000 PDFs from KNearNeighEstimator,
we can feed this in to three summarizers to generate an overall N(z)
distribution. We won’t bother with any tomographic selections for this
demo, just the overall N(z). It is stored as ``qp_data``, but has also
been saved to disk as ``output_KNN.fits`` as an astropy table. If you
want to read in this data to grab the qp Ensemble at a later stage, you
can do this via qp with a ``ens = qp.read("output_KNN.fits")``

I coded up **quick and dirty** bootstrap versions of the
``NaiveStackSummarizer``, ``PointEstHistSummarizer``, and
``VarInference`` sumarizers. These are not optimized, not parallel
(issue created for future update), but they do produce N different
bootstrap realizations of the overall N(z) which are returned as a qp
Ensemble (Note: the previous versions of these degraders returned only
the single overall N(z) rather than samples).

Naive Stack
-----------

Naive stack just “stacks” i.e. sums up, the PDFs and returns a qp.interp
distribution with bins defined by np.linspace(zmin, zmax, nzbins), we
will create a stack with 41 bins and generate 20 bootstrap realizations

.. code:: ipython3

    stacker = NaiveStackSummarizer.make_stage(zmin=0.0, zmax=3.0, nzbins=41, nsamples=20, output="Naive_samples.hdf5", single_NZ="NaiveStack_NZ.hdf5")

.. code:: ipython3

    naive_results = stacker.summarize(qp_data)


.. parsed-literal::

    [2m2026-12-09 19:22:06[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_KNN: None, NaiveStackSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 19:22:06[0m [[32m[1minfo     [0m] [1mProcess 0 running summarizer on chunk 0 - 10,000[0m


.. parsed-literal::

    [2m2026-12-09 19:22:06[0m [[32m[1minfo     [0m] [1mProcess 0 running summarizer on chunk 10,000 - 20,000[0m


.. parsed-literal::

    [2m2026-12-09 19:22:07[0m [[32m[1minfo     [0m] [1mProcess 0 running summarizer on chunk 20,000 - 20,449[0m


.. parsed-literal::

    [2m2026-12-09 19:22:07[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_Naive_samples.hdf5, NaiveStackSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 19:22:07[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_NZ: inprogress_NaiveStack_NZ.hdf5, NaiveStackSummarizer[0m


The results are now in naive_results, but because of the DataStore, the
actual *ensemble* is stored in ``.data``, let’s grab the ensemble and
plot a few of the bootstrap sample N(z) estimates:

.. code:: ipython3

    newens = naive_results.data

.. code:: ipython3

    fig, axs = plt.subplots(figsize=(8,6))
    for i in range(0, 20, 2):
        newens[i].plot_native(axes=axs, label=f"sample {i}")
    axs.plot([0,3],[0,0],'k--')
    axs.set_xlim(0,3)
    axs.legend(loc='upper right')




.. parsed-literal::

    <matplotlib.legend.Legend at 0x312461d30>




.. image:: 13_Sampled_Summarizers_files/13_Sampled_Summarizers_18_1.png


The summarizer also outputs a **second** file containing the fiducial
N(z). We saved the fiducial N(z) in the file “NaiveStack_NZ.hdf5”, let’s
grab the N(z) estimate with qp and plot it with the native plotter:

.. code:: ipython3

    naive_nz = qp.read("NaiveStack_NZ.hdf5")
    naive_nz.plot_native(xlim=(0,3))




.. parsed-literal::

    <Axes: xlabel='redshift', ylabel='p(z)'>




.. image:: 13_Sampled_Summarizers_files/13_Sampled_Summarizers_20_1.png


Point Estimate Hist
-------------------

PointEstHistSummarizer takes the point estimate mode of each PDF and
then histograms these, we’ll again generate 41 bootstrap samples of this
and plot a few of the resultant histograms. Note: For some reason the
plotting on the histogram distribution in qp is a little wonky, it
appears alpha is broken, so this plot is not the best:

.. code:: ipython3

    pointy = PointEstHistSummarizer.make_stage(zmin=0.0, zmax=3.0, nzbins=41, n_samples=20, single_NZ="point_NZ.hdf5", output="point_samples.hdf5")

.. code:: ipython3

    %%time
    pointy_results = pointy.summarize(qp_data)


.. parsed-literal::

    [2m2026-12-09 19:22:08[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_KNN: None, PointEstHistSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 19:22:08[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 10,000[0m


.. parsed-literal::

    [2m2026-12-09 19:22:08[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 10,000 - 20,000[0m


.. parsed-literal::

    [2m2026-12-09 19:22:08[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 20,000 - 20,449[0m


.. parsed-literal::

    [2m2026-12-09 19:22:08[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_point_samples.hdf5, PointEstHistSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 19:22:08[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_NZ: inprogress_point_NZ.hdf5, PointEstHistSummarizer[0m


.. parsed-literal::

    CPU times: user 167 ms, sys: 2.76 ms, total: 170 ms
    Wall time: 170 ms


.. code:: ipython3

    pens = pointy_results.data

.. code:: ipython3

    fig, axs = plt.subplots(figsize=(8,6))
    pens[0].plot_native(axes=axs, fc = [0, 0, 1, 0.01])
    pens[1].plot_native(axes=axs, fc = [0, 1, 0, 0.01])
    pens[4].plot_native(axes=axs, fc = [1, 0, 0, 0.01])
    axs.set_xlim(0,3)
    axs.legend()




.. parsed-literal::

    <matplotlib.legend.Legend at 0x35395dfd0>




.. image:: 13_Sampled_Summarizers_files/13_Sampled_Summarizers_25_1.png


Again, we have saved the fiducial N(z) in a separate file,
“point_NZ.hdf5”, we could read that data in if we desired.

VarInfStackSummarizer
---------------------

VarInfStackSummarizer implements Markus’ variational inference scheme
and returns qp.interp gridded distribution. VarInfStackSummarizer tends
to get a little wonky if you use too many bins, so we’ll only use 25
bins. Again let’s generate 20 samples and plot a few:

.. code:: ipython3

    runner=VarInfStackSummarizer.make_stage(name='test_varinf', zmin=0.0,zmax=3.0,nzbins=25, n_iter=10, n_samples=20,
                                        output="sampletest.hdf5", single_NZ="varinf_NZ.hdf5")

.. code:: ipython3

    %%time
    varinf_results = runner.summarize(qp_data)


.. parsed-literal::

    [2m2026-12-09 19:22:08[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_KNN: None, test_varinf[0m


.. parsed-literal::

    [2m2026-12-09 19:22:08[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 20,449[0m


.. parsed-literal::

    [2m2026-12-09 19:22:08[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_test_varinf: inprogress_sampletest.hdf5, test_varinf[0m


.. parsed-literal::

    [2m2026-12-09 19:22:08[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_NZ_test_varinf: inprogress_varinf_NZ.hdf5, test_varinf[0m


.. parsed-literal::

    CPU times: user 460 ms, sys: 35.6 ms, total: 495 ms
    Wall time: 495 ms


.. code:: ipython3

    vens = varinf_results.data
    vens




.. parsed-literal::

    Ensemble(the_class=interp,shape=(20, 25))



Let’s plot the fiducial N(z) for this distribution:

.. code:: ipython3

    varinf_nz = qp.read("varinf_NZ.hdf5")
    varinf_nz.plot_native(xlim=(0,3))




.. parsed-literal::

    <Axes: xlabel='redshift', ylabel='p(z)'>




.. image:: 13_Sampled_Summarizers_files/13_Sampled_Summarizers_32_1.png


NZDir
-----

NZDirSummarizer is a different type of summarizer, taking a weighted set
of neighbors to a set of training spectroscopic objects to reconstruct
the redshift distribution of the photometric sample. I implemented a
bootstrap of the **spectroscopic data** rather than the photometric
data, both because it was much easier computationally, and I think that
the spectroscopic variance is more important to take account of than
simple bootstrap of the large photometric sample. We must first run the
``inform_NZDir`` stage to train up the K nearest neigh tree used by
NZDirSummarizer, then we will run ``NZDirSummarizer`` to actually
construct the N(z) estimate.

Like PointEstHistSummarizer NZDirSummarizer returns a qp.hist ensemble
of samples

.. code:: ipython3

    inf_nz = NZDirInformer.make_stage(n_neigh=8, hdf5_groupname="photometry", model="nzdir_model.pkl")

.. code:: ipython3

    inf_nz.inform(training_data)


.. parsed-literal::

    [2m2026-12-09 19:22:09[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, NZDirInformer[0m


.. parsed-literal::

    [2m2026-12-09 19:22:09[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: inprogress_nzdir_model.pkl, NZDirInformer[0m




.. parsed-literal::

    <rail.core.data.ModelHandle at 0x353c55f90>



.. code:: ipython3

    nzd = NZDirSummarizer.make_stage(leafsize=20, zmin=0.0, zmax=3.0, nzbins=31, model="nzdir_model.pkl", hdf5_groupname='photometry',
                           output='NZDir_samples.hdf5', single_NZ='NZDir_NZ.hdf5')

.. code:: ipython3

    nzd_res = nzd.estimate(test_data)


.. parsed-literal::

    [2m2026-12-09 19:22:09[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, NZDirSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 19:22:09[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: nzdir_model.pkl, NZDirSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 19:22:09[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 20449[0m


.. parsed-literal::

    [2m2026-12-09 19:22:09[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_NZ: inprogress_NZDir_NZ.hdf5, NZDirSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 19:22:09[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_NZDir_samples.hdf5, NZDirSummarizer[0m


.. code:: ipython3

    nzd_ens = nzd_res.data

.. code:: ipython3

    nzdir_nz = qp.read("NZDir_NZ.hdf5")

.. code:: ipython3

    fig, axs = plt.subplots(figsize=(10,8))
    nzd_ens[0].plot_native(axes=axs, fc = [0, 0, 1, 0.01])
    nzd_ens[1].plot_native(axes=axs, fc = [0, 1, 0, 0.01])
    nzd_ens[4].plot_native(axes=axs, fc = [1, 0, 0, 0.01])
    axs.set_xlim(0,3)
    axs.legend()




.. parsed-literal::

    <matplotlib.legend.Legend at 0x353c42f90>




.. image:: 13_Sampled_Summarizers_files/13_Sampled_Summarizers_40_1.png


As we also wrote out the single estimate of N(z) we can read that data
from the second file written (specified by the ``single_NZ`` argument
given in NZDirSummarizer.make_stage above, in this case “NZDir_NZ.hdf5”)

.. code:: ipython3

    nzdir_nz = qp.read("NZDir_NZ.hdf5")

.. code:: ipython3

    nzdir_nz.plot_native(xlim=(0,3))




.. parsed-literal::

    <Axes: xlabel='redshift', ylabel='p(z)'>




.. image:: 13_Sampled_Summarizers_files/13_Sampled_Summarizers_43_1.png


Results
-------

All three results files are qp distributions, NaiveStackSummarizer and
VarInfStackSummarizer return qp.interp distributions while
PointEstHistSummarizer returns a qp.histogram distribution. Even with
the different distributions you can use qp functionality to do things
like determine the means, modes, etc… of the distributions. You could
then use the std dev of any of these to estimate a 1 sigma “shift”, etc…

.. code:: ipython3

    zgrid = np.linspace(0,3,41)
    names = ['naive', 'point', 'varinf', 'nzdir']
    enslist = [newens, pens, vens, nzd_ens]
    results_dict = {}
    for nm, en in zip(names, enslist):
        results_dict[f'{nm}_modes'] = en.mode(grid=zgrid).flatten()
        results_dict[f'{nm}_means'] = en.mean().flatten()
        results_dict[f'{nm}_std'] = en.std().flatten()

.. code:: ipython3

    results_dict




.. parsed-literal::

    {'naive_modes': array([0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.825, 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.825, 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.825, 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.825, 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.825,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.825, 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.825, 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.825, 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.825, 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.825, 0.9  , 0.9  , 0.9  ,
            0.9  , 0.825, 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.825,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.825, 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.825, 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.825,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.825, 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.825, 0.9  , 0.9  ,
            0.9  , 0.825, 0.9  , 0.9  , 0.825, 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.825, 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.825, 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.825, 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.825, 0.9  ,
            0.9  ]),
     'naive_means': array([0.90525911, 0.90743765, 0.90712293, 0.91003227, 0.90444681,
            0.90698816, 0.90546523, 0.90407164, 0.90559217, 0.90671026,
            0.90845648, 0.90389522, 0.90300545, 0.90185877, 0.90612701,
            0.91313288, 0.90947329, 0.91019564, 0.90785461, 0.9070428 ,
            0.90508315, 0.90377963, 0.90747849, 0.90417928, 0.90660332,
            0.90756469, 0.90696614, 0.89935196, 0.91160013, 0.90380735,
            0.91334269, 0.91405498, 0.90838117, 0.90392474, 0.90774165,
            0.90958924, 0.90979286, 0.91232995, 0.90512654, 0.91019356,
            0.9089157 , 0.90791331, 0.9091157 , 0.90703515, 0.90937704,
            0.90635434, 0.90430074, 0.90850793, 0.90067028, 0.91164407,
            0.90916815, 0.90915872, 0.90629277, 0.91203131, 0.90593659,
            0.90736968, 0.90863641, 0.90632105, 0.90130503, 0.9059221 ,
            0.90873032, 0.91048553, 0.90637157, 0.90750269, 0.91089272,
            0.91091458, 0.89872133, 0.90754057, 0.90653953, 0.90939087,
            0.91146664, 0.90676498, 0.90502489, 0.906712  , 0.91282207,
            0.90918683, 0.90418371, 0.91048467, 0.91169827, 0.91364553,
            0.90773932, 0.90873669, 0.90833988, 0.90595421, 0.91098435,
            0.90615788, 0.90753018, 0.91201419, 0.91572669, 0.90777956,
            0.9043106 , 0.9084024 , 0.90570557, 0.90763334, 0.90663732,
            0.90601005, 0.90359564, 0.91323857, 0.90021784, 0.90125846,
            0.90885533, 0.90880166, 0.90239317, 0.9078931 , 0.90317975,
            0.90834609, 0.90557147, 0.90548411, 0.90525618, 0.90755653,
            0.90527246, 0.91246186, 0.90383849, 0.90551832, 0.9072248 ,
            0.90811817, 0.9097529 , 0.91353959, 0.90986217, 0.90568657,
            0.90808492, 0.90464505, 0.90921002, 0.90454856, 0.91065758,
            0.90480107, 0.9130575 , 0.90750354, 0.90690265, 0.90900884,
            0.90777361, 0.90760603, 0.90895196, 0.89954109, 0.91037186,
            0.91084053, 0.9080272 , 0.90806847, 0.90849028, 0.90675369,
            0.90859408, 0.90647898, 0.90230361, 0.90752307, 0.90943971,
            0.90860264, 0.89713701, 0.90362637, 0.91040189, 0.90691773,
            0.9064305 , 0.90719968, 0.90473013, 0.91137763, 0.90767863,
            0.90828885, 0.90481557, 0.90611176, 0.91055425, 0.90816182,
            0.90466054, 0.90560983, 0.90613627, 0.90682302, 0.90605218,
            0.91089471, 0.90362109, 0.91123651, 0.90593152, 0.91141046,
            0.90931846, 0.90819393, 0.90770945, 0.90743465, 0.90588272,
            0.91341547, 0.90543644, 0.91085155, 0.90743712, 0.90219328,
            0.90791012, 0.90735036, 0.90861205, 0.90748501, 0.91159123,
            0.9085804 , 0.90658263, 0.90447755, 0.90682391, 0.90726145,
            0.90739618, 0.90621127, 0.90975302, 0.90647442, 0.90110944,
            0.91276676, 0.90852926, 0.90458042, 0.90540311, 0.90818757,
            0.91125165, 0.90728512, 0.90768524, 0.90052473, 0.91726072,
            0.90726146, 0.90721994, 0.89989067, 0.90281725, 0.90397341,
            0.91036844, 0.90635247, 0.90295778, 0.90733586, 0.90289979,
            0.90332805, 0.90472591, 0.90333469, 0.90973961, 0.90640133,
            0.90350481, 0.90907557, 0.90664546, 0.90908924, 0.90649649,
            0.90469373, 0.90552038, 0.90474002, 0.90681059, 0.90944931,
            0.90562656, 0.90726472, 0.91158408, 0.91185957, 0.90330492,
            0.91137716, 0.91211201, 0.90416927, 0.90623773, 0.9065512 ,
            0.90659937, 0.91321554, 0.90462312, 0.90822784, 0.90719953,
            0.91290259, 0.90521089, 0.91155941, 0.90596635, 0.90766288,
            0.90157895, 0.90980796, 0.90578849, 0.91503809, 0.90679934,
            0.90392192, 0.90398022, 0.91028307, 0.90871749, 0.90205581,
            0.91067945, 0.91105854, 0.90701339, 0.90311429, 0.90959204,
            0.91210722, 0.90517067, 0.90731308, 0.90665826, 0.90575133,
            0.90221743, 0.90791104, 0.90245652, 0.91026399, 0.90558417,
            0.90570632, 0.90278358, 0.90779378, 0.90506988, 0.90972034,
            0.90472413, 0.90975341, 0.9072635 , 0.90556727, 0.90594107,
            0.90842297, 0.91444097, 0.90639059, 0.90898898, 0.90741997,
            0.90555306, 0.90814012, 0.89995791, 0.90624649, 0.9074387 ,
            0.90258626, 0.91140983, 0.90247208, 0.90403658, 0.91016805,
            0.90626004, 0.90802859, 0.90809632, 0.90965097, 0.903382  ,
            0.91061449, 0.91059617, 0.91108947, 0.90423645, 0.90993454,
            0.90678136, 0.91113825, 0.91162295, 0.90975777, 0.91039724,
            0.90740735, 0.90464986, 0.90721326, 0.90026011, 0.91253421,
            0.9063918 , 0.90603549, 0.90703616, 0.90417437, 0.90638181,
            0.91280624, 0.91120814, 0.91008707, 0.90297477, 0.9077131 ,
            0.90228842, 0.90608757, 0.90831308, 0.90491033, 0.90971461,
            0.90744676, 0.90206527, 0.91644633, 0.90737102, 0.90869926,
            0.91091237, 0.90623888, 0.91244319, 0.91632891, 0.90897515,
            0.90628806, 0.90762898, 0.90533787, 0.90930197, 0.90506314,
            0.90458572, 0.9043825 , 0.90951574, 0.90322727, 0.90501184,
            0.90377749, 0.90561745, 0.9078798 , 0.90913779, 0.90831877,
            0.90773709, 0.90347791, 0.91153088, 0.909801  , 0.90777946,
            0.90701134, 0.90453884, 0.90352028, 0.90583423, 0.91389672,
            0.90889031, 0.90690502, 0.90514157, 0.91274026, 0.90819729,
            0.9118673 , 0.90388235, 0.90793448, 0.90487828, 0.91069305,
            0.90407452, 0.9080436 , 0.90726949, 0.90834909, 0.90823605,
            0.90853087, 0.90829438, 0.9094595 , 0.90621336, 0.90694404,
            0.91208884, 0.90617129, 0.90669459, 0.89923988, 0.90939194,
            0.91384093, 0.9081874 , 0.9069798 , 0.90925593, 0.90918905,
            0.90405009, 0.91098597, 0.90513419, 0.90515492, 0.9054548 ,
            0.91083821, 0.90400071, 0.90663627, 0.90835594, 0.90190801,
            0.90565017, 0.90853534, 0.90715762, 0.91089201, 0.90241753,
            0.90477801, 0.90885055, 0.90819746, 0.90856789, 0.9069759 ,
            0.90403171, 0.90611518, 0.90834399, 0.90634496, 0.90814052,
            0.90654085, 0.90947696, 0.91114526, 0.91070566, 0.90592001,
            0.90830307, 0.90933046, 0.90892625, 0.9037595 , 0.90519613,
            0.90856347, 0.91546275, 0.90642373, 0.91026661, 0.90665918,
            0.91090699, 0.90929582, 0.90192224, 0.90506877, 0.90592187,
            0.90842354, 0.91004049, 0.90676023, 0.90612202, 0.91061032,
            0.90457364, 0.90699476, 0.90724618, 0.90579562, 0.90751641,
            0.90225604, 0.91206422, 0.90688265, 0.90056136, 0.9071935 ,
            0.90602069, 0.91183672, 0.90761713, 0.90743116, 0.90389776,
            0.90326026, 0.90405818, 0.90875463, 0.90808167, 0.9128461 ,
            0.90502172, 0.90791311, 0.90683265, 0.90763181, 0.90684146,
            0.90341476, 0.90777924, 0.90402785, 0.90332331, 0.90743191,
            0.90953027, 0.90498263, 0.90703285, 0.91112643, 0.9083242 ,
            0.91439013, 0.90703442, 0.90548248, 0.90552822, 0.91004614,
            0.91001483, 0.9091389 , 0.91170839, 0.9068446 , 0.90672234,
            0.90592836, 0.90775942, 0.90296933, 0.90004759, 0.90664003,
            0.90640693, 0.90949277, 0.90574692, 0.90946449, 0.91195833,
            0.90823564, 0.91289442, 0.91074358, 0.90517152, 0.90610422,
            0.91252633, 0.90910684, 0.91085606, 0.90918234, 0.91313981,
            0.9077965 , 0.90933991, 0.90911555, 0.9099658 , 0.9111497 ,
            0.91011355, 0.90839091, 0.90850745, 0.90634928, 0.90673296,
            0.9020368 , 0.90944015, 0.90698998, 0.90938206, 0.90646291,
            0.91109796, 0.90912662, 0.9040376 , 0.90711707, 0.91125289,
            0.9096008 , 0.9049537 , 0.91301839, 0.90779227, 0.90919871,
            0.90666376, 0.90187261, 0.90765739, 0.90661914, 0.91155621,
            0.9027079 , 0.90743382, 0.9092856 , 0.90768559, 0.90425633,
            0.91041981, 0.90600155, 0.90740958, 0.91347071, 0.91158463,
            0.9101331 , 0.90256453, 0.9076487 , 0.90797409, 0.90168058,
            0.91148018, 0.91038986, 0.90745913, 0.91221497, 0.90574057,
            0.90849117, 0.90606396, 0.90448008, 0.90369482, 0.90281468,
            0.90799729, 0.90813482, 0.90110043, 0.90427451, 0.90567345,
            0.90709903, 0.91022816, 0.90812917, 0.90599904, 0.90699631,
            0.90732313, 0.90499571, 0.90521689, 0.91035104, 0.91098037,
            0.90956224, 0.90743803, 0.90854906, 0.90490179, 0.90631788,
            0.90336385, 0.91049469, 0.90739256, 0.90610374, 0.91103785,
            0.90472108, 0.91358793, 0.91013608, 0.90638816, 0.90938062,
            0.90692204, 0.91016711, 0.91427164, 0.90561479, 0.90542181,
            0.91227775, 0.91324313, 0.91279797, 0.91334933, 0.90000719,
            0.91008053, 0.90557079, 0.91061136, 0.90318432, 0.90898834,
            0.90958822, 0.9052341 , 0.91163313, 0.90773532, 0.90266912,
            0.91061302, 0.90885843, 0.90796294, 0.90129392, 0.90752732,
            0.90524701, 0.90878134, 0.90817654, 0.9077638 , 0.90414365,
            0.9043504 , 0.90530903, 0.90589582, 0.90732662, 0.90708693,
            0.90736148, 0.90574217, 0.91589141, 0.9016581 , 0.91298782,
            0.90659483, 0.91072613, 0.90950806, 0.9151435 , 0.89900166,
            0.90632201, 0.90456652, 0.90882664, 0.91071608, 0.90926659,
            0.9053602 , 0.90843019, 0.91142329, 0.90932312, 0.9076253 ,
            0.90821784, 0.91237277, 0.91126243, 0.9045259 , 0.90257695,
            0.91019549, 0.90771555, 0.90886265, 0.91068839, 0.90576935,
            0.90279355, 0.90824372, 0.90353152, 0.90829128, 0.9035547 ,
            0.90588411, 0.90804562, 0.90346872, 0.90716303, 0.91014313,
            0.90961779, 0.91008537, 0.90305871, 0.91227901, 0.90403104,
            0.90205565, 0.9053319 , 0.91198347, 0.90711181, 0.90304559,
            0.90025727, 0.90618767, 0.90818283, 0.90697696, 0.9080359 ,
            0.90862434, 0.90626595, 0.913879  , 0.90886665, 0.90673811,
            0.90792647, 0.9024661 , 0.91266217, 0.9103225 , 0.91470424,
            0.90662812, 0.90725939, 0.90345988, 0.90571783, 0.90462674,
            0.90446092, 0.90514057, 0.9087586 , 0.90833556, 0.91253118,
            0.90991044, 0.9063007 , 0.91006444, 0.90266538, 0.90792323,
            0.90624544, 0.90922776, 0.90748842, 0.90887068, 0.90498521,
            0.90753814, 0.90802074, 0.90372856, 0.90564351, 0.91093214,
            0.9085771 , 0.9093842 , 0.9058603 , 0.90317513, 0.90972833,
            0.90733233, 0.90592667, 0.90349691, 0.90577992, 0.90908553,
            0.90907131, 0.90599871, 0.91239517, 0.91406728, 0.90715657,
            0.90584229, 0.91401499, 0.91068276, 0.91219266, 0.90604766,
            0.91067366, 0.90698768, 0.90552772, 0.90976333, 0.91128866,
            0.90621403, 0.90655596, 0.90725037, 0.90052508, 0.9128539 ,
            0.90976458, 0.91148271, 0.91045977, 0.90818667, 0.90437446,
            0.90687464, 0.9093915 , 0.90414943, 0.90641189, 0.90911843,
            0.90294279, 0.90442411, 0.90729662, 0.91027959, 0.90489263,
            0.91381983, 0.9070943 , 0.91081199, 0.90808831, 0.90649629,
            0.90923585, 0.90234166, 0.90623342, 0.90440062, 0.90962808,
            0.90579499, 0.90812427, 0.90584009, 0.9033387 , 0.90350326,
            0.9073998 , 0.90887678, 0.90736995, 0.90448065, 0.90955403,
            0.91686419, 0.90439193, 0.90486656, 0.9025679 , 0.90688364,
            0.90799819, 0.90822713, 0.90845092, 0.91000721, 0.90720014,
            0.90403663, 0.90931547, 0.90814584, 0.90213055, 0.90265329,
            0.90635071, 0.90306264, 0.9063359 , 0.90283773, 0.90943314,
            0.90778877, 0.90942132, 0.90422261, 0.90928847, 0.90333874,
            0.90943466, 0.91081268, 0.90359418, 0.9097125 , 0.90667592,
            0.90639112, 0.90991712, 0.90791181, 0.90716994, 0.90604477,
            0.91047005, 0.9079035 , 0.90614237, 0.90499818, 0.91519319,
            0.90468166, 0.90885556, 0.90801159, 0.90668415, 0.90898389,
            0.90891983, 0.90606147, 0.90929823, 0.90843165, 0.90534861,
            0.90835906, 0.90912023, 0.91114936, 0.9064893 , 0.90433812,
            0.90618823, 0.90482194, 0.90580913, 0.91058878, 0.90831069,
            0.90621098, 0.91586341, 0.90989624, 0.91155151, 0.90619319,
            0.90761046, 0.91043467, 0.90481068, 0.90529938, 0.90869317,
            0.90513041, 0.90813936, 0.90271669, 0.90401635, 0.90980382,
            0.90933374, 0.90840536, 0.91068719, 0.90878643, 0.9054914 ,
            0.90430538, 0.90904041, 0.90745831, 0.9088503 , 0.90498959,
            0.90184828, 0.90674144, 0.90570812, 0.90790047, 0.9037799 ,
            0.90475944, 0.90616886, 0.89890017, 0.90694684, 0.91037992,
            0.90503016, 0.90753035, 0.91045422, 0.90886488, 0.91018224,
            0.90457072, 0.90382305, 0.90149442, 0.90776036, 0.90326652,
            0.90785699, 0.9119218 , 0.90021086, 0.90634202, 0.91276901,
            0.90554025, 0.90188805, 0.90715328, 0.90954649, 0.90197588,
            0.89919219, 0.90836988, 0.90880244, 0.89974051, 0.91055798,
            0.91084667, 0.90999412, 0.91100578, 0.9043575 , 0.90941861,
            0.90627071, 0.90770322, 0.90784617, 0.90738318, 0.91089389,
            0.90057838, 0.90887982, 0.90701884, 0.90345678, 0.91021607,
            0.91055975, 0.91155974, 0.90547478, 0.9090865 , 0.90970984,
            0.90798409, 0.9068879 , 0.90749859, 0.90906555, 0.90484755,
            0.90646424, 0.90730637, 0.90784323, 0.90932649, 0.91641531,
            0.90750692, 0.90893542, 0.91035843, 0.91052473, 0.90590699,
            0.90532663, 0.90845666, 0.91285471, 0.90967884, 0.90284891,
            0.90787121, 0.90816727, 0.90518681, 0.91078473, 0.90676667,
            0.90782253, 0.91193942, 0.90613562, 0.9059489 , 0.90872392,
            0.9066059 , 0.909076  , 0.90423339, 0.90968074, 0.91016424,
            0.9017664 , 0.90985871, 0.90946472, 0.90639173, 0.89902716,
            0.90885759, 0.90365569, 0.91215207, 0.90697428, 0.90886985,
            0.91100061, 0.90862432, 0.91313374, 0.90820002, 0.9077837 ,
            0.90968504, 0.90719351, 0.90253207, 0.90986595, 0.9021852 ,
            0.90226898, 0.91146441, 0.90893878, 0.91023714, 0.90283653,
            0.90607108, 0.90527132, 0.9081039 , 0.90669485, 0.90452734,
            0.91061294, 0.90256355, 0.91029207, 0.9005374 , 0.90203582]),
     'naive_std': array([0.45390214, 0.45923659, 0.45306863, 0.45896574, 0.45700741,
            0.46228401, 0.45683168, 0.45852464, 0.45832514, 0.45731994,
            0.45571891, 0.45285201, 0.45640452, 0.45784488, 0.45276724,
            0.4601918 , 0.46141792, 0.45887202, 0.4590636 , 0.459353  ,
            0.45484301, 0.45470782, 0.45609839, 0.45369783, 0.45463059,
            0.45358482, 0.45305807, 0.45995182, 0.45865715, 0.45761777,
            0.45900303, 0.45831731, 0.45616909, 0.45500383, 0.4613728 ,
            0.46218723, 0.46091478, 0.45396671, 0.45408209, 0.46069147,
            0.45605323, 0.45735257, 0.45730715, 0.4599347 , 0.46186527,
            0.45609606, 0.45583488, 0.45495351, 0.45463759, 0.45446605,
            0.45837183, 0.45861349, 0.45684177, 0.4589506 , 0.45766667,
            0.45471188, 0.45828958, 0.45572877, 0.45739335, 0.45552909,
            0.45929931, 0.46064802, 0.45560733, 0.45559939, 0.46472391,
            0.45905771, 0.45556646, 0.45494291, 0.45715853, 0.45943161,
            0.45579182, 0.45702005, 0.45445507, 0.45371736, 0.45702018,
            0.45948445, 0.45960444, 0.45680669, 0.4576492 , 0.4620745 ,
            0.45468268, 0.46217233, 0.45897056, 0.45260018, 0.45534117,
            0.45585734, 0.45728111, 0.45746695, 0.45673879, 0.45743961,
            0.45751244, 0.46215251, 0.45958933, 0.4576226 , 0.45536176,
            0.45690902, 0.45587499, 0.45482457, 0.45646031, 0.45103996,
            0.45818232, 0.45753958, 0.45338318, 0.45507554, 0.45295748,
            0.46079562, 0.45851161, 0.46037659, 0.4542536 , 0.45962019,
            0.45679919, 0.45506501, 0.45643311, 0.45596622, 0.45244314,
            0.45577473, 0.45883086, 0.46217546, 0.45626448, 0.45801833,
            0.45830625, 0.45707697, 0.45934805, 0.45808932, 0.45655785,
            0.45603976, 0.45691201, 0.45542212, 0.45967831, 0.45886381,
            0.45539667, 0.45671559, 0.45385467, 0.45304441, 0.45632879,
            0.4622741 , 0.45780461, 0.46228768, 0.45540116, 0.45271776,
            0.45925736, 0.45838496, 0.45660991, 0.45707828, 0.45725438,
            0.45310181, 0.4535367 , 0.45676439, 0.45785394, 0.45679932,
            0.45917038, 0.45696365, 0.45592175, 0.4556372 , 0.460564  ,
            0.45588369, 0.46103119, 0.45597615, 0.46002371, 0.45585216,
            0.45444143, 0.45574543, 0.4595476 , 0.45278295, 0.45572501,
            0.455448  , 0.45881043, 0.45785769, 0.45850483, 0.45643813,
            0.45695672, 0.45552499, 0.45752478, 0.45663549, 0.45862056,
            0.45735742, 0.4584876 , 0.46022636, 0.45650045, 0.4594973 ,
            0.45896166, 0.4534038 , 0.46006568, 0.46131536, 0.45993057,
            0.45434657, 0.46056896, 0.45737329, 0.46058114, 0.4578944 ,
            0.45457343, 0.45673259, 0.46190489, 0.46154073, 0.45475738,
            0.46162864, 0.45721194, 0.46043312, 0.45685555, 0.45418927,
            0.46022309, 0.45591532, 0.45728397, 0.45541445, 0.46611123,
            0.45731175, 0.45616411, 0.45447248, 0.4559293 , 0.45649466,
            0.45562448, 0.45618628, 0.45435958, 0.45826246, 0.45616454,
            0.45661093, 0.45803304, 0.45559233, 0.45886911, 0.46036482,
            0.45747569, 0.46252776, 0.45429674, 0.4597087 , 0.45506205,
            0.45494214, 0.46066771, 0.45483684, 0.457446  , 0.45240752,
            0.45695319, 0.45731312, 0.45696749, 0.46052673, 0.45452201,
            0.45633651, 0.4580566 , 0.45934545, 0.45428473, 0.45645456,
            0.45876113, 0.45595134, 0.45545607, 0.45655217, 0.45701281,
            0.45991687, 0.45750354, 0.45538265, 0.44908322, 0.45611058,
            0.45296038, 0.45886791, 0.45950906, 0.4551913 , 0.45746601,
            0.45495729, 0.45542373, 0.45810425, 0.4588164 , 0.45333073,
            0.45967662, 0.46158158, 0.45402876, 0.45433849, 0.45894733,
            0.45644452, 0.4576728 , 0.45638651, 0.45598305, 0.45815532,
            0.45669665, 0.45546405, 0.45900022, 0.45710573, 0.45364108,
            0.45314643, 0.45908209, 0.4607746 , 0.4530882 , 0.45917358,
            0.45768707, 0.45818116, 0.45805891, 0.45434327, 0.45283683,
            0.4546616 , 0.45762526, 0.45984663, 0.46284981, 0.45846037,
            0.45979562, 0.4617509 , 0.45358714, 0.45885078, 0.45816123,
            0.45493506, 0.45947646, 0.45940656, 0.45505414, 0.45626742,
            0.45711426, 0.45499973, 0.45778488, 0.46089451, 0.45543961,
            0.4556418 , 0.45488063, 0.46090457, 0.45678359, 0.45728522,
            0.45930861, 0.45574956, 0.46113443, 0.45768326, 0.45805693,
            0.45718976, 0.4588807 , 0.45930681, 0.45489552, 0.45484932,
            0.45625777, 0.45999604, 0.45400758, 0.45633771, 0.45549969,
            0.45859981, 0.45642797, 0.46347608, 0.45768326, 0.4547921 ,
            0.4569743 , 0.45870389, 0.46129917, 0.45554705, 0.45934151,
            0.45521477, 0.45498413, 0.45803903, 0.45359273, 0.45801035,
            0.46178307, 0.45766475, 0.45649464, 0.46016183, 0.45440025,
            0.45899078, 0.45655438, 0.45861351, 0.45877057, 0.45736662,
            0.45741335, 0.45878398, 0.4547703 , 0.45656898, 0.45542868,
            0.46211168, 0.45192745, 0.45919116, 0.45761609, 0.45844213,
            0.45911309, 0.45369752, 0.4605361 , 0.45678984, 0.45414555,
            0.45390879, 0.45496183, 0.45437385, 0.45892297, 0.45678906,
            0.46035219, 0.45569031, 0.4551897 , 0.46348116, 0.45926361,
            0.45940528, 0.45795364, 0.45424661, 0.45350527, 0.45653356,
            0.46071278, 0.4601872 , 0.45660214, 0.45758049, 0.4581109 ,
            0.45548049, 0.45888855, 0.45644919, 0.45979432, 0.45734938,
            0.45629911, 0.45721649, 0.45468247, 0.45271761, 0.45306743,
            0.45907037, 0.45887006, 0.45592703, 0.45962462, 0.45955223,
            0.45422414, 0.45801782, 0.46134243, 0.45511432, 0.4570815 ,
            0.45886435, 0.45994818, 0.45593883, 0.45175066, 0.45298143,
            0.45703618, 0.45898669, 0.46082882, 0.45773886, 0.45764499,
            0.45607022, 0.45341847, 0.45599202, 0.45667629, 0.45371793,
            0.45676648, 0.45443083, 0.45652157, 0.45528694, 0.45756524,
            0.45491293, 0.45969724, 0.45985102, 0.46147595, 0.45888429,
            0.45754847, 0.45951617, 0.45386778, 0.45707657, 0.45818967,
            0.45783091, 0.45893555, 0.45442251, 0.45807827, 0.45241561,
            0.45576962, 0.45914676, 0.45486053, 0.45575745, 0.45955648,
            0.45850868, 0.45642711, 0.45873598, 0.46105977, 0.45832913,
            0.45503145, 0.45478049, 0.45589819, 0.45931821, 0.45619163,
            0.45205931, 0.45619204, 0.45722387, 0.45482791, 0.45695674,
            0.45778504, 0.46042315, 0.45589245, 0.45771775, 0.45811295,
            0.45484327, 0.45374084, 0.46149148, 0.45822555, 0.45665188,
            0.45706173, 0.45859311, 0.45690137, 0.45941496, 0.45197045,
            0.45387305, 0.46061152, 0.45404643, 0.45792415, 0.45514313,
            0.45644855, 0.45647375, 0.45783785, 0.45704984, 0.45521388,
            0.45771271, 0.45610759, 0.45680629, 0.45533435, 0.45783904,
            0.45414008, 0.45982125, 0.45959746, 0.45856092, 0.4584462 ,
            0.45524643, 0.45469585, 0.4563808 , 0.45483737, 0.45843354,
            0.45910078, 0.45884241, 0.45399991, 0.45828343, 0.45611095,
            0.46046501, 0.45613543, 0.45593306, 0.46070559, 0.45532159,
            0.45725651, 0.4539507 , 0.45809839, 0.4570089 , 0.46333397,
            0.45725107, 0.45946862, 0.4594659 , 0.45851236, 0.4566196 ,
            0.45317687, 0.45567595, 0.45910774, 0.45405162, 0.45664437,
            0.45402671, 0.46630033, 0.45457223, 0.45588264, 0.45810571,
            0.45663967, 0.45861112, 0.45466602, 0.45899292, 0.46062207,
            0.45594945, 0.46079428, 0.45962014, 0.45689046, 0.45861953,
            0.4572293 , 0.45819377, 0.45881604, 0.45343194, 0.46075166,
            0.45546341, 0.45785371, 0.45813629, 0.4570485 , 0.45616031,
            0.45622505, 0.45469206, 0.45269731, 0.45619293, 0.45887739,
            0.45557743, 0.45793184, 0.45811637, 0.45771768, 0.45797082,
            0.46143278, 0.45930981, 0.45671713, 0.45622149, 0.45520057,
            0.45798852, 0.45603025, 0.45742256, 0.45779633, 0.45682917,
            0.45582707, 0.45809456, 0.45379123, 0.45538682, 0.45570255,
            0.46069277, 0.45945917, 0.45703833, 0.45663712, 0.45921769,
            0.45827686, 0.46109556, 0.45597761, 0.45629614, 0.4581015 ,
            0.45884901, 0.45533678, 0.4600473 , 0.45505483, 0.45347288,
            0.45761067, 0.45958488, 0.45505606, 0.45700847, 0.45558927,
            0.4572304 , 0.46041245, 0.45615943, 0.45335248, 0.45918867,
            0.45818354, 0.45942468, 0.46150764, 0.45650996, 0.45772099,
            0.45379523, 0.46270382, 0.45607929, 0.45585605, 0.45406576,
            0.459354  , 0.45985199, 0.45692347, 0.45710576, 0.45622691,
            0.46176597, 0.45704161, 0.45917982, 0.46055395, 0.45348074,
            0.45820729, 0.45737375, 0.45517851, 0.45524567, 0.45843081,
            0.45471764, 0.45402093, 0.45890394, 0.45535266, 0.45703168,
            0.46231639, 0.45350268, 0.45487355, 0.45375787, 0.45698695,
            0.46272052, 0.45275374, 0.4586254 , 0.44875397, 0.46167086,
            0.45789284, 0.45294288, 0.45748828, 0.4596176 , 0.45261012,
            0.45506201, 0.45135186, 0.45764418, 0.45821316, 0.458569  ,
            0.45509696, 0.45746794, 0.45837803, 0.45796126, 0.46021569,
            0.45461313, 0.4589662 , 0.46078285, 0.45628887, 0.45788756,
            0.45858453, 0.46214159, 0.45853434, 0.45588322, 0.45775953,
            0.45768863, 0.45583744, 0.4568568 , 0.45371048, 0.45774313,
            0.4573403 , 0.4601416 , 0.45755859, 0.45928097, 0.46114522,
            0.45567887, 0.45787149, 0.45520752, 0.45363674, 0.4562337 ,
            0.45501274, 0.45832481, 0.45745104, 0.45884213, 0.45385026,
            0.45874615, 0.45307461, 0.45618671, 0.46370889, 0.45394405,
            0.45813797, 0.45539237, 0.46017295, 0.45774281, 0.46019908,
            0.45646235, 0.45582183, 0.45995977, 0.4580108 , 0.45693154,
            0.4601801 , 0.46066024, 0.45596002, 0.4604311 , 0.45834319,
            0.45599298, 0.45567817, 0.45818714, 0.4583006 , 0.46287442,
            0.46197025, 0.45507425, 0.45900248, 0.45299274, 0.45427909,
            0.45683809, 0.45764853, 0.45602935, 0.45739298, 0.45556492,
            0.45999291, 0.45860256, 0.45415355, 0.45618452, 0.45801325,
            0.45846204, 0.45456308, 0.45619707, 0.45614527, 0.45674597,
            0.45634698, 0.45557629, 0.45922296, 0.45909453, 0.45948087,
            0.45700805, 0.45668554, 0.4619233 , 0.46005178, 0.46047218,
            0.45766544, 0.46032085, 0.45777798, 0.46189471, 0.45547029,
            0.46010079, 0.45485888, 0.45776833, 0.45590176, 0.45717382,
            0.45965839, 0.45528903, 0.45916726, 0.45403123, 0.4624391 ,
            0.45912764, 0.4607428 , 0.4568862 , 0.45656963, 0.45696521,
            0.46099332, 0.45982156, 0.45751699, 0.45561369, 0.45504016,
            0.45708114, 0.45415013, 0.45518432, 0.46190675, 0.45514252,
            0.45633011, 0.46008662, 0.46453241, 0.45824463, 0.45637937,
            0.45511389, 0.45495047, 0.46268706, 0.45593291, 0.45997661,
            0.45760334, 0.45671702, 0.46035685, 0.45423666, 0.45688378,
            0.45900515, 0.45760884, 0.45356051, 0.4548093 , 0.46161137,
            0.45816114, 0.45460115, 0.46221607, 0.45558319, 0.45484581,
            0.45714495, 0.45814661, 0.45812544, 0.46274374, 0.4585397 ,
            0.45595895, 0.45937878, 0.4558372 , 0.45278485, 0.45304239,
            0.45834679, 0.46026462, 0.46064598, 0.45460663, 0.46146023,
            0.45939022, 0.45800001, 0.45621402, 0.46172223, 0.45437357,
            0.45729771, 0.45851697, 0.45504713, 0.46301154, 0.45610324,
            0.45525636, 0.45342082, 0.45740334, 0.45759336, 0.4574243 ,
            0.45767968, 0.45482427, 0.45691926, 0.4563176 , 0.46158713,
            0.45824791, 0.45825633, 0.45642932, 0.45650502, 0.45945848,
            0.45182102, 0.45692262, 0.45327709, 0.46033015, 0.45415412,
            0.46091533, 0.46140254, 0.45735728, 0.45763812, 0.45726707,
            0.46086059, 0.456914  , 0.45376736, 0.45922549, 0.45977404,
            0.4571647 , 0.46172928, 0.45629265, 0.45601902, 0.4558526 ,
            0.45329157, 0.45856287, 0.45649021, 0.4573845 , 0.45997802,
            0.4579403 , 0.46364349, 0.45141626, 0.45665402, 0.45462822,
            0.4578445 , 0.4568964 , 0.45933841, 0.45481663, 0.46051448,
            0.45686754, 0.46004933, 0.45932804, 0.45768618, 0.46011581,
            0.45608052, 0.45677323, 0.45913527, 0.45622032, 0.45899714,
            0.4547315 , 0.45669095, 0.45644927, 0.45697431, 0.45995757,
            0.45465155, 0.45549183, 0.46036527, 0.45637566, 0.45649746,
            0.45682753, 0.45775103, 0.45509702, 0.45961192, 0.45736131,
            0.45461636, 0.46406764, 0.4553333 , 0.45515618, 0.45850302,
            0.4535828 , 0.45749346, 0.45713888, 0.45468546, 0.45459993,
            0.45491013, 0.45580939, 0.45162473, 0.45608862, 0.45714935,
            0.45754694, 0.45937955, 0.45516314, 0.45897846, 0.4581003 ,
            0.4592385 , 0.45490634, 0.46009063, 0.45576137, 0.45960727,
            0.45843156, 0.45850644, 0.46010456, 0.45702887, 0.45822331,
            0.46230425, 0.45971233, 0.45614899, 0.45874437, 0.45982859,
            0.4557647 , 0.45803225, 0.45602733, 0.45728937, 0.45610152,
            0.4568545 , 0.45652695, 0.46176457, 0.45749985, 0.46222503,
            0.45887625, 0.45220563, 0.45675305, 0.4563219 , 0.46035615,
            0.45486503, 0.4543884 , 0.46157   , 0.459413  , 0.45537591,
            0.45467861, 0.45738221, 0.45437445, 0.46104687, 0.45596425,
            0.45712369, 0.45798595, 0.45862572, 0.45383678, 0.45561456,
            0.45923148, 0.45897892, 0.45337626, 0.45738386, 0.45859925,
            0.45508563, 0.45856707, 0.45918103, 0.45611223, 0.45437746,
            0.45596536, 0.45191803, 0.45680807, 0.45431505, 0.45786107,
            0.45683313, 0.45586741, 0.4578078 , 0.45723396, 0.45859178,
            0.45531769, 0.45950283, 0.45683924, 0.45921425, 0.45503861,
            0.45367782, 0.45756749, 0.46045893, 0.45947428, 0.46005174,
            0.45394244, 0.45512388, 0.45874052, 0.45643387, 0.45556445,
            0.45909394, 0.45621338, 0.45887891, 0.45722705, 0.45739832]),
     'point_modes': array([0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9,
            0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9]),
     'point_means': array([0.90186307, 0.90507636, 0.90483424, 0.90732275, 0.9021421 ,
            0.90423795, 0.90222485, 0.90220663, 0.903285  , 0.90410465,
            0.90446027, 0.90111014, 0.89983533, 0.89990118, 0.90389188,
            0.91084115, 0.90639959, 0.90755521, 0.9055174 , 0.90346505]),
     'point_std': array([0.44613427, 0.45047926, 0.4466483 , 0.44997772, 0.44878303,
            0.45490641, 0.44753654, 0.45055842, 0.44993082, 0.44871817,
            0.44673678, 0.44466895, 0.44820653, 0.45044887, 0.44454393,
            0.45293533, 0.45258142, 0.45006159, 0.45176141, 0.44922233]),
     'varinf_modes': array([0.9  , 0.9  , 0.9  , 0.9  , 0.975, 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  , 0.9  ]),
     'varinf_means': array([0.89007742, 0.89393137, 0.89348035, 0.89529006, 0.89632515,
            0.89304711, 0.89470237, 0.89476074, 0.88891055, 0.89065612,
            0.88963285, 0.88927123, 0.89480197, 0.89551207, 0.8947679 ,
            0.90084125, 0.89603184, 0.89083602, 0.89697313, 0.88937301]),
     'varinf_std': array([0.42671129, 0.43096865, 0.43001351, 0.42473237, 0.42611894,
            0.42608757, 0.42984578, 0.4286463 , 0.42915316, 0.42875199,
            0.42553345, 0.43073474, 0.42927409, 0.42736479, 0.42435752,
            0.43133787, 0.42896748, 0.42596593, 0.4269107 , 0.42523812]),
     'nzdir_modes': array([0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9,
            0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9]),
     'nzdir_means': array([0.91527627, 0.92144451, 0.92166271, 0.92410584, 0.92118734,
            0.91847357, 0.92651638, 0.91452663, 0.92038542, 0.92942564,
            0.93107928, 0.91022267, 0.92142493, 0.92510869, 0.91931933,
            0.92364447, 0.919305  , 0.92659316, 0.91014124, 0.92499533]),
     'nzdir_std': array([0.46761557, 0.47080438, 0.46766624, 0.46515462, 0.46097655,
            0.46587178, 0.46626591, 0.46660589, 0.4646169 , 0.47014536,
            0.47077795, 0.46410977, 0.46431021, 0.46323947, 0.46435023,
            0.47121424, 0.46146407, 0.46880833, 0.46674124, 0.46798514])}



You can also use qp to compute quantities the pdf, cdf, ppf, etc… on any
grid that you want, much of the functionality of scipy.stats
distributions have been inherited by qp ensembles

.. code:: ipython3

    newgrid = np.linspace(0.005,2.995, 35)
    naive_pdf = newens.pdf(newgrid)
    point_cdf = pens.cdf(newgrid)
    var_ppf = vens.ppf(newgrid)

.. code:: ipython3

    plt.plot(newgrid, naive_pdf[0])




.. parsed-literal::

    [<matplotlib.lines.Line2D at 0x3540fb380>]




.. image:: 13_Sampled_Summarizers_files/13_Sampled_Summarizers_49_1.png


.. code:: ipython3

    plt.plot(newgrid, point_cdf[0])




.. parsed-literal::

    [<matplotlib.lines.Line2D at 0x3540201a0>]




.. image:: 13_Sampled_Summarizers_files/13_Sampled_Summarizers_50_1.png


.. code:: ipython3

    plt.plot(newgrid, var_ppf[0])




.. parsed-literal::

    [<matplotlib.lines.Line2D at 0x353e58ec0>]




.. image:: 13_Sampled_Summarizers_files/13_Sampled_Summarizers_51_1.png


Shifts
------

If you want to “shift” a PDF, you can just evaluate the PDF on a shifted
grid, for example to shift the PDF by +0.0375 in redshift you could
evaluate on a shifted grid. For now we can just do this “by hand”, we
could easily implement ``shift`` functionality in qp, I think.

.. code:: ipython3

    def_grid = np.linspace(0., 3., 41)
    shift_grid = def_grid - 0.0675
    native_nz = newens.pdf(def_grid)
    shift_nz = newens.pdf(shift_grid)

.. code:: ipython3

    fig=plt.figure(figsize=(12,10))
    plt.plot(def_grid, native_nz[0], label="original")
    plt.plot(def_grid, shift_nz[0], label="shifted +0.0675")
    plt.legend(loc='upper right')




.. parsed-literal::

    <matplotlib.legend.Legend at 0x353e91e80>




.. image:: 13_Sampled_Summarizers_files/13_Sampled_Summarizers_54_1.png


You can estimate how much shift you might expect based on the statistics
of our bootstrap samples, say the std dev of the means for the
NZDir-derived distribution:

.. code:: ipython3

    results_dict['nzdir_means']




.. parsed-literal::

    array([0.91527627, 0.92144451, 0.92166271, 0.92410584, 0.92118734,
           0.91847357, 0.92651638, 0.91452663, 0.92038542, 0.92942564,
           0.93107928, 0.91022267, 0.92142493, 0.92510869, 0.91931933,
           0.92364447, 0.919305  , 0.92659316, 0.91014124, 0.92499533])



.. code:: ipython3

    spread = np.std(results_dict['nzdir_means'])

.. code:: ipython3

    spread




.. parsed-literal::

    np.float64(0.005498408843907329)



Again, not a huge spread in predicted mean redshifts based solely on
bootstraps, even with only ~20,000 galaxies.
