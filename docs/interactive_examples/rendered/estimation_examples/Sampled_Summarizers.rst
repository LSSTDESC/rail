Test Sampled Summarizers
========================

**Author:** Sam Schmidt

**Last successfully run:** Feb 9, 2026

June 28 update: I modified the summarizers to output not just N sample
N(z) distributions (saved to the file specified via the ``output``
keyword), but also the single fiducial N(z) estimate (saved to the file
specified via the ``single_NZ`` keyword). I also updated NZDir and
included it in this example notebook

**Note:** If you’re interested in running this in pipeline mode, see
`13_Sampled_Summarizers.ipynb <https://github.com/LSSTDESC/rail/blob/main/pipeline_examples/estimation_examples/13_Sampled_Summarizers.ipynb>`__
in the ``pipeline_examples/estimation_examples/`` folder.

.. code:: ipython3

    import matplotlib.pyplot as plt
    import numpy as np
    import rail.interactive as ri
    import tables_io
    from rail.utils.path_utils import find_rail_file


.. parsed-literal::

    Install FSPS with the following commands:
    pip uninstall fsps
    git clone --recursive https://github.com/dfm/python-fsps.git
    cd python-fsps
    python -m pip install .
    export SPS_HOME=$(pwd)/src/fsps/libfsps
    
    LEPHAREDIR is being set to the default cache directory:
    /Users/echarles/Library/Caches/lephare/data
    More than 1Gb may be written there.
    LEPHAREWORK is being set to the default cache directory:
    /Users/echarles/Library/Caches/lephare/work
    Default work cache is already linked. 
    This is linked to the run directory:
    /Users/echarles/Library/Caches/lephare/runs/20250213T141910
    OMP_NUM_THREADS set to 9 (max available CPUs: 10)


To create some N(z) distributions, we’ll want some PDFs to work with
first, for a quick demo let’s just run some photo-z’s using the
KNearNeighEstimator estimator using the 10,000 training galaxies to
generate ~20,000 PDFs using data from healpix 9816 of cosmoDC2_v1.1.4
that are included in the RAIL repo:

.. code:: ipython3

    knn_dict = dict(
        zmin=0.0,
        zmax=3.0,
        nzbins=301,
        trainfrac=0.75,
        sigma_grid_min=0.01,
        sigma_grid_max=0.07,
        ngrid_sigma=10,
        nneigh_min=3,
        nneigh_max=7,
        hdf5_groupname="photometry",
    )

.. code:: ipython3

    trainFile = find_rail_file("examples_data/testdata/test_dc2_training_9816.hdf5")
    testFile = find_rail_file("examples_data/testdata/test_dc2_validation_9816.hdf5")
    training_data = tables_io.read(trainFile)
    test_data = tables_io.read(testFile)

.. code:: ipython3

    # train knnpz
    model = ri.estimation.algos.k_nearneigh.k_near_neigh_informer(
        training_data=training_data, **knn_dict
    )["model"]


.. parsed-literal::

    [2m2026-12-09 19:08:17[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, KNearNeighInformer[0m


.. parsed-literal::

    [2m2026-12-09 19:08:17[0m [[32m[1minfo     [0m] [1msplit into 7669 training and 2556 validation samples[0m


.. parsed-literal::

    [2m2026-12-09 19:08:17[0m [[32m[1minfo     [0m] [1mfinding best fit sigma and NNeigh...[0m


.. parsed-literal::

    [2m2026-12-09 19:08:23[0m [[32m[1minfo     [0m] [1m
    
    
    best fit values are sigma=0.023333333333333334 and numneigh=7
    
    
    [0m


.. parsed-literal::

    [2m2026-12-09 19:08:23[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: inprogress_model.pkl, KNearNeighInformer[0m


.. code:: ipython3

    qp_data = ri.estimation.algos.k_nearneigh.k_near_neigh_estimator(
        input_data=test_data, model=model
    )["output"]


.. parsed-literal::

    [2m2026-12-09 19:08:23[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, KNearNeighEstimator[0m


.. parsed-literal::

    [2m2026-12-09 19:08:23[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: {'kdtree': <sklearn.neighbors._kd_tree.KDTree object at 0x146dc4e20>, 'bestsig': np.float64(0.023333333333333334), 'nneigh': 7, 'truezs': array([0.02043499, 0.01936132, 0.03672067, ..., 2.97927326, 2.98694714,
           2.97646626], shape=(10225,)), 'only_colors': False}, KNearNeighEstimator[0m


.. parsed-literal::

    [2m2026-12-09 19:08:23[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 20,449[0m


.. parsed-literal::

    [2m2026-12-09 19:08:23[0m [[32m[1minfo     [0m] [1mProcess 0 estimating PZ PDF for rows 0 - 20,449[0m


.. parsed-literal::

    [2m2026-12-09 19:08:24[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, KNearNeighEstimator[0m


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

    naive_results = ri.estimation.algos.naive_stack.naive_stack_summarizer(
        input_data=qp_data,
        zmin=0.0,
        zmax=3.0,
        nzbins=41,
        n_samples=20,
    )


.. parsed-literal::

    [2m2026-12-09 19:08:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, NaiveStackSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 19:08:25[0m [[32m[1minfo     [0m] [1mProcess 0 running summarizer on chunk 0 - 20,449[0m


.. parsed-literal::

    [2m2026-12-09 19:08:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, NaiveStackSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 19:08:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_NZ: inprogress_single_NZ.hdf5, NaiveStackSummarizer[0m


The results are now in naive_results, but because of the DataStore, the
actual *ensemble* is stored in ``.data``, let’s grab the ensemble and
plot a few of the bootstrap sample N(z) estimates:

.. code:: ipython3

    newens = naive_results["output"]

.. code:: ipython3

    fig, axs = plt.subplots(figsize=(8, 6))
    for i in range(0, 20, 2):
        newens[i].plot_native(axes=axs, label=f"sample {i}")
    axs.plot([0, 3], [0, 0], "k--")
    axs.set_xlim(0, 3)
    axs.legend(loc="upper right")




.. parsed-literal::

    <matplotlib.legend.Legend at 0x38b0e1160>




.. image:: Sampled_Summarizers_files/Sampled_Summarizers_13_1.png


The summarizer also outputs a **second** file containing the fiducial
N(z). We saved the fiducial N(z) in the file “NaiveStack_NZ.hdf5”, let’s
grab the N(z) estimate with qp and plot it with the native plotter:

.. code:: ipython3

    naive_nz = naive_results["single_NZ"]
    naive_nz.plot_native(xlim=(0, 3))




.. parsed-literal::

    <Axes: xlabel='redshift', ylabel='p(z)'>




.. image:: Sampled_Summarizers_files/Sampled_Summarizers_15_1.png


Point Estimate Hist
-------------------

PointEstHistSummarizer takes the point estimate mode of each PDF and
then histograms these, we’ll again generate 41 bootstrap samples of this
and plot a few of the resultant histograms. Note: For some reason the
plotting on the histogram distribution in qp is a little wonky, it
appears alpha is broken, so this plot is not the best:

.. code:: ipython3

    pens = ri.estimation.algos.point_est_hist.point_est_hist_summarizer(
        input_data=qp_data,
        zmin=0.0,
        zmax=3.0,
        nzbins=41,
        n_samples=20,
    )["output"]


.. parsed-literal::

    [2m2026-12-09 19:08:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, PointEstHistSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 19:08:25[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 20,449[0m


.. parsed-literal::

    [2m2026-12-09 19:08:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, PointEstHistSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 19:08:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_NZ: inprogress_single_NZ.hdf5, PointEstHistSummarizer[0m


.. code:: ipython3

    fig, axs = plt.subplots(figsize=(8, 6))
    pens[0].plot_native(axes=axs, fc=[0, 0, 1, 0.01])
    pens[1].plot_native(axes=axs, fc=[0, 1, 0, 0.01])
    pens[4].plot_native(axes=axs, fc=[1, 0, 0, 0.01])
    axs.set_xlim(0, 3)
    axs.legend()




.. parsed-literal::

    <matplotlib.legend.Legend at 0x38fb49160>




.. image:: Sampled_Summarizers_files/Sampled_Summarizers_18_1.png


Again, we have saved the fiducial N(z) in a separate file,
“point_NZ.hdf5”, we could read that data in if we desired.

VarInfStackSummarizer
---------------------

VarInfStackSummarizer implements Markus’ variational inference scheme
and returns qp.interp gridded distribution. VarInfStackSummarizer tends
to get a little wonky if you use too many bins, so we’ll only use 25
bins. Again let’s generate 20 samples and plot a few:

.. code:: ipython3

    vens = ri.estimation.algos.var_inf.var_inf_stack_summarizer(
        input_data=qp_data, zmin=0.0, zmax=3.0, nzbins=25, niter=10, n_samples=10
    )
    vens


.. parsed-literal::

    [2m2026-12-09 19:08:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, VarInfStackSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 19:08:25[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 20,449[0m


.. parsed-literal::

    [2m2026-12-09 19:08:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, VarInfStackSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 19:08:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_NZ: inprogress_single_NZ.hdf5, VarInfStackSummarizer[0m




.. parsed-literal::

    {'output': Ensemble(the_class=interp,shape=(10, 25)),
     'single_NZ': Ensemble(the_class=interp,shape=(1, 25))}



Let’s plot the fiducial N(z) for this distribution:

.. code:: ipython3

    varinf_nz = vens["single_NZ"]
    varinf_nz.plot_native(xlim=(0, 3))




.. parsed-literal::

    <Axes: xlabel='redshift', ylabel='p(z)'>




.. image:: Sampled_Summarizers_files/Sampled_Summarizers_23_1.png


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

    nzdir_model = ri.estimation.algos.nz_dir.nz_dir_informer(
        training_data=training_data, n_neigh=8
    )["model"]


.. parsed-literal::

    [2m2026-12-09 19:08:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, NZDirInformer[0m


.. parsed-literal::

    [2m2026-12-09 19:08:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: inprogress_model.pkl, NZDirInformer[0m


.. code:: ipython3

    nzd_summary = ri.estimation.algos.nz_dir.nz_dir_summarizer(
        input_data=test_data,
        leafsize=20,
        zmin=0.0,
        zmax=3.0,
        nzbins=31,
        model=nzdir_model,
        hdf5_groupname="photometry",
    )


.. parsed-literal::

    [2m2026-12-09 19:08:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, NZDirSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 19:08:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: {'distances': array([3.93343151, 0.99550861, 0.502487  , ..., 0.55141209, 0.52943015,
           0.34063373], shape=(10225,)), 'szusecols': ['mag_u_lsst', 'mag_g_lsst', 'mag_r_lsst', 'mag_i_lsst', 'mag_z_lsst', 'mag_y_lsst'], 'szweights': array([1., 1., 1., ..., 1., 1., 1.], shape=(10225,)), 'szvec': array([0.02043499, 0.01936132, 0.03672067, ..., 2.97927326, 2.98694714,
           2.97646626], shape=(10225,)), 'sz_mag_data': array([[18.040369, 16.960892, 16.653412, 16.50631 , 16.466377, 16.423904],
           [21.61559 , 20.709402, 20.533852, 20.437565, 20.408886, 20.38821 ],
           [21.851952, 20.437067, 19.709715, 19.31263 , 18.953411, 18.770441],
           ...,
           [25.185795, 24.11405 , 23.828472, 23.711334, 23.75624 , 23.83491 ],
           [26.682219, 25.068745, 24.770744, 24.587885, 24.786388, 24.673431],
           [26.926563, 25.552408, 24.984402, 24.891462, 24.842054, 24.777039]],
          shape=(10225, 6), dtype=float32)}, NZDirSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 19:08:29[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 20449[0m


.. parsed-literal::

    [2m2026-12-09 19:08:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_NZ: inprogress_single_NZ.hdf5, NZDirSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 19:08:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, NZDirSummarizer[0m


.. code:: ipython3

    nzd_ens = nzd_summary["output"]
    nzdir_nz = nzd_summary["single_NZ"]

.. code:: ipython3

    fig, axs = plt.subplots(figsize=(10, 8))
    nzd_ens[0].plot_native(axes=axs, fc=[0, 0, 1, 0.01])
    nzd_ens[1].plot_native(axes=axs, fc=[0, 1, 0, 0.01])
    nzd_ens[4].plot_native(axes=axs, fc=[1, 0, 0, 0.01])
    axs.set_xlim(0, 3)
    axs.legend()




.. parsed-literal::

    <matplotlib.legend.Legend at 0x38fd19fd0>




.. image:: Sampled_Summarizers_files/Sampled_Summarizers_28_1.png


As we also wrote out the single estimate of N(z) we can read that data
from the second file written (specified by the ``single_NZ`` argument
given in NZDirSummarizer.make_stage above, in this case “NZDir_NZ.hdf5”)

.. code:: ipython3

    nzdir_nz.plot_native(xlim=(0, 3))




.. parsed-literal::

    <Axes: xlabel='redshift', ylabel='p(z)'>




.. image:: Sampled_Summarizers_files/Sampled_Summarizers_30_1.png


Results
-------

All three results files are qp distributions, NaiveStackSummarizer and
VarInfStackSummarizer return qp.interp distributions while
PointEstHistSummarizer returns a qp.histogram distribution. Even with
the different distributions you can use qp functionality to do things
like determine the means, modes, etc… of the distributions. You could
then use the std dev of any of these to estimate a 1 sigma “shift”, etc…

.. code:: ipython3

    zgrid = np.linspace(0, 3, 41)
    names = ["naive", "point", "varinf", "nzdir"]
    enslist = [newens, pens, vens["output"], nzd_ens]
    results_dict = {}
    for nm, en in zip(names, enslist):
        results_dict[f"{nm}_modes"] = en.mode(grid=zgrid).flatten()
        results_dict[f"{nm}_means"] = en.mean().flatten()
        results_dict[f"{nm}_std"] = en.std().flatten()

.. code:: ipython3

    results_dict




.. parsed-literal::

    {'naive_modes': array([0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9,
            0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9]),
     'naive_means': array([0.90536216, 0.90947626, 0.90531865, 0.90549394, 0.90407754,
            0.91097588, 0.9002941 , 0.90679779, 0.90787975, 0.90962845,
            0.90367049, 0.90350606, 0.90763676, 0.906695  , 0.90463284,
            0.91055679, 0.91210214, 0.90751061, 0.91500791, 0.9058651 ]),
     'naive_std': array([0.45658436, 0.45588853, 0.45963492, 0.45745436, 0.45547903,
            0.4575001 , 0.45661379, 0.45694404, 0.4571243 , 0.45649526,
            0.45334723, 0.45410651, 0.45972961, 0.460899  , 0.4554211 ,
            0.45895607, 0.45542017, 0.45515993, 0.45844884, 0.45799935]),
     'point_modes': array([0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9,
            0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9]),
     'point_means': array([0.90246241, 0.90684743, 0.90267214, 0.90308237, 0.90146771,
            0.90710171, 0.89705405, 0.90432902, 0.9055146 , 0.90817442,
            0.90201009, 0.90237732, 0.90544076, 0.90418625, 0.90377541,
            0.90716088, 0.90937428, 0.90542583, 0.91211819, 0.90247359]),
     'point_std': array([0.44926052, 0.44723335, 0.4512335 , 0.44986443, 0.44689621,
            0.44838191, 0.44875366, 0.44870168, 0.44891158, 0.44880173,
            0.44582993, 0.44681344, 0.45202368, 0.45135974, 0.44794166,
            0.45022397, 0.44744106, 0.44667988, 0.44968394, 0.45028193]),
     'varinf_modes': array([0.9  , 0.9  , 0.9  , 0.9  , 0.975, 0.9  , 0.9  , 0.9  , 0.9  ,
            0.9  ]),
     'varinf_means': array([0.89003845, 0.89392636, 0.89344345, 0.89527312, 0.89632345,
            0.89302009, 0.89468313, 0.89474443, 0.88888415, 0.89065952]),
     'varinf_std': array([0.42668055, 0.43098261, 0.42998022, 0.42472522, 0.42612753,
            0.4260668 , 0.4298318 , 0.42863912, 0.42913894, 0.42877965]),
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

    newgrid = np.linspace(0.005, 2.995, 35)
    naive_pdf = newens.pdf(newgrid)
    point_cdf = pens.cdf(newgrid)
    var_ppf = vens["output"].ppf(newgrid)

.. code:: ipython3

    plt.plot(newgrid, naive_pdf[0])




.. parsed-literal::

    [<matplotlib.lines.Line2D at 0x39f5b23c0>]




.. image:: Sampled_Summarizers_files/Sampled_Summarizers_36_1.png


.. code:: ipython3

    plt.plot(newgrid, point_cdf[0])




.. parsed-literal::

    [<matplotlib.lines.Line2D at 0x39f3c2ba0>]




.. image:: Sampled_Summarizers_files/Sampled_Summarizers_37_1.png


.. code:: ipython3

    plt.plot(newgrid, var_ppf[0])




.. parsed-literal::

    [<matplotlib.lines.Line2D at 0x39f3678c0>]




.. image:: Sampled_Summarizers_files/Sampled_Summarizers_38_1.png


Shifts
------

If you want to “shift” a PDF, you can just evaluate the PDF on a shifted
grid, for example to shift the PDF by +0.0375 in redshift you could
evaluate on a shifted grid. For now we can just do this “by hand”, we
could easily implement ``shift`` functionality in qp, I think.

.. code:: ipython3

    def_grid = np.linspace(0.0, 3.0, 41)
    shift_grid = def_grid - 0.0675
    native_nz = newens.pdf(def_grid)
    shift_nz = newens.pdf(shift_grid)

.. code:: ipython3

    fig = plt.figure(figsize=(12, 10))
    plt.plot(def_grid, native_nz[0], label="original")
    plt.plot(def_grid, shift_nz[0], label="shifted +0.0675")
    plt.legend(loc="upper right")




.. parsed-literal::

    <matplotlib.legend.Legend at 0x38ff20980>




.. image:: Sampled_Summarizers_files/Sampled_Summarizers_41_1.png


You can estimate how much shift you might expect based on the statistics
of our bootstrap samples, say the std dev of the means for the
NZDir-derived distribution:

.. code:: ipython3

    results_dict["nzdir_means"]




.. parsed-literal::

    array([0.91527627, 0.92144451, 0.92166271, 0.92410584, 0.92118734,
           0.91847357, 0.92651638, 0.91452663, 0.92038542, 0.92942564,
           0.93107928, 0.91022267, 0.92142493, 0.92510869, 0.91931933,
           0.92364447, 0.919305  , 0.92659316, 0.91014124, 0.92499533])



.. code:: ipython3

    spread = np.std(results_dict["nzdir_means"])

.. code:: ipython3

    spread




.. parsed-literal::

    np.float64(0.005498408843907313)



Again, not a huge spread in predicted mean redshifts based solely on
bootstraps, even with only ~20,000 galaxies.
