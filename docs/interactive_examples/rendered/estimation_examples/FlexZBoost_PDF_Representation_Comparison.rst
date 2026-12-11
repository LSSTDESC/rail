FlexZBoost PDF Representation Comparison
========================================

**Author:** Drew Oldag

**Last Run Successfully:** Feb 9, 2026

This notebook does a quick comparison of storage requirements for
Flexcode output using two different storage techniques. We’ll compare
``qp.interp`` (x,y interpolated) output against the native
parameterization of ``qp_flexzboost``.

**Note:** If you’re interested in running this in pipeline mode, see
`01_FlexZBoost_PDF_Representation_Comparison.ipynb <https://github.com/LSSTDESC/rail/blob/main/pipeline_examples/estimation_examples/01_FlexZBoost_PDF_Representation_Comparison.ipynb>`__
in the ``pipeline_examples/estimation_examples/`` folder.

.. code:: ipython3

    import matplotlib.pyplot as plt
    import numpy as np
    import qp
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


Create references to the training and test data.

.. code:: ipython3

    trainFile = find_rail_file("examples_data/testdata/test_dc2_training_9816.hdf5")
    testFile = find_rail_file("examples_data/testdata/test_dc2_validation_9816.hdf5")
    training_data = tables_io.read(trainFile)
    test_data = tables_io.read(testFile)

Define the configurations for the ML model to be trained by Flexcode.
Specifically we’ll use Xgboost with a set of 35 cosine basis functions.

.. code:: ipython3

    fz_dict = dict(
        zmin=0.0,
        zmax=3.0,
        nzbins=301,
        trainfrac=0.75,
        bumpmin=0.02,
        bumpmax=0.35,
        nbump=20,
        sharpmin=0.7,
        sharpmax=2.1,
        nsharp=15,
        max_basis=35,
        basis_system="cosine",
        hdf5_groupname="photometry",
        regression_params={"max_depth": 8, "objective": "reg:squarederror"},
    )

.. code:: ipython3

    model = ri.estimation.algos.flexzboost.flex_z_boost_informer(
        training_data=training_data, **fz_dict
    )


.. parsed-literal::

    [2m2026-12-09 18:36:47[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, FlexZBoostInformer[0m


.. parsed-literal::

    [2m2026-12-09 18:36:47[0m [[32m[1minfo     [0m] [1mstacking some data...         [0m


.. parsed-literal::

    [2m2026-12-09 18:36:47[0m [[32m[1minfo     [0m] [1mread in training data         [0m


.. parsed-literal::

    [2m2026-12-09 18:36:47[0m [[32m[1minfo     [0m] [1mfit the model...              [0m


.. parsed-literal::

    [2m2026-12-09 18:36:55[0m [[32m[1minfo     [0m] [1mfinding best bump thresh...   [0m


.. parsed-literal::

    [2m2026-12-09 18:37:06[0m [[32m[1minfo     [0m] [1mfinding best sharpen parameter...[0m


.. parsed-literal::

    [2m2026-12-09 18:37:15[0m [[32m[1minfo     [0m] [1mRetraining with full training set...[0m


.. parsed-literal::

    [2m2026-12-09 18:37:20[0m [[32m[1minfo     [0m] [1mBest bump = 0.10684210526315789, best sharpen = 1.3[0m


.. parsed-literal::

    [2m2026-12-09 18:37:20[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: inprogress_model.pkl, FlexZBoostInformer[0m


Now we configure the RAIL stage that will evaluate test data using the
saved model. Note that we specify ``qp_representation='flexzboost'``
here to instruct ``rail_flexzboost`` to store the model weights using
``qp_flexzboost``.

Now we actually evaluate the test data, 20,449 example galaxies, using
the trained model.

.. code:: ipython3

    %%time
    fzresults_qp_flexzboost = ri.estimation.algos.flexzboost.flex_z_boost_estimator(
        input_data=test_data, model=model["model"]
    )


.. parsed-literal::

    [2m2026-12-09 18:37:20[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, FlexZBoostEstimator[0m


.. parsed-literal::

    [2m2026-12-09 18:37:20[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: <flexcode.core.FlexCodeModel object at 0x3833482f0>, FlexZBoostEstimator[0m


.. parsed-literal::

    [2m2026-12-09 18:37:20[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 20,449[0m


.. parsed-literal::

    [2m2026-12-09 18:37:20[0m [[32m[1minfo     [0m] [1mProcess 0 estimating PZ PDF for rows 0 - 20,449[0m


.. parsed-literal::

    [2m2026-12-09 18:37:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, FlexZBoostEstimator[0m


.. parsed-literal::

    CPU times: user 4.6 s, sys: 127 ms, total: 4.73 s
    Wall time: 4.72 s


Example calculating median and mode. Note that we’re using the
``%%timeit`` magic command to get an estimate of the time required for
calculating ``median``, but we’re using ``%%time`` to estimate the
``mode``. This is because ``qp`` will cache the output of the ``pdf``
function for a given grid. If we used ``%%timeit``, then the resulting
estimate would average the run time of one non-cached calculation and
N-1 cached calculations.

.. code:: ipython3

    zgrid = np.linspace(0, 3.0, 301)

.. code:: ipython3

    %%time
    fz_medians_qp_flexzboost = fzresults_qp_flexzboost["output"].median()


.. parsed-literal::

    CPU times: user 272 ms, sys: 1.15 ms, total: 273 ms
    Wall time: 273 ms


.. code:: ipython3

    %%time
    fz_modes_qp_flexzboost = fzresults_qp_flexzboost["output"].mode(grid=zgrid)


.. parsed-literal::

    CPU times: user 219 ms, sys: 49.3 ms, total: 268 ms
    Wall time: 268 ms


Plotting median values.

.. code:: ipython3

    fz_medians_qp_flexzboost = fzresults_qp_flexzboost["output"].median()
    
    plt.hist(fz_medians_qp_flexzboost, bins=np.linspace(-0.005, 3.005, 101))
    plt.xlabel("redshift")
    plt.ylabel("Number")




.. parsed-literal::

    Text(0, 0.5, 'Number')




.. image:: FlexZBoost_PDF_Representation_Comparison_files/FlexZBoost_PDF_Representation_Comparison_15_1.png


Example convertion to a ``qp.hist`` histogram representation.

.. code:: ipython3

    %%timeit
    bins = np.linspace(0, 3, 301)
    fzresults_qp_flexzboost["output"].convert_to(qp.hist_gen, bins=bins)


.. parsed-literal::

    291 ms ± 2.84 ms per loop (mean ± std. dev. of 7 runs, 1 loop each)


Now we’ll repeat the experiment using ``qp.interp`` storage. Again,
we’ll define the RAIL stage to evaluate the test data using the saved
model, but instruct ``rail_flexzboost`` to store the output as x,y
interpolated values using ``qp.interp``.

Finally we evaluate the test data again using the trained model, and
then print out the size of the file that was saved using the x,y
interpolated technique.

.. code:: ipython3

    fzresults_qp_interp = ri.estimation.algos.flexzboost.flex_z_boost_estimator(
        input_data=test_data,
        model=model["model"],
        qp_representation="interp",
        calculated_point_estimates=[],
    )


.. parsed-literal::

    [2m2026-12-09 18:37:28[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, FlexZBoostEstimator[0m


.. parsed-literal::

    [2m2026-12-09 18:37:28[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: <flexcode.core.FlexCodeModel object at 0x3833482f0>, FlexZBoostEstimator[0m


.. parsed-literal::

    [2m2026-12-09 18:37:28[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 20,449[0m


.. parsed-literal::

    [2m2026-12-09 18:37:28[0m [[32m[1minfo     [0m] [1mProcess 0 estimating PZ PDF for rows 0 - 20,449[0m


.. parsed-literal::

    [2m2026-12-09 18:37:33[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, FlexZBoostEstimator[0m


Example calculating median and mode. Note that we’re using the
``%%timeit`` magic command to get an estimate of the time required for
calculating ``median``, but we’re using ``%%time`` to estimate the
``mode``. This is because ``qp`` will cache the output of the ``pdf``
function for a given grid. If we used ``%%timeit``, then the resulting
estimate would average the run time of one non-cached calculation and
N-1 cached calculations.

.. code:: ipython3

    zgrid = np.linspace(0, 3.0, 301)

.. code:: ipython3

    %%timeit
    fz_medians_qp_interp = fzresults_qp_interp["output"].median()


.. parsed-literal::

    270 ms ± 1.55 ms per loop (mean ± std. dev. of 7 runs, 1 loop each)


.. code:: ipython3

    %%time
    fz_modes_qp_interp = fzresults_qp_interp["output"].mode(grid=zgrid)


.. parsed-literal::

    CPU times: user 219 ms, sys: 43.6 ms, total: 262 ms
    Wall time: 262 ms


Plotting median values.

.. code:: ipython3

    fz_medians_qp_interp = fzresults_qp_interp["output"].median()
    plt.hist(fz_medians_qp_interp, bins=np.linspace(-0.005, 3.005, 101))
    plt.xlabel("redshift")
    plt.ylabel("Number")




.. parsed-literal::

    Text(0, 0.5, 'Number')




.. image:: FlexZBoost_PDF_Representation_Comparison_files/FlexZBoost_PDF_Representation_Comparison_26_1.png


Example convertion to a ``qp.hist`` histogram representation.

.. code:: ipython3

    %%timeit
    bins = np.linspace(0, 3, 301)
    fzresults_qp_interp["output"].convert_to(qp.hist_gen, bins=bins)


.. parsed-literal::

    291 ms ± 3.04 ms per loop (mean ± std. dev. of 7 runs, 1 loop each)

