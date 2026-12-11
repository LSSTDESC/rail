Running RAIL with a different dataset
=====================================

**Authors:** Sam Schmidt

**Last run successfully:** Feb 9, 2026

This is a notebook with a quick example of running a ``rail`` algoritm
with a different dataset and overriding configuration parameters.

Most of our other demo notebooks use small datasets included with the
RAIL demo package, all with the same input names. These datasets are
named consistently with many of the default parameter values used in
RAIL, e.g. ``hdf5_groupname="photometry"`` and ugrizy photometry named
in a pattern ``"mag_{band}_lsst"``, often specified in
``SHARED_PARAMS``.

This notebook will just show a quick run with an alternate dataset,
showing the values that users will likely need to change in order to get
things running.

**Note:** If you’re interested in running this in pipeline mode, see
`16_Running_with_different_data.ipynb <https://github.com/LSSTDESC/rail/blob/main/pipeline_examples/estimation_examples/16_Running_with_different_data.ipynb>`__
in the ``pipeline_examples/estimation_examples/`` folder.

.. code:: ipython3

    import os
    from pathlib import Path
    
    import matplotlib.pyplot as plt
    import tables_io
    
    from rail import interactive as ri
    
    DOWNLOADS_DIR = Path("../examples_data")
    DOWNLOADS_DIR.mkdir(exist_ok=True)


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


First, we’ll start with grabbing some small datasets from NERSC, a tar
file with some data drawn from the Roman-Rubin simulation:

.. code:: ipython3

    training_file = DOWNLOADS_DIR / "romanrubin_demo_data.tar"
    
    if not os.path.exists(training_file):
        os.system(
            f"curl -O https://portal.nersc.gov/cfs/lsst/PZ/romanrubin_demo_data.tar --create-dirs --output-dir {DOWNLOADS_DIR}"
        )
    os.system(f"tar -xvf {training_file} --directory {DOWNLOADS_DIR}")


.. parsed-literal::

      % Total    % Received % Xferd  Average Speed   Time    Time     Time  Current
                                     Dload  Upload   Total   Spent    Left  Speed
      0     0    0     0    0     0      0      0 --:--:-- --:--:-- --:--:--     0100 4670k  100 4670k    0     0  28.9M      0 --:--:-- --:--:-- --:--:-- 29.0M
    x romanrubin_train_data.hdf5
    x romanrubin_test_data.hdf5




.. parsed-literal::

    0



Let’s load one of the files and look at the contents:

.. code:: ipython3

    trainFile = DOWNLOADS_DIR / "romanrubin_train_data.hdf5"
    training_data = tables_io.read(trainFile)
    training_data.keys()




.. parsed-literal::

    odict_keys(['H', 'H_err', 'J', 'J_err', 'g', 'g_err', 'i', 'i_err', 'r', 'r_err', 'redshift', 'u', 'u_err', 'y', 'y_err', 'z', 'z_err'])



We can see that, unlike the demo data in other notebooks, there is no
top level hdf5_groupname of “photometry”, the data is directly in the
top level of the hdf5 file. As such, we will need to specify
``hdf5_groupname=""`` to override the default value of ``"photometry"``
in RAIL.

We also see that the magnitudes and errors are simply named with the
band name, e.g. ``"u"`` rather than ``"mag_u_lsst"``. Again, we will
need to specify the band and error names in order to override the
defaults in RAIL. Let’s do that below, using the KNearNeighInformer and
Estimator algorithms:

.. code:: ipython3

    testFile = DOWNLOADS_DIR / "romanrubin_test_data.hdf5"
    test_data = tables_io.read(testFile)

The dataset-specific parameters
-------------------------------

We will need to specify several parameters to override the default
values in RAIL, we can create a dictionary of these and pass those into
the ``make_stage`` for our informer. Because we have Roman J and H, we
will also demonstrate running with 8 bands rather than the default six.

RAIL requires that we specify the names of the input columns as
``bands``, and the input errors on those as ``err_bands``. Most
algorithms also require a ``ref_band``. To handle non-detections, RAIL
uses a dictionary of ``mag_limits`` which must contain keys for all of
the columns in ``bands`` and a float for the value with which the
non-detect will be replaced. You may also need to specify a different
``nondetect_val`` if the dataset has a different convention for
non-detections (in this dataset, our non-detetions have a value of
``np.inf``).

**NOTE:** RAIL uses ``SHARED_PARAMS``, a central location for specifying
a subset of parameters that are common to a dataset, and setting them in
one place when running multiple algorithms. However, any configuration
parameters specified as ``SHARED_PARAMS`` can be overridden in the same
way as any other parameter, there is nothing special about them, and we
will do that here with ``bands``, ``err_bands``, etc…

Let’s set up our dictionary with these values:

.. code:: ipython3

    bands = ["u", "g", "r", "i", "z", "y", "J", "H"]
    errbands = []
    maglims = {}
    limvals = [27.8, 29.0, 29.1, 28.6, 28.0, 27.0, 26.4, 26.4]
    for band, limval in zip(bands, limvals):
        errbands.append(f"{band}_err")
        maglims[band] = limval
    
    
    print(bands)
    print(errbands)
    print(maglims)


.. parsed-literal::

    ['u', 'g', 'r', 'i', 'z', 'y', 'J', 'H']
    ['u_err', 'g_err', 'r_err', 'i_err', 'z_err', 'y_err', 'J_err', 'H_err']
    {'u': 27.8, 'g': 29.0, 'r': 29.1, 'i': 28.6, 'z': 28.0, 'y': 27.0, 'J': 26.4, 'H': 26.4}


.. code:: ipython3

    knn_dict = dict(
        hdf5_groupname="", bands=bands, err_bands=errbands, mag_limits=maglims, ref_band="i"
    )

We can now feed this into our inform stage:

.. code:: ipython3

    pz_model = ri.estimation.algos.k_nearneigh.k_near_neigh_informer(
        training_data=training_data, **knn_dict
    )["model"]


.. parsed-literal::

    [2m2026-12-09 18:39:01[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, KNearNeighInformer[0m


.. parsed-literal::

    [2m2026-12-09 18:39:01[0m [[32m[1minfo     [0m] [1msplit into 11250 training and 3750 validation samples[0m


.. parsed-literal::

    [2m2026-12-09 18:39:01[0m [[32m[1minfo     [0m] [1mfinding best fit sigma and NNeigh...[0m


.. parsed-literal::

    [2m2026-12-09 18:39:11[0m [[32m[1minfo     [0m] [1m
    
    
    best fit values are sigma=0.017222222222222222 and numneigh=7
    
    
    [0m


.. parsed-literal::

    [2m2026-12-09 18:39:11[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: inprogress_model.pkl, KNearNeighInformer[0m


We can use the same dictionary to specify overrides for the estimator
stage:

.. code:: ipython3

    results = ri.estimation.algos.k_nearneigh.k_near_neigh_estimator(
        input_data=test_data, model=pz_model, **knn_dict
    )


.. parsed-literal::

    [2m2026-12-09 18:39:11[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, KNearNeighEstimator[0m


.. parsed-literal::

    [2m2026-12-09 18:39:11[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: {'kdtree': <sklearn.neighbors._kd_tree.KDTree object at 0x3838bc820>, 'bestsig': np.float64(0.017222222222222222), 'nneigh': 7, 'truezs': array([0.61988401, 1.74063779, 1.08068781, ..., 0.25938554, 0.92907312,
           2.84295586], shape=(15000,)), 'only_colors': False}, KNearNeighEstimator[0m


.. parsed-literal::

    [2m2026-12-09 18:39:11[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 20,000[0m


.. parsed-literal::

    [2m2026-12-09 18:39:11[0m [[32m[1minfo     [0m] [1mProcess 0 estimating PZ PDF for rows 0 - 20,000[0m


.. parsed-literal::

    [2m2026-12-09 18:39:12[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, KNearNeighEstimator[0m


Let’s plot the mode vs the true redshift to make sure that things ran
properly:

.. code:: ipython3

    zmode = results["output"].ancil["zmode"].flatten()

Let’s plot the redshift mode against the true redshifts to see how they
look:

.. code:: ipython3

    plt.figure(figsize=(8, 8))
    plt.scatter(test_data["redshift"], zmode, s=1, c="k", label="KNN mode")
    plt.plot([0, 3], [0, 3], "r--")
    plt.xlabel("true redshift")
    plt.ylabel("KNN mode")




.. parsed-literal::

    Text(0, 0.5, 'KNN mode')




.. image:: Running_with_different_data_files/Running_with_different_data_19_1.png


Yes, things look very nice, and the inclusion of NIR photometry gives us
very little scatter and very few outliers!

Clean up downloaded files
-------------------------

.. code:: ipython3

    for file in [training_file, trainFile, testFile]:
        file.unlink()
