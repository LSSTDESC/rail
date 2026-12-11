Somoclu SOM Summarizer Demo
===========================

**Author:** Ziang Yan, Sam Schmidt

**Last successfully run:** Feb 9, 2026

This notebook shows a quick demonstration of the use of the
``SOMocluSummarizer`` summarization module. Algorithmically, this module
is not very different from the NZDir estimator/summarizer. NZDir
operates by finding neighboring photometric points around spectroscopic
objects. SOMocluSummarizer takes a large training set of data in the
``Inform_SOMocluUmmarizer`` stage and trains a self-organized map (SOM)
(using code from the ``somoclu`` package available at:
https://github.com/peterwittek/somoclu/). Once the SOM is set up, the
“best match unit” are determined for both the photometric/unknown data
and a set of spectroscopic data with known redshifts. For each SOM cell,
the algorithm constructs a histogram using the spectroscopic members
mapped to that cell, and weights these by the number of photometric
galaxies in that cell. Both the photometric and spectroscopic datasets
can also employ an optional weight per-galaxy.

The summarizer also identifies SOM cells that contain photometric data
but do not contain and galaxies with a measured spec-z, and thus do not
have an obvious redshift estimate. It writes out the (raveled) SOM cell
indices that contain “uncovered”/uncalibratable data to the file
specified by the ``uncovered_cell_file`` option as a list of integers.
The cellIDs and galaxy/objIDs for all photometric galaxies will be
written out to the file specified by the ``cellid_output`` parameter.
Any galaxies in these cells should really be removed, and thus some
iteration may be necessary in defining bin membership by looking at the
properties of objects in these uncovered cells before a final N(z) is
estimated, as otherwise a bias may be present.

The shape and number of cells used in constructing the SOM affects
performance, as do several tuning parameters. This paper,
http://www.giscience2010.org/pdfs/paper_230.pdf gives a rough guideline
that the number of cells should be of the order ~ 5 x sqrt (number of
data rows x number of column rows), though this is a rough guide. Some
studies have found a 2D SOM that is more elongated in one direction to
be preferential, while others claim that a square layout is optimal, the
user can set the number of cells in each SOM dimension via the
``n_rows`` and ``n_cols`` parameters. For more discussion on SOMs see
the Appendices of this KiDS paper: http://arxiv.org/abs/1909.09632.

As with the other RAIL summarizers, we bootstrap the spectroscopic
sample and return N bootstraps in an ensemble, along with a single
fiducial N(z) estimate.

More specific details of the algorithm’s set up will be described in the
course of this notebook, along with some illustrative plots.

**Note:** If you’re interested in running this in pipeline mode, see
`11_SomocluSOM.ipynb <https://github.com/LSSTDESC/rail/blob/main/pipeline_examples/estimation_examples/11_SomocluSOM.ipynb>`__
in the ``pipeline_examples/estimation_examples/`` folder.

Let’s set up our dependencies:

.. code:: ipython3

    import os
    from pathlib import Path
    
    import matplotlib.pyplot as plt
    import numpy as np
    import rail.interactive as ri
    import tables_io
    from rail.estimation.algos.somoclu_som import get_bmus, plot_som
    from rail.utils.path_utils import find_rail_file
    from scipy.stats import norm
    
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


First, let’s grab some data files. For the SOM, we will want to train on
a fairly large, representative set that encompasses all of our expected
data. We’ll grab a larger data file than we typically use in our demos
to ensure that we construct a meaningful SOM.

This data consists of ~150,000 galaxies from a single healpix pixel of
the comsoDC2 truth catalog with mock 10-year magnitude errors added. It
is cut at a relatively bright i<23.5 magnitudes in order to concentrate
on galaxies with particularly high S/N rates.

.. code:: ipython3

    training_file = DOWNLOADS_DIR / "healpix_10326_bright_data.hdf5"
    
    if not os.path.exists(training_file):
        os.system(
            f"curl https://portal.nersc.gov/cfs/lsst/PZ/healpix_10326_bright_data.hdf5 --output {training_file}"
        )


.. parsed-literal::

      % Total    % Received % Xferd  Average Speed   Time    Time     Time  Current
                                     Dload  Upload   Total   Spent    Left  Speed
      0     0    0     0    0     0      0      0 --:--:-- --:--:-- --:--:--     0100 9434k  100 9434k    0     0  45.8M      0 --:--:-- --:--:-- --:--:-- 46.0M


.. code:: ipython3

    # way to get big data file
    training_data = tables_io.read(training_file)

Now, let’s set up the inform stage for our summarizer

We need to define all of our necessary initialization params, which
includes the following: - ``name`` (str): the name of our estimator, as
utilized by ceci - ``model`` (str): the name for the model file
containing the SOM and associated parameters that will be written by
this stage - ``hdf5_groupname`` (str): name of the hdf5 group (if any)
where the photometric data resides in the training file - ``n_rows``
(int): the number of dimensions in the y-direction for our 2D SOM -
``n_columns`` (int): the number of dimensions in the x-direction for our
2D SOM - ``gridtype`` (str): the parameter that specifies the grid form
of the nodes. Options: ``rectangular``\ (default) and ``hexagonal``. -
``initialization`` (str): the parameter specifying the method of
initializing the SOM. Options: ``pca``: principal componant analysis
(default); ``random``: randomly initialize the SOM. - ``maptype`` (str):
the parameter specifying the map topology. Options:
``planar``\ (default) and ``toroid``. - ``n_epochs`` (int): the number
of iteration steps during SOM training. SOMs can take a while to
converge, so we will use a fairly large number of 500,000 iterations. -
``std_coeff`` (float): the “radius” of how far to spread changes in the
SOM - ``som_learning_rate`` (float): a number between 0 and 1 that
controls how quickly the weighting function decreases. SOM’s are not
guaranteed to converge mathematically, and so this parameter tunes how
the response drops per iteration. A typical values we might use might be
between 0.5 and 0.75. - ``column_usage`` (str): this value determines
what values will be used to construct the SOM, valid choices are
``colors``, ``magandcolors``, and ``columns``. If set to ``colors``, the
code will take adjacent columns as specified in ``usecols`` to construct
colors and use those as SOM inputs. If set to ``magandcolors`` it will
use the single column specfied by ``ref_column_name`` and the
aforementioned colors to construct the SOM. If set to ``columns`` then
it will simply take each of the columns in ``usecols`` with no
modification. So, if a user wants to use K magnitudes and L colors, they
can precompute the colors and specify all names in ``usecols``. NOTE:
accompanying ``usecols`` you must have a ``nondetect_val`` dictionary
that lists the replacement values for any non-detection-valued entries
for each column, see the code for an example dictionary. WE will set
``column_usage`` to colors and use only colors in this example notebook.

.. code:: ipython3

    dim = 71
    grid_type = "hexagonal"
    
    
    inform_dict = dict(
        hdf5_groupname="photometry",
        n_rows=dim,
        n_columns=dim,
        gridtype=grid_type,
        maptype="toroid",
        n_epochs=30,
        std_coeff=12.0,
        som_learning_rate=0.75,
        column_usage="colors",
    )

.. code:: ipython3

    model = ri.estimation.algos.somoclu_som.somoclu_informer(
        training_data=training_data, **inform_dict
    )["model"]


.. parsed-literal::

    [2m2026-12-09 19:07:09[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, SOMocluInformer[0m


.. parsed-literal::

    [2m2026-12-09 19:08:01[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: inprogress_model.pkl, SOMocluInformer[0m


.. code:: ipython3

    model.keys()




.. parsed-literal::

    dict_keys(['som', 'usecols', 'ref_column', 'n_rows', 'n_columns', 'column_usage'])



To visualize our SOM, let’s calculate the cell occupation of our
training sample, as well as the mean redshift of the galaxies in each
cell. The SOM took colors as inputs, so we will need to construct the
colors for our training set galaxie:

.. code:: ipython3

    bands = ["u", "g", "r", "i", "z", "y"]
    bandnames = [f"mag_{band}_lsst" for band in bands]
    ngal = len(training_data["photometry"]["mag_i_lsst"])
    colors = np.zeros([5, ngal])
    for i in range(5):
        colors[i] = (
            training_data["photometry"][bandnames[i]]
            - training_data["photometry"][bandnames[i + 1]]
        )

We can calculate the best SOM cell using the get_bmus() function defined
in somoclu_som.py, which will return the 2D SOM coordinates for each
galaxy, and then use these for our visualizations (this step might take
a while):

.. code:: ipython3

    SOM = model["som"]
    bmu_coordinates = get_bmus(SOM, colors.T).T

.. code:: ipython3

    meanszs = np.zeros_like(SOM.umatrix)
    cellocc = np.zeros_like(SOM.umatrix)
    
    for i in range(training_data["photometry"]["redshift"].size):
        bmu_x, bmu_y = bmu_coordinates.T[i]
        meanszs[bmu_x, bmu_y] += training_data["photometry"]["redshift"][i]
        cellocc[bmu_x, bmu_y] += 1
    meanszs /= cellocc


.. parsed-literal::

    /var/folders/26/trd4y7vd4734y5jcm_1fkn448vb1ml/T/ipykernel_92877/94531723.py:8: RuntimeWarning: invalid value encountered in divide
      meanszs /= cellocc


Here is the cell occupation distribution:

.. code:: ipython3

    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(12, 12))
    plot_som(
        ax,
        cellocc.T,
        grid_type=grid_type,
        cbar_name="cell occupation",
    )



.. image:: SomocluSOM_files/SomocluSOM_17_0.png


And here is the mean redshift per cell:

.. code:: ipython3

    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(12, 12))
    plot_som(ax, meanszs.T, grid_type=grid_type, cbar_name="mean redshift")



.. image:: SomocluSOM_files/SomocluSOM_19_0.png


Note that there is spatial correlation between redshift and cell
position, which is good, this is showing how there are gradual changes
in redshift between similarly-colored galaxies (and sometimes abrupt
changes, when degeneracies are present).

Now that we have illustrated what exactly we have constructed, let’s use
the SOM to predict the redshift distribution for a set of photometric
objects. We will make a simple cut in spectroscopic redshift to create a
compact redshift bin. In more realistic circumstances we would likely be
using color cuts or photometric redshift estimates to define our test
bin(s). We will cut our photometric sample to only include galaxies in
0.5<specz<0.9.

We will need to trim both our spec-z set to i<23.5 to match our trained
SOM:

.. code:: ipython3

    testfile = find_rail_file("examples_data/testdata/test_dc2_training_9816.hdf5")
    data = tables_io.read(testfile)["photometry"]
    mask = (data["redshift"] > 0.2) & (data["redshift"] < 0.5)
    brightmask = (mask) & (data["mag_i_lsst"] < 23.5)
    trim_data = {}
    bright_data = {}
    for key in data.keys():
        trim_data[key] = data[key][mask]
        bright_data[key] = data[key][brightmask]
    test_data = dict(photometry=trim_data)
    bright_data = dict(photometry=bright_data)

.. code:: ipython3

    specfile = find_rail_file("examples_data/testdata/test_dc2_validation_9816.hdf5")
    spec_data = tables_io.read(specfile)["photometry"]
    smask = spec_data["mag_i_lsst"] < 23.5
    trim_spec = {}
    for key in spec_data.keys():
        trim_spec[key] = spec_data[key][smask]
    spec_data = dict(photometry=trim_spec)

Note that we have removed the ‘photometry’ group, we will specify the
``phot_groupname`` as “” in the parameters below.

As before, let us specify our initialization params for the
SomocluSOMSummarizer stage, including:

-  ``model``: name of the pickled model that we created, in this case
   “output_SOM_model.pkl”
-  ``hdf5_groupname`` (str): hdf5 group for our photometric data (in our
   case ““)
-  ``objid_name`` (str): string specifying the name of the ID column, if
   present photom data, will be written out to cellid_output file
-  ``spec_groupname`` (str): hdf5 group for the spectroscopic data
-  ``nzbins`` (int): number of bins to use in our histogram ensemble
-  ``nsamples`` (int): number of bootstrap samples to generate
-  ``output`` (str): name of the output qp file with N samples
-  ``single_NZ`` (str): name of the qp file with fiducial distribution
-  ``uncovered_cell_file`` (str): name of hdf5 file containing a list of
   all of the cells with phot data but no spec-z objects: photometric
   objects in these cells will *not* be accounted for in the final N(z),
   and should really be removed from the sample before running the
   summarizer. Note that we return a single integer that is constructed
   from the pairs of SOM cell indices via
   ``np.ravel_multi_index``\ (indices).

.. code:: ipython3

    summ_dict = dict(
        model=model,
        hdf5_groupname="photometry",
        spec_groupname="photometry",
        nzbins=101,
        nsamples=25,
        output="SOM_ensemble.hdf5",
        single_NZ="fiducial_SOMoclu_NZ.hdf5",
        uncovered_cell_file="all_uncovered_cells.hdf5",
        objid_name="id",
        cellid_output="output_cellIDs.hdf5",
    )

Now let’s initialize and run the summarizer. One feature of the SOM: if
any SOM cells contain photometric data but do not contain any redshifts
values in the spectroscopic set, then no reasonable redshift estimate
for those objects is defined, and they are skipped. The method currently
prints the indices of uncovered cells, we may modify the algorithm to
actually output the uncovered galaxies in a separate file in the future.

.. code:: ipython3

    output_dict = ri.estimation.algos.somoclu_som.somoclu_summarizer(
        input_data=test_data, spec_data=spec_data, **summ_dict
    )


.. parsed-literal::

    [2m2026-12-09 19:08:06[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, SOMocluSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 19:08:06[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  spec_input: None, SOMocluSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 19:08:06[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: {'som': <somoclu.train.Somoclu object at 0x38a068590>, 'usecols': ['mag_u_lsst', 'mag_g_lsst', 'mag_r_lsst', 'mag_i_lsst', 'mag_z_lsst', 'mag_y_lsst'], 'ref_column': 'mag_i_lsst', 'n_rows': 71, 'n_columns': 71, 'column_usage': 'colors'}, SOMocluSummarizer[0m


.. parsed-literal::

    Warning: number of clusters is not provided. The SOM will NOT be grouped into clusters.


.. parsed-literal::

    Process 0 running summarizer on chunk 0 - 1545
    [2m2026-12-09 19:08:07[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  cellid_output: inprogress_output_cellIDs.hdf5, SOMocluSummarizer[0m


.. parsed-literal::

    the following clusters contain photometric data but not spectroscopic data:
    {np.int64(4098), np.int64(4101), np.int64(4105), np.int64(10), np.int64(4115), np.int64(4122), np.int64(39), np.int64(4137), np.int64(2099), np.int64(2119), np.int64(2126), np.int64(79), np.int64(4186), np.int64(4199), np.int64(118), np.int64(4231), np.int64(4243), np.int64(4249), np.int64(4255), np.int64(4265), np.int64(2218), np.int64(4283), np.int64(4285), np.int64(4286), np.int64(195), np.int64(4298), np.int64(4310), np.int64(2265), np.int64(4316), np.int64(4320), np.int64(4322), np.int64(229), np.int64(4329), np.int64(4334), np.int64(243), np.int64(4342), np.int64(4344), np.int64(4346), np.int64(4358), np.int64(2314), np.int64(2329), np.int64(4387), np.int64(2340), np.int64(4395), np.int64(4409), np.int64(4411), np.int64(2365), np.int64(4417), np.int64(4442), np.int64(4443), np.int64(346), np.int64(350), np.int64(4449), np.int64(4465), np.int64(4489), np.int64(2442), np.int64(4492), np.int64(4497), np.int64(4498), np.int64(4509), np.int64(4515), np.int64(4523), np.int64(2479), np.int64(4535), np.int64(2494), np.int64(2495), np.int64(2497), np.int64(2513), np.int64(4563), np.int64(2525), np.int64(2527), np.int64(2528), np.int64(4575), np.int64(4578), np.int64(2534), np.int64(4582), np.int64(2547), np.int64(2555), np.int64(4606), np.int64(2563), np.int64(2572), np.int64(2575), np.int64(2577), np.int64(4629), np.int64(4631), np.int64(2589), np.int64(2590), np.int64(4647), np.int64(4649), np.int64(2603), np.int64(4656), np.int64(2609), np.int64(2612), np.int64(2624), np.int64(4673), np.int64(4675), np.int64(4679), np.int64(2644), np.int64(2649), np.int64(2653), np.int64(4708), np.int64(2664), np.int64(2666), np.int64(4715), np.int64(4716), np.int64(4718), np.int64(2671), np.int64(4721), np.int64(2678), np.int64(2679), np.int64(4728), np.int64(4736), np.int64(2691), np.int64(4745), np.int64(4747), np.int64(4758), np.int64(4767), np.int64(2724), np.int64(4773), np.int64(4772), np.int64(4777), np.int64(4778), np.int64(2731), np.int64(4780), np.int64(4789), np.int64(2752), np.int64(4800), np.int64(2754), np.int64(4819), np.int64(2771), np.int64(732), np.int64(2793), np.int64(4842), np.int64(4848), np.int64(4850), np.int64(4856), np.int64(4861), np.int64(2814), np.int64(2824), np.int64(2827), np.int64(781), np.int64(4885), np.int64(4886), np.int64(2838), np.int64(4889), np.int64(793), np.int64(2850), np.int64(4901), np.int64(4903), np.int64(4904), np.int64(2856), np.int64(4910), np.int64(2868), np.int64(2869), np.int64(2871), np.int64(2877), np.int64(4932), np.int64(4936), np.int64(4939), np.int64(2897), np.int64(851), np.int64(4954), np.int64(2908), np.int64(4957), np.int64(4962), np.int64(871), np.int64(2920), np.int64(2924), np.int64(2929), np.int64(4981), np.int64(2934), np.int64(4992), np.int64(4999), np.int64(5003), np.int64(2957), np.int64(5006), np.int64(5007), np.int64(2960), np.int64(2958), np.int64(2974), np.int64(2978), np.int64(2986), np.int64(5034), np.int64(2994), np.int64(2999), np.int64(3013), np.int64(976), np.int64(3026), np.int64(3027), np.int64(3039), np.int64(3041), np.int64(3052), np.int64(3053), np.int64(3088), np.int64(3096), np.int64(3113), np.int64(3120), np.int64(3122), np.int64(3123), np.int64(3128), np.int64(3132), np.int64(3138), np.int64(3157), np.int64(3165), np.int64(3171), np.int64(3183), np.int64(3186), np.int64(3215), np.int64(3217), np.int64(3223), np.int64(3232), np.int64(3245), np.int64(3263), np.int64(3275), np.int64(3279), np.int64(3297), np.int64(3307), np.int64(3310), np.int64(1273), np.int64(3323), np.int64(1275), np.int64(3336), np.int64(3339), np.int64(3347), np.int64(3350), np.int64(1312), np.int64(1313), np.int64(3367), np.int64(3369), np.int64(1329), np.int64(1334), np.int64(3390), np.int64(3394), np.int64(3401), np.int64(3404), np.int64(1369), np.int64(3419), np.int64(3425), np.int64(1383), np.int64(3440), np.int64(1393), np.int64(3449), np.int64(1404), np.int64(3457), np.int64(3469), np.int64(3472), np.int64(3490), np.int64(3497), np.int64(3500), np.int64(3510), np.int64(3524), np.int64(1481), np.int64(3537), np.int64(3538), np.int64(1496), np.int64(3547), np.int64(1506), np.int64(1518), np.int64(1523), np.int64(1534), np.int64(3584), np.int64(1538), np.int64(1563), np.int64(1568), np.int64(1583), np.int64(3645), np.int64(3654), np.int64(1611), np.int64(1616), np.int64(3665), np.int64(3668), np.int64(3680), np.int64(3683), np.int64(3692), np.int64(3693), np.int64(1651), np.int64(1653), np.int64(3707), np.int64(3711), np.int64(3741), np.int64(3744), np.int64(3751), np.int64(3770), np.int64(3773), np.int64(3783), np.int64(3791), np.int64(1757), np.int64(3812), np.int64(1771), np.int64(1773), np.int64(3866), np.int64(3868), np.int64(3878), np.int64(1848), np.int64(1849), np.int64(3901), np.int64(3910), np.int64(1863), np.int64(3917), np.int64(3919), np.int64(3931), np.int64(3938), np.int64(3942), np.int64(3946), np.int64(1905), np.int64(3977), np.int64(3980), np.int64(3986), np.int64(3994), np.int64(3998), np.int64(4013), np.int64(1970), np.int64(4025), np.int64(4029), np.int64(4034), np.int64(4039), np.int64(1994), np.int64(4048), np.int64(2009), np.int64(4065), np.int64(4071), np.int64(4074), np.int64(4089), np.int64(2045)}
    500 out of 5041 have usable data
    [2m2026-12-09 19:08:07[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_SOM_ensemble.hdf5, SOMocluSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 19:08:07[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_NZ: inprogress_fiducial_SOMoclu_NZ.hdf5, SOMocluSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 19:08:07[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  uncovered_cluster_file: inprogress_uncovered_cluster_file, SOMocluSummarizer[0m


Let’s open the fiducial N(z) file, plot it, and see how it looks, and
compare it to the true tomographic bin file:

.. code:: ipython3

    output_dict




.. parsed-literal::

    {'output': Ensemble(the_class=hist,shape=(20, 101)),
     'single_NZ': Ensemble(the_class=hist,shape=(1, 101)),
     'cellid_output': {'id': array([8062526498, 8062526560, 8062526623, ..., 8062934098, 8062935558,
             8062937310], shape=(1545,)),
      'coord0': array([25, 28, 23, ..., 44, 36,  2], shape=(1545,)),
      'coord1': array([60, 70, 60, ..., 62, 59,  1], shape=(1545,)),
      'ravel_coord': array([1835, 2058, 1693, ..., 3186, 2615,  143], shape=(1545,)),
      'cluster_ind': array([4949, 2766, 4508, ..., 3510, 2045, 3567], shape=(1545,)),
      'cell_ravel_ind': array([1835, 2058, 1693, ..., 3186, 2615,  143], shape=(1545,))},
     'uncovered_cluster_file': set()}



.. code:: ipython3

    fid_ens = output_dict

.. code:: ipython3

    fid_ens["single_NZ"]




.. parsed-literal::

    Ensemble(the_class=hist,shape=(1, 101))



.. code:: ipython3

    def get_cont_hist(data, bins):
        hist, bin_edge = np.histogram(data, bins=bins, density=True)
        return hist, (bin_edge[1:] + bin_edge[:-1]) / 2

.. code:: ipython3

    test_nz_hist, zbin = get_cont_hist(
        test_data["photometry"]["redshift"], np.linspace(0, 3, 101)
    )
    som_nz_hist = np.squeeze(fid_ens["single_NZ"].pdf(zbin))
    # som_nz_hist = np.squeeze(fid_ens.pdf(zbin))

.. code:: ipython3

    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.set_xlabel("redshift", fontsize=15)
    ax.set_ylabel("N(z)", fontsize=15)
    ax.plot(zbin, test_nz_hist, label="True N(z)")
    ax.plot(zbin, som_nz_hist, label="SOM N(z)")
    plt.legend()




.. parsed-literal::

    <matplotlib.legend.Legend at 0x38a06ba10>




.. image:: SomocluSOM_files/SomocluSOM_34_1.png


Seems fine, roughly the correct redshift range for the lower redshift
peak, but a few secondary peaks at large z tail. What if we try the
bright dataset that we made?

.. code:: ipython3

    bright_dict = dict(
        model=model,
        hdf5_groupname="photometry",
        spec_groupname="photometry",
        nzbins=101,
        nsamples=25,
        objid_name="id",
    )
    
    bright_fid_ens = ri.estimation.algos.somoclu_som.somoclu_summarizer(
        input_data=bright_data, spec_data=spec_data, **bright_dict
    )


.. parsed-literal::

    [2m2026-12-09 19:08:07[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, SOMocluSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 19:08:07[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  spec_input: None, SOMocluSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 19:08:07[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: {'som': <somoclu.train.Somoclu object at 0x38a068590>, 'usecols': ['mag_u_lsst', 'mag_g_lsst', 'mag_r_lsst', 'mag_i_lsst', 'mag_z_lsst', 'mag_y_lsst'], 'ref_column': 'mag_i_lsst', 'n_rows': 71, 'n_columns': 71, 'column_usage': 'colors'}, SOMocluSummarizer[0m


.. parsed-literal::

    Warning: number of clusters is not provided. The SOM will NOT be grouped into clusters.


.. parsed-literal::

    Process 0 running summarizer on chunk 0 - 645
    [2m2026-12-09 19:08:07[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  cellid_output: inprogress_cellid_output.hdf5, SOMocluSummarizer[0m


.. parsed-literal::

    the following clusters contain photometric data but not spectroscopic data:
    {np.int64(3584), np.int64(1538), np.int64(2563), np.int64(4105), np.int64(10), np.int64(3088), np.int64(4115), np.int64(4629), np.int64(3096), np.int64(4122), np.int64(1563), np.int64(2590), np.int64(39), np.int64(4647), np.int64(4137), np.int64(2603), np.int64(2609), np.int64(3122), np.int64(3123), np.int64(3132), np.int64(3645), np.int64(2624), np.int64(4673), np.int64(3138), np.int64(3654), np.int64(2119), np.int64(4679), np.int64(1611), np.int64(2126), np.int64(79), np.int64(1616), np.int64(3680), np.int64(3171), np.int64(3683), np.int64(2664), np.int64(4715), np.int64(4716), np.int64(4718), np.int64(3186), np.int64(118), np.int64(3707), np.int64(3711), np.int64(4736), np.int64(2691), np.int64(3215), np.int64(3217), np.int64(4758), np.int64(3223), np.int64(3741), np.int64(4255), np.int64(3232), np.int64(4767), np.int64(4772), np.int64(4773), np.int64(4778), np.int64(2731), np.int64(4780), np.int64(3245), np.int64(3770), np.int64(3773), np.int64(2752), np.int64(4800), np.int64(2754), np.int64(3783), np.int64(4298), np.int64(3279), np.int64(4819), np.int64(2265), np.int64(4316), np.int64(732), np.int64(1757), np.int64(4320), np.int64(3297), np.int64(3812), np.int64(229), np.int64(4329), np.int64(4842), np.int64(1771), np.int64(4334), np.int64(3310), np.int64(4848), np.int64(4856), np.int64(1273), np.int64(4346), np.int64(1275), np.int64(3323), np.int64(4861), np.int64(2814), np.int64(3336), np.int64(2824), np.int64(2314), np.int64(2827), np.int64(3347), np.int64(4885), np.int64(3350), np.int64(4886), np.int64(4889), np.int64(1313), np.int64(2340), np.int64(4901), np.int64(3878), np.int64(3369), np.int64(4395), np.int64(4910), np.int64(2868), np.int64(2869), np.int64(1848), np.int64(4411), np.int64(3390), np.int64(3394), np.int64(4932), np.int64(4939), np.int64(3404), np.int64(3919), np.int64(2897), np.int64(851), np.int64(1369), np.int64(346), np.int64(4443), np.int64(3419), np.int64(4954), np.int64(350), np.int64(2920), np.int64(3946), np.int64(3440), np.int64(1393), np.int64(1905), np.int64(4981), np.int64(2934), np.int64(3449), np.int64(1404), np.int64(3457), np.int64(4999), np.int64(4489), np.int64(3977), np.int64(3980), np.int64(2957), np.int64(5007), np.int64(2960), np.int64(4497), np.int64(4498), np.int64(3994), np.int64(4509), np.int64(2974), np.int64(3490), np.int64(3500), np.int64(4013), np.int64(2479), np.int64(2994), np.int64(1970), np.int64(4535), np.int64(2999), np.int64(2497), np.int64(3013), np.int64(4039), np.int64(1994), np.int64(2513), np.int64(4563), np.int64(3027), np.int64(1496), np.int64(2009), np.int64(2525), np.int64(4575), np.int64(3041), np.int64(1506), np.int64(4071), np.int64(4074), np.int64(3053), np.int64(2547), np.int64(4089), np.int64(2555), np.int64(4606)}
    315 out of 5041 have usable data
    [2m2026-12-09 19:08:07[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, SOMocluSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 19:08:07[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_NZ: inprogress_single_NZ.hdf5, SOMocluSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 19:08:07[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  uncovered_cluster_file: inprogress_uncovered_cluster_file, SOMocluSummarizer[0m


.. code:: ipython3

    bright_fid_ens




.. parsed-literal::

    {'output': Ensemble(the_class=hist,shape=(20, 101)),
     'single_NZ': Ensemble(the_class=hist,shape=(1, 101)),
     'cellid_output': {'id': array([8062526498, 8062526623, 8062526685, 8062526747, 8062526935,
             8062527126, 8062527250, 8062527374, 8062527499, 8062527624,
             8062527748, 8062527810, 8062527934, 8062527996, 8062528183,
             8062528245, 8062528307, 8062528557, 8062528932, 8062529058,
             8062529306, 8062529369, 8062529432, 8062529557, 8062529745,
             8062529906, 8062535217, 8062536074, 8062538014, 8062539326,
             8062539994, 8062541220, 8062541283, 8062541345, 8062541407,
             8062541470, 8062541533, 8062541597, 8062541659, 8062541724,
             8062541786, 8062541849, 8062541912, 8062542038, 8062542100,
             8062542227, 8062542289, 8062542353, 8062542415, 8062542603,
             8062542666, 8062542729, 8062542791, 8062542855, 8062543043,
             8062543169, 8062543231, 8062543355, 8062543418, 8062543481,
             8062543545, 8062543608, 8062543671, 8062543861, 8062543923,
             8062543985, 8062544048, 8062544175, 8062544237, 8062544362,
             8062544424, 8062544487, 8062544550, 8062544612, 8062544678,
             8062544803, 8062544930, 8062544993, 8062545056, 8062545120,
             8062545183, 8062545310, 8062545372, 8062547065, 8062553285,
             8062554430, 8062556341, 8062556974, 8062560655, 8062560718,
             8062560843, 8062560906, 8062560968, 8062561032, 8062561160,
             8062561226, 8062561352, 8062561416, 8062561541, 8062561604,
             8062561667, 8062561733, 8062561795, 8062561858, 8062561921,
             8062562049, 8062562176, 8062562238, 8062562368, 8062562430,
             8062562493, 8062562558, 8062562622, 8062562687, 8062562749,
             8062562937, 8062563002, 8062563127, 8062563190, 8062563255,
             8062563382, 8062563509, 8062563572, 8062563635, 8062563951,
             8062564017, 8062564081, 8062564397, 8062564461, 8062564525,
             8062570225, 8062575654, 8062576214, 8062576479, 8062576768,
             8062579344, 8062582243, 8062582370, 8062582435, 8062582502,
             8062582628, 8062582690, 8062582884, 8062582947, 8062583013,
             8062583205, 8062583269, 8062583397, 8062583460, 8062583523,
             8062583588, 8062583653, 8062583720, 8062583783, 8062583848,
             8062583979, 8062584042, 8062584107, 8062584172, 8062584237,
             8062584303, 8062584434, 8062584497, 8062584559, 8062584688,
             8062584751, 8062584814, 8062584877, 8062584942, 8062585007,
             8062585139, 8062585204, 8062585269, 8062585337, 8062585463,
             8062585657, 8062585723, 8062585786, 8062585976, 8062586041,
             8062586105, 8062586170, 8062586304, 8062586367, 8062586429,
             8062586492, 8062586556, 8062586685, 8062586748, 8062586875,
             8062586937, 8062587000, 8062587131, 8062587199, 8062587387,
             8062587512, 8062587578, 8062587837, 8062588025, 8062588150,
             8062588215, 8062588278, 8062588404, 8062588530, 8062588594,
             8062588850, 8062588934, 8062591366, 8062592529, 8062594515,
             8062597579, 8062611817, 8062614146, 8062614211, 8062614277,
             8062614340, 8062614404, 8062614470, 8062614536, 8062614605,
             8062614740, 8062614810, 8062614878, 8062614944, 8062615274,
             8062615343, 8062615481, 8062615618, 8062615690, 8062615756,
             8062615818, 8062615885, 8062615952, 8062616016, 8062616080,
             8062616146, 8062616213, 8062616277, 8062616342, 8062616405,
             8062616536, 8062616740, 8062616870, 8062616939, 8062617007,
             8062617072, 8062617207, 8062617272, 8062617336, 8062617399,
             8062617465, 8062617529, 8062617593, 8062617657, 8062617727,
             8062617795, 8062617997, 8062618261, 8062618394, 8062618460,
             8062618526, 8062618591, 8062618720, 8062618985, 8062619050,
             8062619188, 8062619253, 8062619320, 8062619386, 8062619515,
             8062619581, 8062619647, 8062619716, 8062619782, 8062620045,
             8062620110, 8062620311, 8062620375, 8062620440, 8062620506,
             8062620569, 8062625243, 8062630689, 8062644926, 8062645809,
             8062649128, 8062649195, 8062649263, 8062649331, 8062649468,
             8062649535, 8062649669, 8062649740, 8062649874, 8062649941,
             8062650071, 8062650139, 8062650205, 8062650342, 8062650411,
             8062650475, 8062650684, 8062651084, 8062651151, 8062651216,
             8062651281, 8062651619, 8062651686, 8062651751, 8062651880,
             8062651950, 8062652020, 8062652087, 8062652224, 8062652361,
             8062652427, 8062652561, 8062652627, 8062652694, 8062652829,
             8062652962, 8062653029, 8062653160, 8062653227, 8062653294,
             8062653490, 8062653559, 8062653628, 8062653694, 8062653762,
             8062653829, 8062653965, 8062654031, 8062654237, 8062654303,
             8062654439, 8062654575, 8062654840, 8062654907, 8062654974,
             8062655036, 8062655164, 8062655296, 8062655361, 8062655431,
             8062655700, 8062655765, 8062655837, 8062656038, 8062656102,
             8062656173, 8062656238, 8062656378, 8062656512, 8062656576,
             8062656708, 8062670903, 8062677861, 8062687518, 8062687585,
             8062687649, 8062687927, 8062688069, 8062688206, 8062688358,
             8062688496, 8062688637, 8062688709, 8062688779, 8062688850,
             8062689255, 8062689320, 8062689391, 8062689805, 8062689873,
             8062689939, 8062690087, 8062690156, 8062690223, 8062690295,
             8062690367, 8062690433, 8062690639, 8062690849, 8062690920,
             8062690990, 8062691057, 8062691342, 8062691412, 8062691829,
             8062691900, 8062691967, 8062692039, 8062692109, 8062692177,
             8062692249, 8062692387, 8062692520, 8062692654, 8062692797,
             8062693074, 8062693141, 8062693275, 8062693616, 8062693886,
             8062693953, 8062694084, 8062694153, 8062694227, 8062694362,
             8062694433, 8062694703, 8062694771, 8062694908, 8062694973,
             8062695111, 8062695181, 8062695251, 8062695319, 8062695392,
             8062695528, 8062695594, 8062695665, 8062695739, 8062695952,
             8062696023, 8062696440, 8062696508, 8062696581, 8062696777,
             8062696912, 8062696980, 8062697048, 8062697119, 8062697193,
             8062697333, 8062697542, 8062697677, 8062697749, 8062697821,
             8062697959, 8062698095, 8062698167, 8062698301, 8062698368,
             8062698435, 8062698504, 8062698574, 8062698636, 8062702126,
             8062713811, 8062726355, 8062730483, 8062734426, 8062745588,
             8062745873, 8062745949, 8062746087, 8062746230, 8062746381,
             8062746453, 8062746525, 8062746597, 8062746806, 8062747020,
             8062747089, 8062747164, 8062747241, 8062747391, 8062747607,
             8062747678, 8062747822, 8062748040, 8062748322, 8062748390,
             8062748462, 8062748943, 8062749093, 8062749307, 8062749602,
             8062749678, 8062750266, 8062750403, 8062750621, 8062750768,
             8062750915, 8062750983, 8062751053, 8062751263, 8062751395,
             8062751467, 8062751536, 8062751617, 8062751694, 8062751763,
             8062751902, 8062752055, 8062752126, 8062752333, 8062752404,
             8062752476, 8062752543, 8062752677, 8062752750, 8062752820,
             8062752892, 8062752962, 8062753246, 8062753321, 8062753393,
             8062753604, 8062753675, 8062753742, 8062753879, 8062754096,
             8062754451, 8062754593, 8062754668, 8062754737, 8062755317,
             8062755462, 8062755532, 8062755678, 8062755750, 8062755819,
             8062755887, 8062770364, 8062776134, 8062801438, 8062801664,
             8062801816, 8062801896, 8062802117, 8062802264, 8062802479,
             8062802622, 8062802691, 8062802768, 8062802842, 8062802988,
             8062803060, 8062803210, 8062803278, 8062803510, 8062803585,
             8062804189, 8062804260, 8062804331, 8062804399, 8062804478,
             8062804694, 8062804919, 8062805080, 8062805310, 8062805465,
             8062805612, 8062805762, 8062805833, 8062805906, 8062806124,
             8062806204, 8062806279, 8062806430, 8062806502, 8062806580,
             8062806950, 8062807019, 8062807392, 8062807625, 8062807855,
             8062808078, 8062808302, 8062808383, 8062808461, 8062808614,
             8062808755, 8062808833, 8062808905, 8062808977, 8062809191,
             8062809499, 8062809717, 8062809865, 8062810088, 8062810249,
             8062810394, 8062810697, 8062811136, 8062811286, 8062811353,
             8062871873, 8062872041, 8062872264, 8062872486, 8062872861,
             8062873020, 8062873099, 8062873402, 8062873549, 8062873624,
             8062873777, 8062873923, 8062873998, 8062874149, 8062874297,
             8062874367, 8062874442, 8062874749, 8062874824, 8062874979,
             8062875443, 8062875526, 8062875681, 8062875909, 8062876146,
             8062876301, 8062876376, 8062876446, 8062876528, 8062876680,
             8062876992, 8062877069, 8062877150, 8062877306, 8062877616,
             8062877845, 8062878001, 8062878160, 8062878243, 8062878631,
             8062878861, 8062878940, 8062879025, 8062879109, 8062879189,
             8062879335, 8062879641, 8062879719, 8062879793, 8062879870,
             8062879947, 8062880103, 8062880253, 8062880402, 8062937310]),
      'coord0': array([25, 23, 12, 13, 10, 26, 13, 11, 17,  9, 13, 19,  8, 15, 13,  9,  8,
             17, 11, 14, 16, 15, 23, 12, 19, 22, 20, 26, 24, 26, 24, 20, 18,  7,
              7, 29, 11, 13, 11,  9, 16, 11, 12, 28, 11, 25, 28, 17, 27, 24, 16,
             26, 27, 18, 10,  7, 23, 18, 26, 10, 31,  9,  2, 24, 25, 13, 12, 17,
             22,  9, 12, 19,  9, 15, 17, 29,  9, 17, 20, 22, 18, 26, 10, 23, 25,
             27, 30, 24,  6, 28, 20, 28,  7,  5, 32,  7, 19, 17,  9, 29, 29, 26,
             28, 10, 15, 30,  9, 10, 14,  7,  9, 10, 30, 12, 10,  9, 28, 25, 18,
             17,  8,  7, 30, 17, 27, 27, 23, 10, 28,  7,  9, 15, 29, 17, 15,  8,
             31,  7, 18, 17,  6, 22, 31,  8, 30, 24, 25,  5, 22,  5, 11, 10, 24,
             31, 23, 24, 13,  8, 25, 29, 20, 20,  4, 29, 15, 16, 27, 17,  9,  6,
              5, 29,  8, 23, 11, 25, 28,  6,  1,  8,  5, 16, 21, 10, 29, 27,  2,
              4, 26,  6, 25, 16,  7, 22,  8,  4, 14, 18, 32, 36,  7, 30, 13, 23,
             16, 27, 33, 16, 17,  5,  8, 15,  6, 12, 32, 17,  8, 20, 27, 32,  9,
             10, 24, 33,  5, 33,  2, 19, 23, 14, 23, 31, 20, 31,  4, 15,  2, 20,
             13,  4, 28, 21, 31,  4, 26, 28,  5,  5, 29,  7, 35, 29,  6, 16, 16,
              4, 19, 33,  4,  5,  6, 12, 12, 10, 22, 30, 33,  6, 21, 29,  4, 32,
             30,  6, 21, 18, 23, 14, 21,  6, 30,  4, 22, 25, 24, 24, 17,  3, 18,
              7,  5, 26, 16, 32, 15,  2,  2, 32, 16,  4, 21, 21, 20,  4, 15,  9,
              3, 33, 16,  3, 17,  4, 18,  8,  8,  6, 22,  7, 15, 12,  1, 12,  4,
             22,  4,  1, 16, 16, 33,  3,  0, 14,  8,  7, 17, 21, 31,  5, 33,  5,
              5, 23, 31, 33,  4,  7,  3, 19,  2,  5,  3, 15,  8, 15, 18,  5, 20,
             24, 14, 24, 18,  5,  0,  5, 12, 18,  1, 25, 13,  0, 21, 19,  5,  8,
             25,  6, 25, 20, 18,  6, 19, 11, 22,  6, 20, 19,  1,  2,  4, 18, 16,
             24,  6,  1,  3, 31,  1, 14,  0,  1, 18,  3, 41, 15,  1, 14, 25, 20,
             22,  5, 15,  6, 11, 14, 17, 15,  2,  2, 19, 12, 14, 31,  9,  3,  0,
              1, 32, 17,  3,  8,  3,  0,  2, 17, 19, 22,  0, 25,  2,  1, 23, 13,
             33,  2,  4, 19,  8,  5,  4, 21, 18, 26,  3, 31, 22,  1, 70, 28, 35,
             16, 27, 18, 25,  6,  0, 33, 18,  7, 31,  5, 22, 23,  4, 24,  8,  3,
             11, 21, 25,  2,  2,  9,  5, 24,  4, 19, 25, 32,  3,  0,  1, 26,  2,
              5, 70,  6, 18,  5, 16,  1,  7, 23, 17, 16,  1, 39, 14,  4, 13, 23,
              3,  0, 31,  8, 70, 14, 24,  3, 22, 28,  0,  2, 25, 20, 70, 23, 20,
             26, 69, 17, 12, 10, 25, 13, 25, 18, 28, 70, 69, 30,  2, 19, 69, 70,
             24, 69, 27, 11,  7,  2, 29, 69,  5, 70,  4, 22, 69, 24, 69,  1, 24,
             24,  2, 70,  0, 32,  4, 27, 26, 29, 14, 14, 70, 26,  8, 32,  9,  4,
             27,  2, 35, 70, 26, 29, 70,  3,  8,  4, 30, 70, 34, 31, 70,  0,  0,
             67, 14, 22,  2, 34, 32, 43, 70, 32, 21,  9, 27, 67, 69, 22, 12, 70,
             10, 26, 12, 10, 69, 26, 69, 68, 68, 30, 31, 28,  2, 31, 23, 33, 27,
             32, 68,  9, 67,  6, 33, 35,  7, 27,  1,  3, 31, 11, 21, 16,  2]),
      'coord1': array([60, 60, 64, 62, 64,  4, 64, 63, 66, 69, 65, 60,  2, 68, 63,  0, 63,
             59, 64, 64, 69,  5,  5, 66,  1, 58,  1, 69,  0,  0, 68, 65, 59,  4,
             62, 69, 62, 65, 63, 61, 70, 60, 66,  2, 62,  0, 67, 59,  2, 69, 59,
             68, 64, 60, 65, 65, 61, 59, 61,  0, 69, 64,  7, 61,  0, 60, 61, 67,
             60,  3, 65, 59, 60, 68, 67,  3,  0, 68, 58, 60, 65, 70,  2, 68, 60,
             69, 57, 67, 61, 66, 64,  0, 60, 70,  0, 61, 60, 64, 60,  4, 68, 58,
             63, 63, 68,  0, 62, 62, 62, 61, 61, 61,  4, 59,  1, 63, 65,  0, 64,
             69, 64,  0, 70, 58, 58, 68, 60, 62, 68, 61, 65, 42, 68, 63, 60,  0,
             67, 69,  0, 64, 60, 66,  0, 60,  2, 61, 63, 61, 59, 62, 54, 48, 62,
             69, 62, 66, 63, 60, 66, 62, 58, 61, 70,  4, 63, 64,  1, 62, 62, 64,
             61, 59,  0, 32, 62, 63, 66, 69,  6, 63, 61, 68, 61, 61, 59, 62,  0,
             62, 60, 61, 66, 64, 63, 64, 47, 64, 58, 64, 57, 56, 60, 58, 52, 61,
             67,  1, 67, 65, 61,  5, 66, 59, 63, 58, 59, 58, 62, 56, 58, 68, 62,
             58, 58, 64, 62, 65, 65, 66, 54, 48, 57, 64, 62, 68, 62, 46, 64, 62,
             44, 63, 64, 34, 70, 64, 57, 54, 58,  4, 58, 63, 61, 70, 64, 65, 63,
             60, 35, 69, 64, 62, 66, 54, 59, 59, 63, 66, 66, 61, 55, 59, 62, 70,
             62, 60, 34, 56, 63, 63, 62, 59, 60, 69, 63, 66, 34, 61, 56, 60, 55,
              1, 57, 53, 41, 63, 52, 62, 62, 69, 62, 60, 41, 35, 35, 69, 46, 59,
             66, 64, 43, 66, 58,  2, 62, 63, 50,  3, 54, 53, 43, 43, 64, 53, 60,
             54, 61, 64, 40, 43, 66, 59, 65, 58,  0, 58, 61, 63, 69, 58, 63, 58,
             65, 61, 68, 65, 62, 55, 69, 57, 62, 62, 63, 57, 65, 42, 40, 55, 35,
             54, 42, 53, 53, 58, 64, 57, 54, 49, 64, 45, 58, 67, 42, 41, 58, 50,
             38, 55, 34, 39, 53, 54, 50, 43, 36, 56, 43, 42, 63, 60, 60, 42, 38,
             40, 65, 68, 57, 59, 67, 45, 65,  1, 55, 67, 54, 52, 63, 52, 34, 43,
             35, 60, 49, 59, 59, 57, 41, 38, 60, 66, 38, 56, 44, 61, 56, 58,  5,
             66, 61, 40, 64, 48, 59,  5, 59, 51, 56, 52, 65, 45, 62, 61, 53, 41,
             64, 61, 65, 55, 53, 57, 56, 54, 53, 43,  4, 61, 51, 59, 66, 51, 55,
             40, 40, 52, 44, 51,  2, 58, 53, 53, 46, 58, 36, 43, 61, 44, 44, 59,
             42, 53, 50, 56, 66, 49, 61, 50, 59, 48, 34, 52, 57,  1, 62, 42, 67,
             54, 63, 51, 53, 63, 46, 63, 45, 52, 39, 41, 58, 52, 56, 63, 41, 42,
             56, 62, 50, 44, 65, 56, 41, 56, 49, 50,  0, 64, 39, 40, 68, 48, 50,
             51,  3, 53, 44, 48, 42, 50, 46, 50, 42, 61, 67, 42,  1, 53,  2, 61,
             45, 63, 36, 51, 45, 66, 54, 66, 52, 61, 49, 49, 62, 40,  8, 57, 37,
             42, 66, 60, 60, 49, 48, 37, 45, 39, 44, 55, 62, 37, 43, 55, 43, 66,
             47,  6, 40, 55, 35, 50, 61, 64, 43, 67, 52, 69, 43, 32, 58,  4, 54,
             65, 56, 50, 49, 54, 42, 55,  4, 48, 39, 52, 39, 69,  2, 49, 46, 58,
             42, 33, 51, 41, 58, 48, 57, 66, 60, 51, 40, 38, 69, 47, 56, 44, 49,
             47, 63, 50, 64, 49, 45, 50, 42, 39,  2, 54, 41, 53, 47, 49,  1]),
      'ravel_coord': array([1835, 1693,  916,  985,  774, 1850,  987,  844, 1273,  708,  988,
             1409,  570, 1133,  986,  639,  631, 1266,  845, 1058, 1205, 1070,
             1638,  918, 1350, 1620, 1421, 1915, 1704, 1846, 1772, 1485, 1337,
              501,  559, 2128,  843,  988,  844,  700, 1206,  841,  918, 1990,
              843, 1775, 2055, 1266, 1919, 1773, 1195, 1914, 1981, 1338,  775,
              562, 1694, 1337, 1907,  710, 2270,  703,  149, 1765, 1775,  983,
              913, 1274, 1622,  642,  917, 1408,  699, 1133, 1274, 2062,  639,
             1275, 1478, 1622, 1343, 1916,  712, 1701, 1835, 1986, 2187, 1771,
              487, 2054, 1484, 1988,  557,  425, 2272,  558, 1409, 1271,  699,
             2063, 2127, 1904, 2051,  773, 1133, 2130,  701,  772, 1056,  558,
              700,  771, 2134,  911,  711,  702, 2053, 1775, 1342, 1276,  632,
              497, 2200, 1265, 1975, 1985, 1693,  772, 2056,  558,  704, 1107,
             2127, 1270, 1125,  568, 2268,  566, 1278, 1271,  486, 1628, 2201,
              628, 2132, 1765, 1838,  416, 1621,  417,  835,  758, 1766, 2270,
             1695, 1770,  986,  628, 1841, 2121, 1478, 1481,  354, 2063, 1128,
             1200, 1918, 1269,  701,  490,  416, 2118,  568, 1665,  843, 1838,
             2054,  495,   77,  631,  416, 1204, 1552,  771, 2118, 1979,  142,
              346, 1906,  487, 1841, 1200,  560, 1626,  615,  348, 1052, 1342,
             2329, 2612,  557, 2188,  975, 1694, 1203, 1918, 2410, 1201, 1268,
              360,  634, 1124,  489,  910, 2331, 1265,  630, 1476, 1975, 2340,
              701,  768, 1762, 2407,  417, 2408,  207, 1415, 1687, 1042, 1690,
             2265, 1482, 2269,  346, 1111,  206, 1482,  967,  347, 2052, 1525,
             2271,  348, 1903, 2042,  413,  359, 2117,  560, 2546, 2129,  490,
             1201, 1199,  344, 1384, 2412,  348,  417,  492,  906,  911,  769,
             1625, 2196, 2409,  487, 1546, 2118,  346, 2342, 2192,  486, 1525,
             1334, 1696, 1057, 1553,  485, 2190,  353, 1625, 1841, 1738, 1765,
             1263,  273, 1333,  498,  412, 1899, 1177, 2335, 1117,  204,  204,
             2341, 1198,  344, 1532, 1526, 1455,  353, 1111,  698,  279, 2407,
             1179,  279, 1265,  286, 1340,  631,  618,  429, 1616,  550, 1108,
              895,  135,  905,  344, 1616,  345,  135, 1176, 1179, 2409,  272,
               65, 1052,  568,  555, 1268, 1554, 2270,  413, 2406,  413,  420,
             1694, 2269, 2408,  346,  552,  282, 1406,  204,  417,  276, 1122,
              633, 1107, 1318,  410, 1455, 1758, 1036, 1757, 1331,  413,   64,
              412,  906, 1327,  135, 1820,  981,   67, 1533, 1390,  413,  618,
             1813,  481, 1809, 1459, 1331,  480, 1399,  824, 1598,  482, 1463,
             1391,  134,  202,  344, 1320, 1174, 1744,  491,  139,  270, 2260,
              138, 1039,   65,   72, 1333,  280, 2965, 1117,  134, 1046, 1809,
             1463, 1597,  415, 1114,  485,  840, 1051, 1248, 1103,  202,  208,
             1387,  908, 1038, 2262,  695,  271,    5,  137, 2333, 1247,  277,
              616,  272,    5,  201, 1258, 1405, 1614,   65, 1820,  204,  132,
             1686,  964, 2407,  203,  349, 1404,  621,  412,  340, 1545, 1331,
             1889,  217, 2262, 1613,  130, 5036, 2039, 2540, 1176, 1957, 1330,
             1819,  477,    2, 2401, 1331,  550, 2247,  413, 1598, 1676,  345,
             1748,  612,  272,  823, 1544, 1825,  198,  208,  688,  416, 1754,
              343, 1397, 1809, 2324,  270,    1,  133, 1888,  209,  409, 5033,
              477, 1331,  418, 1182,  134,  542, 1685, 1246, 1177,  129, 2821,
             1050,  347,  964, 1675,  269,   62, 2251,  612, 5035, 1050, 1745,
              269, 1611, 2038,    0,  206, 1814, 1460, 5038, 1681, 1470, 1897,
             4902, 1260,  896,  758, 1817,  973, 1821, 1328, 2030, 5031, 4966,
             2172,  143, 1402, 4901, 5031, 1749, 4962, 1953,  832,  542,  208,
             2113, 4965,  407, 5031,  333, 1611, 4961, 1744, 4907,  128, 1741,
             1746,  208, 5030,   60, 2321,  332, 1954, 1891, 2098, 1038, 1049,
             5032, 1883,  611, 2327,  682,  350, 1964,  148, 2525, 5025, 1881,
             2109, 5031,  277,  611,  351, 2182, 5039, 2457, 2233, 5028,    4,
               54, 4822, 1050, 1612,  191, 2468, 2314, 3108, 4974, 2320, 1530,
              691, 1956, 4826, 4901, 1611,  898, 5028,  752, 1879,  903,  751,
             4957, 1894, 4956, 4894, 4888, 2181, 2241, 2026,  211, 2248, 1689,
             2387, 1966, 2319, 4891,  689, 4821,  475, 2388, 2535,  539, 1956,
               73,  267, 2242,  834, 1538, 1185,  143]),
      'cluster_ind': array([4949, 4508, 3223, 2603, 2639, 3279, 2525, 2913, 3490, 2664, 3373,
             4433, 3927, 4625, 4633, 4707, 4895, 2538, 4055, 4935, 1594, 4986,
             3606, 2560, 4507, 2448, 3208, 1563, 3636, 3642, 4105, 4180, 4062,
             3217, 2786, 4624, 5028, 3373, 2913, 5005, 2903, 4521, 2560, 1757,
             5028, 1616, 3171, 2538, 1130, 3726, 4298, 4123, 2999, 2701, 4608,
             3683, 4866, 4062, 4605, 4095, 2957, 2623, 2691, 3566, 1616, 3008,
             4188, 4855, 3459, 4072, 4511, 4606, 4603, 4625, 4855, 4000, 4707,
             4460, 4534, 3459, 2588, 3232, 2919, 2562, 4949, 3506, 4563, 3200,
             4211, 2319, 3453, 1404, 3353, 3447, 3949, 4819, 4433, 4301, 4603,
             1369, 2942, 3204, 2548, 4613, 4625, 1381, 4661, 4891, 3297, 4819,
             5005, 2749, 1393, 2652, 3967, 3419, 1273, 1616, 3357, 3255, 2609,
             4879, 3741, 3801, 3215, 3124, 4508, 4891, 1278, 4819, 3503, 4981,
             2942, 4543, 4589, 4739, 4037, 4039, 4907, 4301, 2855, 2362, 4988,
             5027, 1567, 3566, 2868, 3900, 4842, 2873, 3369, 4122, 2340, 2957,
             1439, 4252, 4633, 5027, 4268,  732, 4534, 2229, 2839, 1369, 2526,
             1428, 3397, 4244, 4661, 3145, 3900, 4216, 4739, 3096, 5028, 2868,
             2319, 3575, 2590, 4895, 3900, 4665, 4841, 2749, 4216, 3390, 3753,
             3094, 4718, 4211, 4268, 1428, 3327, 4888, 3930, 1475, 3773, 3357,
             1538,  851, 3353, 4780, 3612, 4866, 4889, 3397, 2441, 4503, 1970,
             4999, 2967, 4768, 4051, 3925, 4320, 3801, 3645, 4638, 3215, 4576,
             4661, 3214, 2497, 4361, 2873, 1591, 4655, 2754, 1848, 4089, 2866,
             2469, 4666, 3977, 3094, 3770, 4251, 4666, 3284, 3393, 3831, 4910,
             3355, 1475, 4317, 3946, 3053, 2631, 3584, 3327, 1489, 3245, 3145,
             4503, 2662, 3187, 1400, 1580, 1475, 2873, 3194, 3703, 2652, 3709,
             4796, 1281, 3509, 4211, 3136, 4216, 3094, 4650, 3256, 2855, 4910,
             2243, 3812, 1295, 4597, 4395, 4489, 3003, 4796, 4268, 4868, 3566,
             4115, 2865, 2920, 3191, 3947, 2669, 4886, 3356, 3915, 3337, 3337,
             3347, 2642, 3187, 4899, 1586, 2927, 3003, 3770, 2961, 3583, 4361,
             4939, 3583, 3801, 2555, 3712, 4895, 3303, 3595, 3088, 2829, 4443,
             4722, 3043, 3476, 3187, 3088, 2863, 3043, 1737, 4939, 3509, 3987,
             3399, 3773, 4739, 4509, 1970, 4393, 2957, 3053, 3708, 3053, 2615,
             4866, 3977, 1591, 3094, 3562, 4391, 3430, 3337, 2873, 3032, 3440,
             4031, 4981, 2869, 3001, 2927, 1509, 4954, 3457, 2990, 3053, 3797,
             3947, 3703, 4574, 3043, 3980, 3563, 3132, 2897, 2960, 3053, 3303,
             2019, 3059, 1626, 2515, 2990, 4385, 4875, 4901, 4679, 3027, 3504,
             4261, 2617, 4353, 3187, 2752, 2513, 4498, 4329, 2876, 3427, 3116,
             2741, 4800, 3399, 2837, 2920, 2805, 3500, 3915, 2617, 3897, 1626,
             3504, 4334, 4763, 3323, 4395, 2303, 4581, 3724, 4828, 4353, 4167,
             2499, 3350, 4758, 3505, 3783, 2265, 3422, 3919, 3502, 4856, 3681,
             3224, 3987, 3422, 3629, 4673, 2119, 2934, 3399, 3980, 3337, 3434,
             4151, 5010, 4361, 2966, 3077, 2936, 2593, 3947, 4579, 3122, 2990,
             2236, 4767, 3505, 2314, 2558,    3, 4376, 3449, 1737, 2009, 4277,
             3396, 4497, 4647, 3707, 2990, 2829, 2806, 3053, 4679, 1994, 2863,
             4861, 2563, 3987, 3994, 3828, 2984, 2731, 4167, 3711, 3900, 2974,
             5023, 4773, 1626, 4074, 3427, 4885, 3013, 1587, 3123, 2547,   25,
             4497, 2990, 3943, 3495, 2617, 4514, 3336, 1275, 4886, 2755, 2059,
             4932, 3393, 5010, 3034, 3335, 3093, 2397, 2563,   12, 4932, 4267,
             3335, 5001, 3046, 4479, 4251, 3330, 4462,    2, 4848, 2464, 3404,
              340, 4629, 4346, 4122, 4685, 3706, 4686, 4715, 4575,    7,   55,
             4646, 3567, 4778,  170,    7, 4736,  118, 2736, 3037, 4514, 4167,
             3041,  171, 4535,    7, 5007, 5001,   39, 4498,  302, 2796, 4117,
             2646, 4167,    6, 3975, 4255, 2624, 1466, 1366, 4316, 4758, 4118,
                4, 3310, 4071, 4716, 2814, 4323, 4884, 4129, 2818,    9, 3394,
             2827,    7, 3681, 4071, 4063, 1611,    1, 4416, 2824,   10, 2944,
             3961,  227, 4932, 1805, 4941, 1506, 1905, 1496,  279, 2126, 3130,
             3017, 1698,  350,  170, 5001, 4623,   10, 3680, 1846, 2658, 3186,
              142, 4428,   79,  229,  460, 3878, 2478, 4137, 3779, 3573, 4411,
             2994, 3654, 2082,  346, 3138,  111, 4013, 4006, 2479, 4772, 1698,
             3409, 3518, 1313, 2616, 4776, 1771, 3567]),
      'cell_ravel_ind': array([1835, 1693,  916,  985,  774, 1850,  987,  844, 1273,  708,  988,
             1409,  570, 1133,  986,  639,  631, 1266,  845, 1058, 1205, 1070,
             1638,  918, 1350, 1620, 1421, 1915, 1704, 1846, 1772, 1485, 1337,
              501,  559, 2128,  843,  988,  844,  700, 1206,  841,  918, 1990,
              843, 1775, 2055, 1266, 1919, 1773, 1195, 1914, 1981, 1338,  775,
              562, 1694, 1337, 1907,  710, 2270,  703,  149, 1765, 1775,  983,
              913, 1274, 1622,  642,  917, 1408,  699, 1133, 1274, 2062,  639,
             1275, 1478, 1622, 1343, 1916,  712, 1701, 1835, 1986, 2187, 1771,
              487, 2054, 1484, 1988,  557,  425, 2272,  558, 1409, 1271,  699,
             2063, 2127, 1904, 2051,  773, 1133, 2130,  701,  772, 1056,  558,
              700,  771, 2134,  911,  711,  702, 2053, 1775, 1342, 1276,  632,
              497, 2200, 1265, 1975, 1985, 1693,  772, 2056,  558,  704, 1107,
             2127, 1270, 1125,  568, 2268,  566, 1278, 1271,  486, 1628, 2201,
              628, 2132, 1765, 1838,  416, 1621,  417,  835,  758, 1766, 2270,
             1695, 1770,  986,  628, 1841, 2121, 1478, 1481,  354, 2063, 1128,
             1200, 1918, 1269,  701,  490,  416, 2118,  568, 1665,  843, 1838,
             2054,  495,   77,  631,  416, 1204, 1552,  771, 2118, 1979,  142,
              346, 1906,  487, 1841, 1200,  560, 1626,  615,  348, 1052, 1342,
             2329, 2612,  557, 2188,  975, 1694, 1203, 1918, 2410, 1201, 1268,
              360,  634, 1124,  489,  910, 2331, 1265,  630, 1476, 1975, 2340,
              701,  768, 1762, 2407,  417, 2408,  207, 1415, 1687, 1042, 1690,
             2265, 1482, 2269,  346, 1111,  206, 1482,  967,  347, 2052, 1525,
             2271,  348, 1903, 2042,  413,  359, 2117,  560, 2546, 2129,  490,
             1201, 1199,  344, 1384, 2412,  348,  417,  492,  906,  911,  769,
             1625, 2196, 2409,  487, 1546, 2118,  346, 2342, 2192,  486, 1525,
             1334, 1696, 1057, 1553,  485, 2190,  353, 1625, 1841, 1738, 1765,
             1263,  273, 1333,  498,  412, 1899, 1177, 2335, 1117,  204,  204,
             2341, 1198,  344, 1532, 1526, 1455,  353, 1111,  698,  279, 2407,
             1179,  279, 1265,  286, 1340,  631,  618,  429, 1616,  550, 1108,
              895,  135,  905,  344, 1616,  345,  135, 1176, 1179, 2409,  272,
               65, 1052,  568,  555, 1268, 1554, 2270,  413, 2406,  413,  420,
             1694, 2269, 2408,  346,  552,  282, 1406,  204,  417,  276, 1122,
              633, 1107, 1318,  410, 1455, 1758, 1036, 1757, 1331,  413,   64,
              412,  906, 1327,  135, 1820,  981,   67, 1533, 1390,  413,  618,
             1813,  481, 1809, 1459, 1331,  480, 1399,  824, 1598,  482, 1463,
             1391,  134,  202,  344, 1320, 1174, 1744,  491,  139,  270, 2260,
              138, 1039,   65,   72, 1333,  280, 2965, 1117,  134, 1046, 1809,
             1463, 1597,  415, 1114,  485,  840, 1051, 1248, 1103,  202,  208,
             1387,  908, 1038, 2262,  695,  271,    5,  137, 2333, 1247,  277,
              616,  272,    5,  201, 1258, 1405, 1614,   65, 1820,  204,  132,
             1686,  964, 2407,  203,  349, 1404,  621,  412,  340, 1545, 1331,
             1889,  217, 2262, 1613,  130, 5036, 2039, 2540, 1176, 1957, 1330,
             1819,  477,    2, 2401, 1331,  550, 2247,  413, 1598, 1676,  345,
             1748,  612,  272,  823, 1544, 1825,  198,  208,  688,  416, 1754,
              343, 1397, 1809, 2324,  270,    1,  133, 1888,  209,  409, 5033,
              477, 1331,  418, 1182,  134,  542, 1685, 1246, 1177,  129, 2821,
             1050,  347,  964, 1675,  269,   62, 2251,  612, 5035, 1050, 1745,
              269, 1611, 2038,    0,  206, 1814, 1460, 5038, 1681, 1470, 1897,
             4902, 1260,  896,  758, 1817,  973, 1821, 1328, 2030, 5031, 4966,
             2172,  143, 1402, 4901, 5031, 1749, 4962, 1953,  832,  542,  208,
             2113, 4965,  407, 5031,  333, 1611, 4961, 1744, 4907,  128, 1741,
             1746,  208, 5030,   60, 2321,  332, 1954, 1891, 2098, 1038, 1049,
             5032, 1883,  611, 2327,  682,  350, 1964,  148, 2525, 5025, 1881,
             2109, 5031,  277,  611,  351, 2182, 5039, 2457, 2233, 5028,    4,
               54, 4822, 1050, 1612,  191, 2468, 2314, 3108, 4974, 2320, 1530,
              691, 1956, 4826, 4901, 1611,  898, 5028,  752, 1879,  903,  751,
             4957, 1894, 4956, 4894, 4888, 2181, 2241, 2026,  211, 2248, 1689,
             2387, 1966, 2319, 4891,  689, 4821,  475, 2388, 2535,  539, 1956,
               73,  267, 2242,  834, 1538, 1185,  143])},
     'uncovered_cluster_file': set()}



.. code:: ipython3

    bright_nz_hist, zbin = get_cont_hist(
        bright_data["photometry"]["redshift"], np.linspace(0, 3, 101)
    )
    # bright_som_nz_hist = np.squeeze(bright_fid_ens.pdf(zbin))
    bright_som_nz_hist = np.squeeze(bright_fid_ens["single_NZ"].pdf(zbin))

.. code:: ipython3

    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.set_xlabel("redshift", fontsize=15)
    ax.set_ylabel("N(z)", fontsize=15)
    ax.plot(zbin, bright_nz_hist, label="True N(z), bright")
    ax.plot(zbin, bright_som_nz_hist, label="SOM N(z), bright")
    plt.legend()




.. parsed-literal::

    <matplotlib.legend.Legend at 0x397909160>




.. image:: SomocluSOM_files/SomocluSOM_39_1.png


Looks better, we’ve eliminated the secondary peak. Now, SOMs are a bit
touchy to train, and are highly dependent on the dataset used to train
them. This demo used a relatively small dataset (~150,000 DC2 galaxies
from one healpix pixel) to train the SOM, and even smaller photometric
and spectroscopic datasets of 10,000 and 20,000 galaxies. We should
expect slightly better results with more data, at least in cells where
the spectroscopic data is representative.

However, there is a caveat that SOMs are not guaranteed to converge, and
are very sensitive to both the input data and tunable parameters of the
model. So, users should do some verification tests before trusting the
SOM is going to give accurate results.

Finally, let’s load up our bootstrap ensembles and overplot N(z) of
bootstrap samples:

.. code:: ipython3

    # boot_ens = qp.read("BRIGHT_SOMoclu_ensemble.hdf5")
    boot_ens = bright_fid_ens["output"]

.. code:: ipython3

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    ax.set_xlim((0, 1))
    ax.set_xlabel("redshift", fontsize=20)
    ax.set_ylabel("N(z)", fontsize=20)
    
    ax.plot(zbin, bright_nz_hist, lw=2, label="True N(z)", color="C1", zorder=1)
    ax.plot(zbin, bright_som_nz_hist, lw=2, label="SOM mean N(z)", color="k", zorder=2)
    
    for i in range(boot_ens.npdf):
        # ax = plt.subplot(2,3,i+1)
        pdf = np.squeeze(boot_ens[i].pdf(zbin))
        if i == 0:
            ax.plot(
                zbin, pdf, color="C2", zorder=0, lw=2, alpha=0.5, label="SOM N(z) samples"
            )
        else:
            ax.plot(zbin, pdf, color="C2", zorder=0, lw=2, alpha=0.5)
        # boot_ens[i].plot_native(axes=ax, label=f'SOM bootstrap {i}')
    plt.legend(fontsize=20)
    plt.xlim(0, 1.5)
    
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)




.. parsed-literal::

    (array([-1.,  0.,  1.,  2.,  3.,  4.,  5.,  6.,  7.]),
     [Text(0, -1.0, '−1'),
      Text(0, 0.0, '0'),
      Text(0, 1.0, '1'),
      Text(0, 2.0, '2'),
      Text(0, 3.0, '3'),
      Text(0, 4.0, '4'),
      Text(0, 5.0, '5'),
      Text(0, 6.0, '6'),
      Text(0, 7.0, '7')])




.. image:: SomocluSOM_files/SomocluSOM_43_1.png


Quantitative metrics
--------------------

Let’s look at how we’ve done at estimating the mean redshift and “width”
(via standard deviation) of our tomographic bin compared to the true
redshift and “width” for both our “full” sample and “bright” i<23.5
samples. We will plot the mean and std dev for the full and bright
distributions compared to the true mean and width, and show the Gaussian
uncertainty approximation given the scatter in the bootstraps for the
mean:

.. code:: ipython3

    # full_ens = qp.read("SOM_ensemble.hdf5")
    full_ens = output_dict["output"]
    full_means = full_ens.mean().flatten()
    full_stds = full_ens.std().flatten()
    true_full_mean = np.mean(test_data["photometry"]["redshift"])
    true_full_std = np.std(test_data["photometry"]["redshift"])
    # mean and width of bootstraps
    full_mu = np.mean(full_means)
    full_sig = np.std(full_means)
    full_norm = norm(loc=full_mu, scale=full_sig)
    grid = np.linspace(0, 0.7, 301)
    full_uncert = full_norm.pdf(grid) * 2.51 * full_sig

Let’s check the accuracy and precision of mean readshift:

.. code:: ipython3

    print(
        "The mean redshift of the SOM ensemble is: "
        + str(round(np.mean(full_means), 4))
        + "+-"
        + str(round(np.std(full_means), 4))
    )
    print("The mean redshift of the real data is: " + str(round(true_full_mean, 4)))
    print(
        "The bias of mean redshift is:"
        + str(round(np.mean(full_means) - true_full_mean, 4))
        + "+-"
        + str(round(np.std(full_means), 4))
    )


.. parsed-literal::

    The mean redshift of the SOM ensemble is: 0.3367+-0.0051
    The mean redshift of the real data is: 0.3547
    The bias of mean redshift is:-0.018+-0.0051


.. code:: ipython3

    bright_means = boot_ens.mean().flatten()
    bright_stds = boot_ens.std().flatten()
    true_bright_mean = np.mean(bright_data["photometry"]["redshift"])
    true_bright_std = np.std(bright_data["photometry"]["redshift"])
    bright_uncert = np.std(bright_means)
    # mean and width of bootstraps
    bright_mu = np.mean(bright_means)
    bright_sig = np.std(bright_means)
    bright_norm = norm(loc=bright_mu, scale=bright_sig)
    bright_uncert = bright_norm.pdf(grid) * 2.51 * bright_sig

.. code:: ipython3

    print(
        "The mean redshift of the SOM ensemble is: "
        + str(round(np.mean(bright_means), 4))
        + "+-"
        + str(round(np.std(bright_means), 4))
    )
    print("The mean redshift of the real data is: " + str(round(true_bright_mean, 4)))
    print(
        "The bias of mean redshift is:"
        + str(round(np.mean(bright_means) - true_bright_mean, 4))
        + "+-"
        + str(round(np.std(bright_means), 4))
    )


.. parsed-literal::

    The mean redshift of the SOM ensemble is: 0.3356+-0.0032
    The mean redshift of the real data is: 0.3493
    The bias of mean redshift is:-0.0137+-0.0032


.. code:: ipython3

    plt.figure(figsize=(12, 18))
    ax0 = plt.subplot(2, 1, 1)
    ax0.set_xlim(0.0, 0.7)
    ax0.axvline(true_full_mean, color="r", lw=3, label="true mean full sample")
    ax0.vlines(
        full_means, ymin=0, ymax=1, color="r", ls="--", lw=1, label="bootstrap means"
    )
    ax0.axvline(true_full_std, color="b", lw=3, label="true std full sample")
    ax0.vlines(full_stds, ymin=0, ymax=1, lw=1, color="b", ls="--", label="bootstrap stds")
    ax0.plot(grid, full_uncert, c="k", label="full mean uncertainty")
    ax0.legend(loc="upper right", fontsize=12)
    ax0.set_xlabel("redshift", fontsize=12)
    ax0.set_title("mean and std for full sample", fontsize=12)
    
    ax1 = plt.subplot(2, 1, 2)
    ax1.set_xlim(0.0, 0.7)
    ax1.axvline(true_bright_mean, color="r", lw=3, label="true mean bright sample")
    ax1.vlines(
        bright_means, ymin=0, ymax=1, color="r", ls="--", lw=1, label="bootstrap means"
    )
    ax1.axvline(true_bright_std, color="b", lw=3, label="true std bright sample")
    ax1.plot(grid, bright_uncert, c="k", label="bright mean uncertainty")
    ax1.vlines(
        bright_stds, ymin=0, ymax=1, ls="--", lw=1, color="b", label="bootstrap stds"
    )
    ax1.legend(loc="upper right", fontsize=12)
    ax1.set_xlabel("redshift", fontsize=12)
    ax1.set_title("mean and std for bright sample", fontsize=12)




.. parsed-literal::

    Text(0.5, 1.0, 'mean and std for bright sample')




.. image:: SomocluSOM_files/SomocluSOM_50_1.png


For both cases, the mean redshifts seem to be pretty precise and
accurate (bright sample seems more precise). For the full sample, the
SOM N(z) are slightly wider, while for the bright sample the widths are
also fairly accurate. For both cases, the errors in mean redshift are at
levels of ~0.005, close to the tolerance for cosmological analysis.
However, we have not consider the photometric error in magnitudes and
colors, as well as additional color selections. Our sample is also
limited. This demo only serves as a preliminary implementation of SOM in
RAIL.

.. code:: ipython3

    clgg = {}
    for i in range(5):
        clgg["tomo_bin" + str(i + 1)] = np.random.random(100)
    
    for i in range(5):
        plt.plot(
            np.arange(100), clgg["tomo_bin" + str(i + 1)], label="tomo_bin" + str(i + 1)
        )
    plt.legend()




.. parsed-literal::

    <matplotlib.legend.Legend at 0x397b33e00>




.. image:: SomocluSOM_files/SomocluSOM_52_1.png


Clean up downloaded files
-------------------------

.. code:: ipython3

    training_file.unlink()
