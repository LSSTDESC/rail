Estimating photometric redshifts with RAIL stages and comparing results for different parameters
================================================================================================

**Authors:** Jennifer Scora, Tai Withers, Mubdi Rahman

**Last run successfully:** Feb 9, 2026

This notebook shows how to run through the various `stages of
RAIL <https://rail-hub.readthedocs.io/en/latest/source/rail_stages/what_are_rail_stages.html>`__
(creation, estimation, evaluation) in order to create a simulated
dataset of galaxy magnitudes and redshifts, use the magnitudes to
estimate photometric redshifts, and then compare the resulting estimated
photometric redshifts to the *true* redshifts. We will be using the
`K-Nearest Neighbour
algorithm <https://rail-hub.readthedocs.io/en/latest/source/rail_stages/estimation.html#k-nearest-neighbor>`__
(KNN) to estimate redshifts, and testing out how the limits on the
number of nearest neighbours affect the resulting esimated redshift
distributions.

To do this, we loop over the estimation and evaluation stages while
varying these parameters to test their effect. We will also then be
exploring how we can parallelize this loop within the notebook to speed
things up a little. However, if you are running on very large datasets,
we recommend running in pipeline mode instead (see instructions
`here <https://rail-hub.readthedocs.io/en/latest/source/user_guide/pipeline_usage.html>`__),
as it is not possible to loop over large files with the interactive mode
of RAIL.

Here are the steps that we’re going to cover in this notebook:

1. Creating a realistic data set of galaxy magnitudes and true redshifts
2. Estimating the photometric redshifts
3. Summarizing the redshift distributions
4. Evaluating the photometric redshifts against the *true* values
5. Repeating steps 2-4 with a parallelized loop

Before we get started, here’s a quick introduction to some of the
features of RAIL interactive mode. The only RAIL package you need to
import is the ``rail.interactive`` package. This contains all of the
interactive functions for all of the RAIL algorithms. You may need to
import supporting functions that are not part of a stage separately. To
get a sense of what functions/stages are available and for some more
detailed instructions, see `the RAIL
documentation <https://rail-hub.readthedocs.io/en/latest/source/user_guide/interactive_usage.html>`__.

.. code:: ipython3

    # import the packages we'll need
    import rail.interactive as ri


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


To get the docstrings for a function, including what parameters it needs
and what it returns, you can just put a question mark after the function
call or use the ``help()`` function, as you would with any python
function.

.. code:: ipython3

    ri.creation.engines.flowEngine.flow_modeler?

1. Creating a realistic data set of galaxy magnitudes and true redshifts
------------------------------------------------------------------------

First we want to create the data sets of galaxy magnitudes that we will
use to estimate photometric redshifts. We will use the `PZflow
algorithm <https://rail-hub.readthedocs.io/en/latest/source/rail_stages/creation.html#pzflow-engine>`__,
which is a machine-learning algorithm, to generate our model. Then we
pull two data sets from the model, a calibration dataset and a target
dataset. The calibration data set will be used to calibrate our models,
and the target data is what we’ll get photo-z estimates for. We’ll then
degrade these datasets so that they better resemble real data from the
Rubin telescope.

.. code:: ipython3

    # importing some supplementary packages and functions
    import numpy as np
    from pzflow.examples import get_galaxy_data
    
    # plotting imports
    import matplotlib.pyplot as plt
    
    %matplotlib inline

Here we first need to set up some column name dictionaries, as the
expected column names vary between some of the codes. In order to handle
this, we can pass in dictionaries of expected column names and the
column name that exists in the input data (``band_dict`` and
``rename_dict`` below). In this notebook, we are using bands ugrizy, and
each band will have a name ‘mag_u_lsst’, for example, with the error
column name being ‘mag_err_u_lsst’.

The initial data we pull from our model won’t have any associated
errors. Those will be created when we degrade the datasets, but the
error columns will need to be renamed with the ``rename_dict`` later on.

.. code:: ipython3

    bands = ["u", "g", "r", "i", "z", "y"]
    band_dict = {band: f"mag_{band}_lsst" for band in bands}
    rename_dict = {f"mag_{band}_lsst_err": f"mag_err_{band}_lsst" for band in bands}

In order to generate the model with PZflow, we need to grab some sample
data to base the model off of. This sample data is only used to create
the model, and is seperate from the training and test data we’ll get
from the model later. We’ll rename the band columns in this data table
to match our desired band names as discussed above, using ``band_dict``.
We can check that our columns have been renamed appropriately by
printing out the first few lines of the table:

.. code:: ipython3

    catalog = get_galaxy_data().rename(band_dict, axis=1)
    # let's take a look at the columns
    catalog.head()




.. raw:: html

    <div>
    <style scoped>
        .dataframe tbody tr th:only-of-type {
            vertical-align: middle;
        }
    
        .dataframe tbody tr th {
            vertical-align: top;
        }
    
        .dataframe thead th {
            text-align: right;
        }
    </style>
    <table border="1" class="dataframe">
      <thead>
        <tr style="text-align: right;">
          <th></th>
          <th>redshift</th>
          <th>mag_u_lsst</th>
          <th>mag_g_lsst</th>
          <th>mag_r_lsst</th>
          <th>mag_i_lsst</th>
          <th>mag_z_lsst</th>
          <th>mag_y_lsst</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th>0</th>
          <td>0.287087</td>
          <td>26.759261</td>
          <td>25.901778</td>
          <td>25.187710</td>
          <td>24.932318</td>
          <td>24.736903</td>
          <td>24.671623</td>
        </tr>
        <tr>
          <th>1</th>
          <td>0.293313</td>
          <td>27.428358</td>
          <td>26.679299</td>
          <td>25.977161</td>
          <td>25.700094</td>
          <td>25.522763</td>
          <td>25.417632</td>
        </tr>
        <tr>
          <th>2</th>
          <td>1.497276</td>
          <td>27.294001</td>
          <td>26.068798</td>
          <td>25.450055</td>
          <td>24.460507</td>
          <td>23.887221</td>
          <td>23.206112</td>
        </tr>
        <tr>
          <th>3</th>
          <td>0.283310</td>
          <td>28.154075</td>
          <td>26.283166</td>
          <td>24.599570</td>
          <td>23.723491</td>
          <td>23.214108</td>
          <td>22.860012</td>
        </tr>
        <tr>
          <th>4</th>
          <td>1.545183</td>
          <td>29.276065</td>
          <td>27.878301</td>
          <td>27.333528</td>
          <td>26.543374</td>
          <td>26.061941</td>
          <td>25.383056</td>
        </tr>
      </tbody>
    </table>
    </div>



Looks like the column names are the way we want them!

Calibrate and sample the model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Now we need to use the galaxy data we retrieved to calibrate the model
that we’ll use to create our input galaxy magnitude data catalogues
later. We’re going to use the ``PZflow`` engine to do this, specifically
the ``modeler`` function. This will train the normalizing flow that
serves as the engine for the input data creation. To get a sense of what
it does and the parameters it needs, let’s check out its docstrings:

.. code:: ipython3

    ri.creation.engines.flowEngine.flow_modeler?

We’ll pass the modeler a few parameters: - **input_data:** this is the
input catalog that our modeler needs to train the data flow (the one we
retrieved above) - **seed (optional):** this is the random seed used for
training - **phys_cols (optional):** The names of any non-photometry
columns and their [min,max] values. - **phot_cols (optional):** This is
a dictionary of the names of the photometry columns and their
corresponding [min,max] values. - **calc_colors (optional):** Whether to
internally calculate colors (if phot_cols are magnitudes). Assumes that
you want to calculate colors from adjacent columns in phot_cols. If you
do not want to calculate colors, set False. Else, provide a dictionary
``{‘ref_column_name’: band}``, where band is a string corresponding to
the column in phot_cols you want to save as the overall galaxy
magnitude. - **num_training_epochs (optional):** By default 30, here
we’re doing fewer so that it doesn’t take as long.

**NOTE:** This training may take a while depending on your setup.

.. code:: ipython3

    flow_model = ri.creation.engines.flowEngine.flow_modeler(
        input_data=catalog,
        seed=0,
        phys_cols={"redshift": [0, 3]},
        phot_cols={
            "mag_u_lsst": [17, 35],
            "mag_g_lsst": [16, 32],
            "mag_r_lsst": [15, 30],
            "mag_i_lsst": [15, 30],
            "mag_z_lsst": [14, 29],
            "mag_y_lsst": [14, 28],
        },
        calc_colors={"ref_column_name": "mag_i_lsst"},
        num_training_epochs=10,
    )


.. parsed-literal::

    [2m2026-12-09 18:40:19[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, FlowModeler[0m


.. parsed-literal::

    Training 30 epochs 
    Loss:


.. parsed-literal::

    (0) 19.6133


.. parsed-literal::

    (1) 1.2541


.. parsed-literal::

    (2) -0.8015


.. parsed-literal::

    (3) -0.8497


.. parsed-literal::

    (4) -1.2190


.. parsed-literal::

    (5) -1.6209


.. parsed-literal::

    (6) -1.6432


.. parsed-literal::

    (7) -2.1614


.. parsed-literal::

    (8) -2.2242


.. parsed-literal::

    (9) -2.5978


.. parsed-literal::

    (10) -2.2618


.. parsed-literal::

    (11) -2.6424


.. parsed-literal::

    (12) -3.3970


.. parsed-literal::

    (13) -1.2918


.. parsed-literal::

    (14) -2.8650


.. parsed-literal::

    (15) -3.5812


.. parsed-literal::

    (16) -3.5825


.. parsed-literal::

    (17) -3.0892


.. parsed-literal::

    (18) -3.6470


.. parsed-literal::

    (19) -3.8692


.. parsed-literal::

    (20) -2.3162


.. parsed-literal::

    (21) -3.1027


.. parsed-literal::

    (22) -3.7445


.. parsed-literal::

    (23) -4.1230


.. parsed-literal::

    (24) -3.9045


.. parsed-literal::

    (25) -2.9030


.. parsed-literal::

    (26) -3.6227


.. parsed-literal::

    (27) -3.9485


.. parsed-literal::

    (28) -3.5209


.. parsed-literal::

    (29) -3.8943


.. parsed-literal::

    (30) -4.1771
    [2m2026-12-09 18:41:23[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: inprogress_model.pkl, FlowModeler[0m


Now, if you take a look at the output of this function, you can see that
it’s a dictionary with the key ‘model’, since that’s what we’re
generating, and the actual model object as the value. If there were
multiple outputs for this function, they would all be collected in this
dictionary:

.. code:: ipython3

    print(flow_model)


.. parsed-literal::

    {'model': <pzflow.flow.Flow object at 0x3840392b0>}


Now we’ll use the flow to produce some synthetic data for our
calibration data set, which we’ll need to calibrate the KNN estimation
algorithm later. We’ll just create a small dataset of 250 galaxies for
this sample, so we’ll pass in the argument: ``n_samples = 250``. We’ll
also (optionally) use a specific seed for this so that it’s
reproducible.

**Note that when we pass the model to this function, we don’t pass the
dictionary, but the actual model object. This is true of all the
interactive functions.**

.. code:: ipython3

    # sample calibration data set from the model
    calib_data_orig = ri.creation.engines.flowEngine.flow_creator(
        n_samples=250, model=flow_model["model"], seed=1235
    )


.. parsed-literal::

    [2m2026-12-09 18:41:23[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: <pzflow.flow.Flow object at 0x3840392b0>, FlowCreator[0m


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, FlowCreator[0m


Now we can look at the output from this function – as before, it’s a
dictionary. Here the key is ‘output’ instead of model, and the data is
just given as a table:

.. code:: ipython3

    print(calib_data_orig)


.. parsed-literal::

    {'output':      redshift  mag_u_lsst  mag_g_lsst  mag_r_lsst  mag_i_lsst  mag_z_lsst  \
    0    0.433125   23.753649   23.178740   22.178249   21.788803   21.504694   
    1    0.365715   25.707067   24.772978   23.795517   23.532089   23.324600   
    2    0.313833   23.991777   22.540939   21.347389   20.987421   20.703455   
    3    0.386972   26.145104   25.564106   24.806154   24.634707   24.469351   
    4    0.554790   23.850857   21.664406   20.130806   19.311926   19.031502   
    ..        ...         ...         ...         ...         ...         ...   
    245  0.127735   23.816616   22.691639   21.922121   21.701011   21.427873   
    246  0.159960   25.537902   24.403383   23.632118   23.431128   23.156748   
    247  1.575756   27.544579   26.594876   26.027845   25.287417   24.825129   
    248  1.868652   30.149009   28.690486   27.939899   27.466280   26.579363   
    249  0.420798   28.091862   27.281445   26.442418   26.081200   25.798723   
    
         mag_y_lsst  
    0     21.330254  
    1     23.236247  
    2     20.616109  
    3     24.353755  
    4     18.831603  
    ..          ...  
    245   21.218846  
    246   23.007039  
    247   24.308716  
    248   26.153530  
    249   25.780218  
    
    [250 rows x 7 columns]}


Now let’s do the same thing, except this time we’re going to grab our
target data set. This data set is our ‘actual’ data set, that we’ll feed
into the KNN estimation model to get our redshifts. Again, we’ll just
create a small dataset of 250 galaxies, and we’ll use a different seed
to ensure that the data won’t be the same as the calibration set.

.. code:: ipython3

    # sample target data set from the model
    targ_data_orig = ri.creation.engines.flowEngine.flow_creator(
        model=flow_model["model"], n_samples=250, seed=1234
    )


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: <pzflow.flow.Flow object at 0x3840392b0>, FlowCreator[0m


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, FlowCreator[0m


Let’s check out the distributions of galaxy redshifts, just to make sure
they aren’t the same:

.. code:: ipython3

    hist_options = {"bins": np.linspace(0, 3, 30), "histtype": "stepfilled", "alpha": 0.5}
    
    plt.hist(calib_data_orig["output"]["redshift"], label="calibration data", **hist_options)
    plt.hist(targ_data_orig["output"]["redshift"], label="target data", **hist_options)
    plt.legend(loc="best")
    plt.xlabel("redshift")
    plt.ylabel("number of galaxies")




.. parsed-literal::

    Text(0, 0.5, 'number of galaxies')




.. image:: Estimating_Redshifts_and_Comparing_Results_for_Different_Parameters_files/Estimating_Redshifts_and_Comparing_Results_for_Different_Parameters_26_1.png


Degrade the data sets
~~~~~~~~~~~~~~~~~~~~~

Next we will apply some degradation functions to the data, to make it
look more like real observations. We apply the following functions to
the calibration data set: 1. ``lsst_error_model`` to add photometric
errors that are modelled based on the telescope 2.
``inv_redshift_incompleteness`` to mimic redshift dependent
incompleteness 3. ``line_confusion`` to simulate the effect of
misidentified lines 4. ``quantity_cut`` mimics a band-dependent
brightness cut

We then use the administrative function ``column_mapper`` to rename the
error columns so that they match the names in DC2.

For the target data set, we only apply the ``lsst_error_model``
degradations, as well as making the above structural changes to get the
data in the same output format as the calibration data set. This is
beause we want to be able to compare the estimated redshifts to the true
redshifts later on, and to do this when applying cuts can get a bit
complicated. If you want to see how this works, we go into detail about
this in the the
`Exploring_the_Effects_of_Degraders.ipynb <https://rail-hub.readthedocs.io/projects/rail-notebooks/en/latest/interactive_examples/rendered/creation_examples/Exploring_the_Effects_of_Degraders.html>`__
notebook.

1. Apply the ``lsst_error_model`` to both calibration and target data
   sets. Once again, we’re supplying different seeds to ensure the
   results are reproducible and different from each other. We are also
   using the ``band_dict`` we created earlier, which tells the code what
   the band column names should be. We are also supplying
   ``ndFlag=np.nan``, which just tells the code to make non-detections
   ``np.nan`` in the output.

.. code:: ipython3

    # add photometric errors modelled on LSST to the data
    calib_data_errs = ri.creation.degraders.photometric_errors.lsst_error_model(
        sample=calib_data_orig["output"], seed=66, renameDict=band_dict, ndFlag=np.nan
    )
    
    targ_data_errs = ri.creation.degraders.photometric_errors.lsst_error_model(
        sample=targ_data_orig["output"], seed=58, renameDict=band_dict, ndFlag=np.nan
    )


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, LSSTErrorModel[0m


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, LSSTErrorModel[0m


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, LSSTErrorModel[0m


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, LSSTErrorModel[0m


.. code:: ipython3

    # let's see what the output looks like
    calib_data_errs["output"].head()




.. raw:: html

    <div>
    <style scoped>
        .dataframe tbody tr th:only-of-type {
            vertical-align: middle;
        }
    
        .dataframe tbody tr th {
            vertical-align: top;
        }
    
        .dataframe thead th {
            text-align: right;
        }
    </style>
    <table border="1" class="dataframe">
      <thead>
        <tr style="text-align: right;">
          <th></th>
          <th>redshift</th>
          <th>mag_u_lsst</th>
          <th>mag_u_lsst_err</th>
          <th>mag_g_lsst</th>
          <th>mag_g_lsst_err</th>
          <th>mag_r_lsst</th>
          <th>mag_r_lsst_err</th>
          <th>mag_i_lsst</th>
          <th>mag_i_lsst_err</th>
          <th>mag_z_lsst</th>
          <th>mag_z_lsst_err</th>
          <th>mag_y_lsst</th>
          <th>mag_y_lsst_err</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th>0</th>
          <td>0.433125</td>
          <td>23.733864</td>
          <td>0.035671</td>
          <td>23.183504</td>
          <td>0.008794</td>
          <td>22.181036</td>
          <td>0.005637</td>
          <td>21.795008</td>
          <td>0.005832</td>
          <td>21.513615</td>
          <td>0.006702</td>
          <td>21.345850</td>
          <td>0.010038</td>
        </tr>
        <tr>
          <th>1</th>
          <td>0.365715</td>
          <td>25.603032</td>
          <td>0.181680</td>
          <td>24.739073</td>
          <td>0.029447</td>
          <td>23.790242</td>
          <td>0.011877</td>
          <td>23.527808</td>
          <td>0.014870</td>
          <td>23.317763</td>
          <td>0.023025</td>
          <td>23.242441</td>
          <td>0.048354</td>
        </tr>
        <tr>
          <th>2</th>
          <td>0.313833</td>
          <td>23.948260</td>
          <td>0.043029</td>
          <td>22.546007</td>
          <td>0.006506</td>
          <td>21.341851</td>
          <td>0.005166</td>
          <td>20.988243</td>
          <td>0.005227</td>
          <td>20.703758</td>
          <td>0.005471</td>
          <td>20.624450</td>
          <td>0.006784</td>
        </tr>
        <tr>
          <th>3</th>
          <td>0.386972</td>
          <td>26.119412</td>
          <td>0.278680</td>
          <td>25.419174</td>
          <td>0.053646</td>
          <td>24.808170</td>
          <td>0.027473</td>
          <td>24.650452</td>
          <td>0.038929</td>
          <td>24.443955</td>
          <td>0.062118</td>
          <td>24.226233</td>
          <td>0.115189</td>
        </tr>
        <tr>
          <th>4</th>
          <td>0.554790</td>
          <td>23.809787</td>
          <td>0.038115</td>
          <td>21.668192</td>
          <td>0.005392</td>
          <td>20.136770</td>
          <td>0.005028</td>
          <td>19.317261</td>
          <td>0.005020</td>
          <td>19.031801</td>
          <td>0.005037</td>
          <td>18.841949</td>
          <td>0.005107</td>
        </tr>
      </tbody>
    </table>
    </div>



You can see that the error columns have been added in for each of the
magnitude columns.

Now let’s take a look at what’s happened to the magnitudes. Below we’ll
plot the u-band magnitudes before and after running the degrader. You
can see that the higher magnitude objects now have a much wider variance
in magnitude compared to their initial magnitudes, but at lower
magnitudes they’ve remained similar:

.. code:: ipython3

    # we have to set the range because there are nans in the new
    # dataset with errors, which messes up plt.hist2d
    range = [
        [
            np.min(calib_data_orig["output"]["mag_u_lsst"]),
            np.max(calib_data_orig["output"]["mag_u_lsst"]),
        ],
        [
            np.min(calib_data_errs["output"]["mag_u_lsst"]),
            np.max(calib_data_errs["output"]["mag_u_lsst"]),
        ],
    ]
    plt.hist2d(
        calib_data_orig["output"]["mag_u_lsst"],
        calib_data_errs["output"]["mag_u_lsst"],
        range=range,
        bins=20,
        cmap="viridis",
    )
    plt.xlabel("original u-band magnitude")
    plt.ylabel("new u-band magnitude")
    plt.colorbar(label="number of galaxies")




.. parsed-literal::

    <matplotlib.colorbar.Colorbar at 0x38fcb5940>




.. image:: Estimating_Redshifts_and_Comparing_Results_for_Different_Parameters_files/Estimating_Redshifts_and_Comparing_Results_for_Different_Parameters_32_1.png


You can make this plot for all the other magnitudes if you’d like.

2. Use ``inv_redshift_incompleteness`` to mimic redshift dependent
   incompleteness by removing some galaxies above a redshift threshold.
   The threshold is given as ``pivot_redshift``:

.. code:: ipython3

    # randomly removes some galaxies above certain redshift threshold
    calib_data_inc = (
        ri.creation.degraders.spectroscopic_degraders.inv_redshift_incompleteness(
            sample=calib_data_errs["output"], pivot_redshift=1.0
        )
    )


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, InvRedshiftIncompleteness[0m


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, InvRedshiftIncompleteness[0m


Now let’s take a look at what’s happened to the data. We can easily see
that this has resulted in a smaller sample of galaxies:

.. code:: ipython3

    print(f"Number of galaxies after cut: {len(calib_data_inc['output'])}")
    print(f"Number of galaxies in original: {len(calib_data_errs['output'])}")


.. parsed-literal::

    Number of galaxies after cut: 220
    Number of galaxies in original: 250


Now let’s plot the redshift distributions of our input and output
sample. We can see that the distribution is the same below our redshift
threshold of 1, and above redshift 1 is where some galaxies are no
longer present:

.. code:: ipython3

    plt.hist(calib_data_errs["output"]["redshift"], label="original", **hist_options)
    plt.hist(calib_data_inc["output"]["redshift"], label="cut", **hist_options)
    plt.legend(loc="best")
    plt.xlabel("redshift")
    plt.ylabel("number of galaxies")




.. parsed-literal::

    Text(0, 0.5, 'number of galaxies')




.. image:: Estimating_Redshifts_and_Comparing_Results_for_Different_Parameters_files/Estimating_Redshifts_and_Comparing_Results_for_Different_Parameters_38_1.png


3. Apply ``line_confusion`` to simulate the effect of misidentified
   lines. The degrader will misidentify some percentage (``frac_wrong``)
   of the actual lines (here we’re picking ``5007.0`` Angstroms, which
   are OIII lines) as the line we pick for ``wrong_wavelen``. In this
   case, we’ll pick ``3727.0`` Angstroms, which are OII lines.

.. code:: ipython3

    # simulates the effect of misidentified lines
    calib_data_conf = ri.creation.degraders.spectroscopic_degraders.line_confusion(
        sample=calib_data_inc["output"],
        true_wavelen=5007.0,
        wrong_wavelen=3727.0,
        frac_wrong=0.05,
        seed=1337,
    )


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, LineConfusion[0m


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, LineConfusion[0m


Now let’s plot the distribution of redshifts we passed into this stage
compared to what’s been output by the ``line_confusion`` function. We
can see that the output data has a few differences in the distribution,
spread across the whole range of redshifts:

.. code:: ipython3

    plt.hist(calib_data_inc["output"]["redshift"], label="input data", **hist_options)
    plt.hist(calib_data_conf["output"]["redshift"], label="output data", **hist_options)
    plt.legend(loc="best")
    plt.ylabel("redshift")
    plt.ylabel("number of galaxies")




.. parsed-literal::

    Text(0, 0.5, 'number of galaxies')




.. image:: Estimating_Redshifts_and_Comparing_Results_for_Different_Parameters_files/Estimating_Redshifts_and_Comparing_Results_for_Different_Parameters_42_1.png


4. We use ``quantity_cut`` to cut galaxies based on their specific band
   magnitudes. This function takes a dictionary of cuts, where you can
   provide the band name and the values to cut that band on. If one
   value is given, it’s considered a maximum, and if a tuple is given,
   it’s considered a range within which the sample is selected. For
   this, we’ll just set a maximum magnitude for the i band of 25.

.. code:: ipython3

    # cut some of the data below a certain magnitude
    calib_data_cut = ri.creation.degraders.quantityCut.quantity_cut(
        sample=calib_data_conf["output"], cuts={"mag_i_lsst": 25.0}
    )


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, QuantityCut[0m


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, QuantityCut[0m


Now let’s check how this has affected the number of galaxies in our
sample:

.. code:: ipython3

    print(f"Number of galaxies after cut: {len(calib_data_cut['output'])}")
    print(f"Number of galaxies in original: {len(calib_data_conf['output'])}")


.. parsed-literal::

    Number of galaxies after cut: 106
    Number of galaxies in original: 220


We can see that this cut the sample down significantly – now we’re at
about half the galaxies!

Now let’s plot the distributions to see once again how they compare:

.. code:: ipython3

    plt.hist(calib_data_conf["output"]["redshift"], label="input data", **hist_options)
    plt.hist(calib_data_cut["output"]["redshift"], label="output data", **hist_options)
    plt.legend(loc="best")
    plt.xlabel("redshift")
    plt.ylabel("number of galaxies")




.. parsed-literal::

    Text(0, 0.5, 'number of galaxies')




.. image:: Estimating_Redshifts_and_Comparing_Results_for_Different_Parameters_files/Estimating_Redshifts_and_Comparing_Results_for_Different_Parameters_48_1.png


Now we just need to use the dictionary we made earlier of error column
names (``rename_dict``) to rename the error columns, so they match the
expected names for the later steps:

.. code:: ipython3

    # renames error columns to match DC2
    calib_data = ri.tools.table_tools.column_mapper(
        data=calib_data_cut["output"], columns=rename_dict
    )
    
    # renames error columns to match DC2
    targ_data = ri.tools.table_tools.column_mapper(
        data=targ_data_errs["output"], columns=rename_dict, hdf5_groupname=""
    )


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, ColumnMapper[0m


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, ColumnMapper[0m


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, ColumnMapper[0m


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, ColumnMapper[0m


We can compare the tables before and after we used the ``column_mapper``
function to see the effect on the column names:

.. code:: ipython3

    calib_data_cut["output"].head()




.. raw:: html

    <div>
    <style scoped>
        .dataframe tbody tr th:only-of-type {
            vertical-align: middle;
        }
    
        .dataframe tbody tr th {
            vertical-align: top;
        }
    
        .dataframe thead th {
            text-align: right;
        }
    </style>
    <table border="1" class="dataframe">
      <thead>
        <tr style="text-align: right;">
          <th></th>
          <th>redshift</th>
          <th>mag_u_lsst</th>
          <th>mag_u_lsst_err</th>
          <th>mag_g_lsst</th>
          <th>mag_g_lsst_err</th>
          <th>mag_r_lsst</th>
          <th>mag_r_lsst_err</th>
          <th>mag_i_lsst</th>
          <th>mag_i_lsst_err</th>
          <th>mag_z_lsst</th>
          <th>mag_z_lsst_err</th>
          <th>mag_y_lsst</th>
          <th>mag_y_lsst_err</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th>0</th>
          <td>0.433125</td>
          <td>23.733864</td>
          <td>0.035671</td>
          <td>23.183504</td>
          <td>0.008794</td>
          <td>22.181036</td>
          <td>0.005637</td>
          <td>21.795008</td>
          <td>0.005832</td>
          <td>21.513615</td>
          <td>0.006702</td>
          <td>21.345850</td>
          <td>0.010038</td>
        </tr>
        <tr>
          <th>1</th>
          <td>0.365715</td>
          <td>25.603032</td>
          <td>0.181680</td>
          <td>24.739073</td>
          <td>0.029447</td>
          <td>23.790242</td>
          <td>0.011877</td>
          <td>23.527808</td>
          <td>0.014870</td>
          <td>23.317763</td>
          <td>0.023025</td>
          <td>23.242441</td>
          <td>0.048354</td>
        </tr>
        <tr>
          <th>2</th>
          <td>0.313833</td>
          <td>23.948260</td>
          <td>0.043029</td>
          <td>22.546007</td>
          <td>0.006506</td>
          <td>21.341851</td>
          <td>0.005166</td>
          <td>20.988243</td>
          <td>0.005227</td>
          <td>20.703758</td>
          <td>0.005471</td>
          <td>20.624450</td>
          <td>0.006784</td>
        </tr>
        <tr>
          <th>3</th>
          <td>0.386972</td>
          <td>26.119412</td>
          <td>0.278680</td>
          <td>25.419174</td>
          <td>0.053646</td>
          <td>24.808170</td>
          <td>0.027473</td>
          <td>24.650452</td>
          <td>0.038929</td>
          <td>24.443955</td>
          <td>0.062118</td>
          <td>24.226233</td>
          <td>0.115189</td>
        </tr>
        <tr>
          <th>4</th>
          <td>0.554790</td>
          <td>23.809787</td>
          <td>0.038115</td>
          <td>21.668192</td>
          <td>0.005392</td>
          <td>20.136770</td>
          <td>0.005028</td>
          <td>19.317261</td>
          <td>0.005020</td>
          <td>19.031801</td>
          <td>0.005037</td>
          <td>18.841949</td>
          <td>0.005107</td>
        </tr>
      </tbody>
    </table>
    </div>



.. code:: ipython3

    calib_data["output"].head()




.. raw:: html

    <div>
    <style scoped>
        .dataframe tbody tr th:only-of-type {
            vertical-align: middle;
        }
    
        .dataframe tbody tr th {
            vertical-align: top;
        }
    
        .dataframe thead th {
            text-align: right;
        }
    </style>
    <table border="1" class="dataframe">
      <thead>
        <tr style="text-align: right;">
          <th></th>
          <th>redshift</th>
          <th>mag_u_lsst</th>
          <th>mag_err_u_lsst</th>
          <th>mag_g_lsst</th>
          <th>mag_err_g_lsst</th>
          <th>mag_r_lsst</th>
          <th>mag_err_r_lsst</th>
          <th>mag_i_lsst</th>
          <th>mag_err_i_lsst</th>
          <th>mag_z_lsst</th>
          <th>mag_err_z_lsst</th>
          <th>mag_y_lsst</th>
          <th>mag_err_y_lsst</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th>0</th>
          <td>0.433125</td>
          <td>23.733864</td>
          <td>0.035671</td>
          <td>23.183504</td>
          <td>0.008794</td>
          <td>22.181036</td>
          <td>0.005637</td>
          <td>21.795008</td>
          <td>0.005832</td>
          <td>21.513615</td>
          <td>0.006702</td>
          <td>21.345850</td>
          <td>0.010038</td>
        </tr>
        <tr>
          <th>1</th>
          <td>0.365715</td>
          <td>25.603032</td>
          <td>0.181680</td>
          <td>24.739073</td>
          <td>0.029447</td>
          <td>23.790242</td>
          <td>0.011877</td>
          <td>23.527808</td>
          <td>0.014870</td>
          <td>23.317763</td>
          <td>0.023025</td>
          <td>23.242441</td>
          <td>0.048354</td>
        </tr>
        <tr>
          <th>2</th>
          <td>0.313833</td>
          <td>23.948260</td>
          <td>0.043029</td>
          <td>22.546007</td>
          <td>0.006506</td>
          <td>21.341851</td>
          <td>0.005166</td>
          <td>20.988243</td>
          <td>0.005227</td>
          <td>20.703758</td>
          <td>0.005471</td>
          <td>20.624450</td>
          <td>0.006784</td>
        </tr>
        <tr>
          <th>3</th>
          <td>0.386972</td>
          <td>26.119412</td>
          <td>0.278680</td>
          <td>25.419174</td>
          <td>0.053646</td>
          <td>24.808170</td>
          <td>0.027473</td>
          <td>24.650452</td>
          <td>0.038929</td>
          <td>24.443955</td>
          <td>0.062118</td>
          <td>24.226233</td>
          <td>0.115189</td>
        </tr>
        <tr>
          <th>4</th>
          <td>0.554790</td>
          <td>23.809787</td>
          <td>0.038115</td>
          <td>21.668192</td>
          <td>0.005392</td>
          <td>20.136770</td>
          <td>0.005028</td>
          <td>19.317261</td>
          <td>0.005020</td>
          <td>19.031801</td>
          <td>0.005037</td>
          <td>18.841949</td>
          <td>0.005107</td>
        </tr>
      </tbody>
    </table>
    </div>



2. Estimate the redshifts
-------------------------

Now, we estimate our photometric redshifts. We use the `KNN
algorithm <https://rail-hub.readthedocs.io/en/latest/source/rail_stages/estimation.html#k-nearest-neighbor>`__
to estimate our redshifts, varying the minimum and maximum allowed
number of neighbours to see its effect on the final result (see
`here <https://en.wikipedia.org/wiki/K-nearest_neighbors_algorithm>`__
for more of an explanation of how KNN works).

To do this, we iterate over a list of the different parameter inputs we
want to use for the estimator. In each loop, we estimate the redshifts
with the chosen parameters.

First, we need to pick a few (min, max) neighbour limits that we can
iterate over. The default values are (3,7), so let’s try values that are
around that. We also need a dictionary where we can store the estimated
redshifts once we have them:

.. code:: ipython3

    # set up parameters to iterate over and the dictionary to store data
    nb_params = [(3, 7), (2, 6), (2, 8), (4, 9)]
    estimated_photoz = {}

Now we can loop through the two steps required to estimate redshifts:
calibrating the model and using the model to estimate. In RAIL, all
estimation algorithms have an **informer** method that calibrates, and
an **estimator** method that uses the model to estimate the redshift
distributions.

**The algorithm**: The ``K-Nearest Neighbours`` algorithm we’re using
(see
`here <https://en.wikipedia.org/wiki/K-nearest_neighbors_algorithm>`__
for more of an explanation of how it works) is a wrapper around
``sklearn``\ ’s nearest neighbour (NN) machine learning model.
Essentially, it takes a given galaxy, identifies its nearest neighbours
in the space, in this case galaxies that have similar colours, and then
constructs the photometric redshift PDF as a sum of Gaussians from each
neighbour.

**Informer**: This method is training the model that we will use to
estimate the redshifts. We will plug in our calibration data set, and
any parameters the model needs. The parameters that we need for this
algorithm are the minimum and maximum neighbour limits, which we’ll be
iterating over. These set the minimum and maximum possible number of
neighbours that the model will use to estimate a galaxy’s redshift. They
do not set the specific number of neighbours it will use, just the range
it will test. A larger range will require more computing time. The
inform method will also set aside some of the calibration data set as a
validation data set.

**Estimator**: Once our model is trained, we can then use it to estimate
the redshifts of the target data set. We provide the estimate algorithm
with the target data set, and the model that we’ve calibrated, and any
other necessary parameters.

Common parameters: - ``nondetect_val``: This tells the code which values
are considered non-detections. We pass in ``np.nan`` here, since that’s
what we used as the ``ndFlag`` in the degradation stage for
non-detections. - ``hdf5_groupname``: the dictionary key the code will
find the data under. Set to ``""`` if the data is passed in directly.

.. code:: ipython3

    for nb_min, nb_max in nb_params:
    
        # use training data to train the informer or model that we will use to estimate redshifts
        inform_knn = ri.estimation.algos.k_nearneigh.k_near_neigh_informer(
            training_data=calib_data["output"],
            nondetect_val=np.nan,
            hdf5_groupname="",
            nneigh_min=nb_min,
            nneigh_max=nb_max,
        )
        # use the trained model to estimate the redshifts of the test data
        knn_estimated = ri.estimation.algos.k_nearneigh.k_near_neigh_estimator(
            input_data=targ_data["output"],
            model=inform_knn["model"],
            nondetect_val=np.nan,
            hdf5_groupname="",
        )
    
        # add estimated redshifts to a dictionary to store them
        estimated_photoz[(nb_min, nb_max)] = knn_estimated


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, KNearNeighInformer[0m


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1msplit into 80 training and 26 validation samples[0m


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mfinding best fit sigma and NNeigh...[0m


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1m
    
    
    best fit values are sigma=0.075 and numneigh=6
    
    
    [0m


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: inprogress_model.pkl, KNearNeighInformer[0m


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, KNearNeighEstimator[0m


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: {'kdtree': <sklearn.neighbors._kd_tree.KDTree object at 0x1343b7c20>, 'bestsig': np.float64(0.075), 'nneigh': 6, 'truezs': array([0.43312477, 0.3657149 , 0.31383322, 0.38697231, 0.55479006,
           0.96126329, 0.6826192 , 0.48074277, 0.13760507, 0.45323819,
           0.21566767, 0.96472011, 0.21204538, 0.62708727, 1.21433628,
           0.36856636, 0.38510922, 0.22684545, 1.11818127, 1.03849834,
           1.40854337, 0.54252729, 0.28645508, 1.29407572, 0.21896413,
           0.40501388, 0.86487571, 0.29555399, 0.67861719, 0.26752457,
           0.24068144, 0.94335604, 0.26404543, 0.16697944, 0.73083199,
           0.9657913 , 0.51083603, 1.25778601, 0.83689912, 0.63526249,
           0.67527499, 1.21428989, 0.75231947, 0.12538401, 0.29385941,
           1.09957435, 1.06815572, 0.49593871, 1.05064628, 0.3336941 ,
           0.36421037, 0.84663389, 0.82070029, 0.99700611, 0.86173403,
           0.51853543, 0.58481016, 0.22968697, 0.3646667 , 0.11094813,
           0.72375243, 0.77313817, 0.28698414, 0.63098982, 0.65786527,
           0.27729017, 0.21474345, 1.01808366, 1.04939789, 0.40708916,
           0.60049136, 1.07596664, 0.61820793, 0.36184488, 0.41783295,
           0.93514408, 0.50030766, 0.69394355, 0.72355716, 0.64736311,
           0.52200479, 0.22813178, 1.00030768, 0.74100522, 1.42008524,
           1.30000778, 0.37474398, 0.59918666, 0.83756686, 0.31280897,
           0.77012594, 0.25225831, 0.66525051, 1.13695949, 0.1533759 ,
           0.2668047 , 0.63033754, 0.55207592, 0.2656962 , 1.31682402,
           0.344727  , 1.08723299, 1.2928608 , 0.61859994, 0.12773545,
           0.15995961]), 'only_colors': False}, KNearNeighEstimator[0m


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 250[0m


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mProcess 0 estimating PZ PDF for rows 0 - 250[0m


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, KNearNeighEstimator[0m


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, KNearNeighInformer[0m

.. parsed-literal::

    


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1msplit into 80 training and 26 validation samples[0m


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mfinding best fit sigma and NNeigh...[0m


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1m
    
    
    best fit values are sigma=0.075 and numneigh=6
    
    
    [0m


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: inprogress_model.pkl, KNearNeighInformer[0m


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, KNearNeighEstimator[0m


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: {'kdtree': <sklearn.neighbors._kd_tree.KDTree object at 0x385fb6620>, 'bestsig': np.float64(0.075), 'nneigh': 6, 'truezs': array([0.43312477, 0.3657149 , 0.31383322, 0.38697231, 0.55479006,
           0.96126329, 0.6826192 , 0.48074277, 0.13760507, 0.45323819,
           0.21566767, 0.96472011, 0.21204538, 0.62708727, 1.21433628,
           0.36856636, 0.38510922, 0.22684545, 1.11818127, 1.03849834,
           1.40854337, 0.54252729, 0.28645508, 1.29407572, 0.21896413,
           0.40501388, 0.86487571, 0.29555399, 0.67861719, 0.26752457,
           0.24068144, 0.94335604, 0.26404543, 0.16697944, 0.73083199,
           0.9657913 , 0.51083603, 1.25778601, 0.83689912, 0.63526249,
           0.67527499, 1.21428989, 0.75231947, 0.12538401, 0.29385941,
           1.09957435, 1.06815572, 0.49593871, 1.05064628, 0.3336941 ,
           0.36421037, 0.84663389, 0.82070029, 0.99700611, 0.86173403,
           0.51853543, 0.58481016, 0.22968697, 0.3646667 , 0.11094813,
           0.72375243, 0.77313817, 0.28698414, 0.63098982, 0.65786527,
           0.27729017, 0.21474345, 1.01808366, 1.04939789, 0.40708916,
           0.60049136, 1.07596664, 0.61820793, 0.36184488, 0.41783295,
           0.93514408, 0.50030766, 0.69394355, 0.72355716, 0.64736311,
           0.52200479, 0.22813178, 1.00030768, 0.74100522, 1.42008524,
           1.30000778, 0.37474398, 0.59918666, 0.83756686, 0.31280897,
           0.77012594, 0.25225831, 0.66525051, 1.13695949, 0.1533759 ,
           0.2668047 , 0.63033754, 0.55207592, 0.2656962 , 1.31682402,
           0.344727  , 1.08723299, 1.2928608 , 0.61859994, 0.12773545,
           0.15995961]), 'only_colors': False}, KNearNeighEstimator[0m


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 250[0m


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mProcess 0 estimating PZ PDF for rows 0 - 250[0m


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, KNearNeighEstimator[0m


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, KNearNeighInformer[0m


.. parsed-literal::

    [2m2026-12-09 18:41:25[0m [[32m[1minfo     [0m] [1msplit into 80 training and 26 validation samples[0m


.. parsed-literal::

    [2m2026-12-09 18:41:26[0m [[32m[1minfo     [0m] [1mfinding best fit sigma and NNeigh...[0m


.. parsed-literal::

    [2m2026-12-09 18:41:26[0m [[32m[1minfo     [0m] [1m
    
    
    best fit values are sigma=0.075 and numneigh=6
    
    
    [0m


.. parsed-literal::

    [2m2026-12-09 18:41:26[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: inprogress_model.pkl, KNearNeighInformer[0m


.. parsed-literal::

    [2m2026-12-09 18:41:26[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, KNearNeighEstimator[0m


.. parsed-literal::

    [2m2026-12-09 18:41:26[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: {'kdtree': <sklearn.neighbors._kd_tree.KDTree object at 0x385b20e20>, 'bestsig': np.float64(0.075), 'nneigh': 6, 'truezs': array([0.43312477, 0.3657149 , 0.31383322, 0.38697231, 0.55479006,
           0.96126329, 0.6826192 , 0.48074277, 0.13760507, 0.45323819,
           0.21566767, 0.96472011, 0.21204538, 0.62708727, 1.21433628,
           0.36856636, 0.38510922, 0.22684545, 1.11818127, 1.03849834,
           1.40854337, 0.54252729, 0.28645508, 1.29407572, 0.21896413,
           0.40501388, 0.86487571, 0.29555399, 0.67861719, 0.26752457,
           0.24068144, 0.94335604, 0.26404543, 0.16697944, 0.73083199,
           0.9657913 , 0.51083603, 1.25778601, 0.83689912, 0.63526249,
           0.67527499, 1.21428989, 0.75231947, 0.12538401, 0.29385941,
           1.09957435, 1.06815572, 0.49593871, 1.05064628, 0.3336941 ,
           0.36421037, 0.84663389, 0.82070029, 0.99700611, 0.86173403,
           0.51853543, 0.58481016, 0.22968697, 0.3646667 , 0.11094813,
           0.72375243, 0.77313817, 0.28698414, 0.63098982, 0.65786527,
           0.27729017, 0.21474345, 1.01808366, 1.04939789, 0.40708916,
           0.60049136, 1.07596664, 0.61820793, 0.36184488, 0.41783295,
           0.93514408, 0.50030766, 0.69394355, 0.72355716, 0.64736311,
           0.52200479, 0.22813178, 1.00030768, 0.74100522, 1.42008524,
           1.30000778, 0.37474398, 0.59918666, 0.83756686, 0.31280897,
           0.77012594, 0.25225831, 0.66525051, 1.13695949, 0.1533759 ,
           0.2668047 , 0.63033754, 0.55207592, 0.2656962 , 1.31682402,
           0.344727  , 1.08723299, 1.2928608 , 0.61859994, 0.12773545,
           0.15995961]), 'only_colors': False}, KNearNeighEstimator[0m


.. parsed-literal::

    [2m2026-12-09 18:41:26[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 250[0m


.. parsed-literal::

    [2m2026-12-09 18:41:26[0m [[32m[1minfo     [0m] [1mProcess 0 estimating PZ PDF for rows 0 - 250[0m


.. parsed-literal::

    [2m2026-12-09 18:41:26[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, KNearNeighEstimator[0m


.. parsed-literal::

    [2m2026-12-09 18:41:26[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, KNearNeighInformer[0m

.. parsed-literal::

    


.. parsed-literal::

    [2m2026-12-09 18:41:26[0m [[32m[1minfo     [0m] [1msplit into 80 training and 26 validation samples[0m


.. parsed-literal::

    [2m2026-12-09 18:41:26[0m [[32m[1minfo     [0m] [1mfinding best fit sigma and NNeigh...[0m


.. parsed-literal::

    [2m2026-12-09 18:41:26[0m [[32m[1minfo     [0m] [1m
    
    
    best fit values are sigma=0.075 and numneigh=6
    
    
    [0m


.. parsed-literal::

    [2m2026-12-09 18:41:26[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: inprogress_model.pkl, KNearNeighInformer[0m


.. parsed-literal::

    [2m2026-12-09 18:41:26[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, KNearNeighEstimator[0m


.. parsed-literal::

    [2m2026-12-09 18:41:26[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: {'kdtree': <sklearn.neighbors._kd_tree.KDTree object at 0x385b67e20>, 'bestsig': np.float64(0.075), 'nneigh': 6, 'truezs': array([0.43312477, 0.3657149 , 0.31383322, 0.38697231, 0.55479006,
           0.96126329, 0.6826192 , 0.48074277, 0.13760507, 0.45323819,
           0.21566767, 0.96472011, 0.21204538, 0.62708727, 1.21433628,
           0.36856636, 0.38510922, 0.22684545, 1.11818127, 1.03849834,
           1.40854337, 0.54252729, 0.28645508, 1.29407572, 0.21896413,
           0.40501388, 0.86487571, 0.29555399, 0.67861719, 0.26752457,
           0.24068144, 0.94335604, 0.26404543, 0.16697944, 0.73083199,
           0.9657913 , 0.51083603, 1.25778601, 0.83689912, 0.63526249,
           0.67527499, 1.21428989, 0.75231947, 0.12538401, 0.29385941,
           1.09957435, 1.06815572, 0.49593871, 1.05064628, 0.3336941 ,
           0.36421037, 0.84663389, 0.82070029, 0.99700611, 0.86173403,
           0.51853543, 0.58481016, 0.22968697, 0.3646667 , 0.11094813,
           0.72375243, 0.77313817, 0.28698414, 0.63098982, 0.65786527,
           0.27729017, 0.21474345, 1.01808366, 1.04939789, 0.40708916,
           0.60049136, 1.07596664, 0.61820793, 0.36184488, 0.41783295,
           0.93514408, 0.50030766, 0.69394355, 0.72355716, 0.64736311,
           0.52200479, 0.22813178, 1.00030768, 0.74100522, 1.42008524,
           1.30000778, 0.37474398, 0.59918666, 0.83756686, 0.31280897,
           0.77012594, 0.25225831, 0.66525051, 1.13695949, 0.1533759 ,
           0.2668047 , 0.63033754, 0.55207592, 0.2656962 , 1.31682402,
           0.344727  , 1.08723299, 1.2928608 , 0.61859994, 0.12773545,
           0.15995961]), 'only_colors': False}, KNearNeighEstimator[0m


.. parsed-literal::

    [2m2026-12-09 18:41:26[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 250[0m


.. parsed-literal::

    [2m2026-12-09 18:41:26[0m [[32m[1minfo     [0m] [1mProcess 0 estimating PZ PDF for rows 0 - 250[0m


.. parsed-literal::

    [2m2026-12-09 18:41:26[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, KNearNeighEstimator[0m


Now let’s take a look at what the output of the estimation stage
actually looks like. Most estimation stages output an ``Ensemble``,
which is a data structure from the package ``qp``. For more information,
see `the qp
documentation <https://qp.readthedocs.io/en/main/user_guide/datastructure.html>`__.

An Ensemble acts a bit like a ```scipy`` probability
distribution <https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.rv_continuous.html#scipy.stats.rv_continuous>`__,
so you can easily calculate statistics from it, such as the mean,
median, or mode of all of the photo-z PDFs. For a full list of the
functions available see `the list of methods
here <https://qp.readthedocs.io/en/main/user_guide/methods.html>`__.

In this case, we’re using an ``Ensemble`` to hold a redshift
distribution for each of the galaxies we’re estimating. If you’d like to
see the underlying data points that make up the ``Ensemble``\ ’s PDFs,
you can take a look at the three data dictionaries it’s made up of: -
``.metadata``: Contains information about the whole data structure, like
the Ensemble type, and any shared parameters such as the bins of
histograms. This is not per-object metadata. - ``.objdata``: The main
data points of the distributions for each object, where each object is a
row. - ``.ancil``: the optional dictionary, containing extra information
about each object. It can have arrays that have one or more data points
per distribution.

.. code:: ipython3

    # estimated_photoz contains the output of the KNN estimate function for each of our
    # parameter sets. Here we print out the result for just one of them. We can see that
    # the Ensemble has the same number of rows as galaxies that we input, and some number
    # of points per row
    print(estimated_photoz[(3, 7)])


.. parsed-literal::

    {'output': Ensemble(the_class=mixmod,shape=(250, 6))}


We can see that this algorithm outputs Ensembles of class ``mixmod``,
which are just combinations of Gaussians (for more info see the `qp
docs <https://qp.readthedocs.io/en/main/user_guide/parameterizations/mixmod.html>`__).

So each distribution in this Ensemble has a set of Gaussians that, added
together, make up the distribution. Each distribution is therefore
described by a set of means, weights, and standard deviations. The shape
portion of the print statement tells us two things: the first number is
the number of photo-z distributions, or galaxies, in this ``Ensemble``,
and the second number tells us how many Gaussians are combined to make
up each photo-z distribution.

Let’s take a look at what the different dictionaries look like for this
``Ensemble``:

.. code:: ipython3

    # this is the metadata dictionary of that output Ensemble
    print(estimated_photoz[(3, 7)]["output"].metadata)


.. parsed-literal::

    {'pdf_name': array([b'mixmod'], dtype='|S6'), 'pdf_version': array([0])}


.. code:: ipython3

    # this is the actual distribution data of that output Ensemble, which contains
    # the data points that describe each photometric redshift probability distribution
    print(estimated_photoz[(3, 7)]["output"].objdata)


.. parsed-literal::

    {'weights': array([[0.20006946, 0.19463158, 0.16623855, 0.16058903, 0.14631919,
            0.13215219],
           [0.17809134, 0.17570313, 0.16865775, 0.16764381, 0.15943967,
            0.1504643 ],
           [0.22989506, 0.17333889, 0.15391047, 0.14951452, 0.14925254,
            0.14408852],
           ...,
           [0.18046332, 0.17927659, 0.17542293, 0.16122841, 0.15282318,
            0.15078556],
           [0.23547055, 0.23196739, 0.16230048, 0.14234782, 0.11497414,
            0.11293962],
           [0.23872659, 0.21548064, 0.16173098, 0.15012564, 0.12263107,
            0.11130508]], shape=(250, 6)), 'stds': array([[0.075, 0.075, 0.075, 0.075, 0.075, 0.075],
           [0.075, 0.075, 0.075, 0.075, 0.075, 0.075],
           [0.075, 0.075, 0.075, 0.075, 0.075, 0.075],
           ...,
           [0.075, 0.075, 0.075, 0.075, 0.075, 0.075],
           [0.075, 0.075, 0.075, 0.075, 0.075, 0.075],
           [0.075, 0.075, 0.075, 0.075, 0.075, 0.075]], shape=(250, 6)), 'means': array([[1.30000778, 1.01808366, 1.2928608 , 1.09957435, 1.42008524,
            0.94335604],
           [1.25778601, 1.29407572, 0.96126329, 1.42008524, 1.40854337,
            1.21428989],
           [0.36184488, 1.07596664, 0.40708916, 0.43312477, 0.49593871,
            0.67861719],
           ...,
           [0.31383322, 0.61859994, 0.51853543, 1.31682402, 0.51083603,
            0.52200479],
           [1.42008524, 1.29407572, 1.25778601, 0.96126329, 1.05064628,
            0.93514408],
           [0.51853543, 0.51083603, 0.61859994, 0.45323819, 0.31383322,
            0.40501388]], shape=(250, 6))}


Typically the ancillary data table includes a photo-z point estimate
derived from the PDFs, by default this is the mode of the distribution,
called ‘zmode’ in the ancillary dictionary below:

.. code:: ipython3

    # this is the ancillary dictionary of the output Ensemble, which in this case
    # contains the zmode, redshift, and distribution type
    print(estimated_photoz[(3, 7)]["output"].ancil)


.. parsed-literal::

    {'zmode': array([[1.31],
           [1.28],
           [0.41],
           [0.53],
           [1.28],
           [0.34],
           [0.92],
           [0.24],
           [0.98],
           [0.2 ],
           [0.92],
           [0.38],
           [0.54],
           [0.76],
           [0.72],
           [0.68],
           [1.38],
           [0.48],
           [0.37],
           [1.31],
           [1.03],
           [0.67],
           [0.97],
           [0.5 ],
           [0.16],
           [0.62],
           [0.26],
           [0.34],
           [0.98],
           [0.64],
           [0.72],
           [1.24],
           [1.  ],
           [0.7 ],
           [0.67],
           [0.71],
           [1.04],
           [0.82],
           [1.32],
           [1.28],
           [0.99],
           [0.54],
           [0.29],
           [0.82],
           [0.68],
           [0.35],
           [0.28],
           [0.21],
           [0.7 ],
           [0.7 ],
           [0.32],
           [0.2 ],
           [0.66],
           [0.72],
           [0.28],
           [1.3 ],
           [1.05],
           [0.56],
           [0.99],
           [0.43],
           [0.28],
           [0.55],
           [0.22],
           [0.61],
           [0.99],
           [1.07],
           [1.  ],
           [0.25],
           [0.39],
           [0.43],
           [0.23],
           [0.35],
           [0.69],
           [0.53],
           [1.01],
           [1.29],
           [0.56],
           [0.71],
           [0.63],
           [1.28],
           [0.28],
           [1.26],
           [1.06],
           [0.5 ],
           [1.08],
           [0.33],
           [0.54],
           [0.65],
           [0.26],
           [1.03],
           [0.54],
           [0.96],
           [1.29],
           [0.9 ],
           [1.07],
           [0.24],
           [1.01],
           [0.27],
           [1.  ],
           [1.01],
           [0.55],
           [1.38],
           [0.69],
           [0.85],
           [1.1 ],
           [1.06],
           [0.56],
           [1.02],
           [0.24],
           [0.7 ],
           [1.13],
           [0.65],
           [1.08],
           [0.69],
           [0.93],
           [1.05],
           [1.32],
           [0.51],
           [0.27],
           [0.63],
           [0.7 ],
           [0.64],
           [1.07],
           [0.34],
           [0.69],
           [0.99],
           [0.42],
           [0.73],
           [0.71],
           [0.66],
           [0.99],
           [0.31],
           [0.24],
           [0.72],
           [1.31],
           [0.54],
           [0.66],
           [0.51],
           [1.1 ],
           [0.66],
           [0.25],
           [0.32],
           [0.69],
           [1.03],
           [0.27],
           [0.26],
           [0.2 ],
           [0.17],
           [1.01],
           [0.69],
           [0.66],
           [1.27],
           [0.63],
           [0.25],
           [0.24],
           [0.22],
           [0.61],
           [1.08],
           [0.62],
           [0.77],
           [0.97],
           [0.72],
           [0.72],
           [0.37],
           [0.66],
           [0.67],
           [0.3 ],
           [1.3 ],
           [0.72],
           [1.  ],
           [0.36],
           [1.3 ],
           [0.98],
           [0.97],
           [1.09],
           [0.98],
           [0.2 ],
           [0.25],
           [0.69],
           [0.99],
           [1.07],
           [1.02],
           [0.49],
           [1.31],
           [0.31],
           [0.22],
           [0.48],
           [0.65],
           [1.07],
           [1.12],
           [0.33],
           [0.17],
           [0.65],
           [0.4 ],
           [0.28],
           [0.99],
           [0.2 ],
           [1.3 ],
           [0.42],
           [0.66],
           [0.54],
           [0.28],
           [0.56],
           [0.71],
           [0.9 ],
           [0.39],
           [0.24],
           [0.61],
           [0.95],
           [0.43],
           [0.25],
           [0.26],
           [0.2 ],
           [0.96],
           [0.22],
           [0.53],
           [0.27],
           [0.69],
           [0.51],
           [1.21],
           [0.98],
           [1.  ],
           [0.49],
           [0.36],
           [0.29],
           [0.5 ],
           [0.47],
           [0.8 ],
           [1.3 ],
           [0.91],
           [1.  ],
           [0.45],
           [1.05],
           [0.36],
           [1.13],
           [1.24],
           [1.31],
           [1.  ],
           [1.31],
           [0.24],
           [0.97],
           [0.88],
           [1.3 ],
           [1.09],
           [0.54],
           [0.56],
           [0.54],
           [0.53],
           [1.3 ],
           [0.5 ]]), 'redshift': 0      1.802616
    1      1.310055
    2      0.473205
    3      0.573827
    4      2.131952
             ...   
    245    0.637105
    246    0.408822
    247    0.250857
    248    1.524013
    249    0.488611
    Name: redshift, Length: 250, dtype: float64, 'distribution_type': array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
           0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
           0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
           0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
           0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
           0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
           0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
           0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
           0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
           0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
           0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
           0, 0, 0, 0, 0, 0, 0, 0])}


Converting an Ensemble output to an array
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The nice thing about the ``Ensemble`` is that you don’t actually need to
access these dictionaries at all. You can just use the ``.pdf()``
method, which calculates the value(s) of the distribution(s) at any
redshift(s) you provide, and works the same for all types of
``Ensemble``. Here we’ll use it to get an array of PDF values at a set
of redshift grid points:

.. code:: ipython3

    # create the points to evaluate the PDFs at 
    output_zgrid = np.linspace(0,3,200) 
    # evaluate all the PDFs at the given redshifts
    output_photoz_pdfvals = estimated_photoz[(3,7)]["output"].pdf(output_zgrid) 
    output_photoz_pdfvals




.. parsed-literal::

    array([[3.10791882e-035, 3.81684755e-034, 4.50187282e-033, ...,
            1.49070049e-093, 2.29502431e-095, 3.39341815e-097],
           [1.91317530e-036, 2.46508861e-035, 3.05044707e-034, ...,
            1.77471500e-093, 2.72915136e-095, 4.03082956e-097],
           [1.11605060e-005, 2.89796259e-005, 7.23161220e-005, ...,
            3.16532381e-139, 1.93768075e-141, 1.13919874e-143],
           ...,
           [1.51385745e-004, 3.44028446e-004, 7.50856784e-004, ...,
            2.80724478e-106, 3.27708341e-108, 3.67407401e-110],
           [1.06267755e-034, 1.27807503e-033, 1.47638110e-032, ...,
            2.39897490e-093, 3.69336816e-095, 5.46100645e-097],
           [1.03156654e-004, 2.34609429e-004, 5.12558802e-004, ...,
            3.29286204e-214, 5.91685581e-217, 1.02108437e-219]],
          shape=(250, 200))



This array now contains the PDF values of the photo-z probability
distributions for each galaxy, where each row is a distribution, and
each column is the value of the distribution at one of the redshift grid
points in ``output_zgrid``.

Now let’s plot some of these estimated photo-z probability
distributions:

.. code:: ipython3

    xvals = np.linspace(0, 3, 200)  # we want to cover the whole available redshift space
    plt.plot(xvals, estimated_photoz[(3, 7)]["output"][0].pdf(xvals), label="(3,7)")
    plt.plot(xvals, estimated_photoz[(2, 6)]["output"][0].pdf(xvals), label="(2,6)")
    plt.plot(xvals, estimated_photoz[(2, 8)]["output"][0].pdf(xvals), label="(2,8)")
    plt.plot(xvals, estimated_photoz[(4, 9)]["output"][0].pdf(xvals), label="(4,9)")
    
    plt.legend(loc="best", title="(min,max) neighbours")
    plt.xlabel("redshift")
    plt.ylabel("p(z)")




.. parsed-literal::

    Text(0, 0.5, 'p(z)')




.. image:: Estimating_Redshifts_and_Comparing_Results_for_Different_Parameters_files/Estimating_Redshifts_and_Comparing_Results_for_Different_Parameters_69_1.png


You can see that the distributions are all quite similar to each other.
Some of the runs have little to no difference in their photometric
redshift distribution for this galaxy, and any differences that do exist
are typically small. This makes sense, since the algorithm is averaging
out a set of neighbours, and one more or less shouldn’t significantly
change that for each individual galaxy.

Now let’s summarize these distributions, so we can get a sense of how
the whole distribution of redshift distributions changes with the
different parameters. There are a number of summarizing algorithms. Here
we’ll use two of the most basic:

1. `Point Estimate
   Histogram <https://rail-hub.readthedocs.io/en/latest/source/rail_stages/estimation.html#point-estimate-histogram>`__:
   This algorithm creates a histogram of all the point estimates of the
   photometric redshifts. By default, the point estimate used is
   ``zmode``, which is usually found in the ancillary dictionary of the
   distributions.
2. `Naive
   Stacking <https://rail-hub.readthedocs.io/en/latest/source/rail_stages/estimation.html#naive-stacking>`__:
   This algorithm stacks the PDFs of the estimated photometric redshifts
   together and normalizes the stacked distribution.

.. code:: ipython3

    naive_dict = {}
    point_est_dict = {}
    
    for nb_min, nb_max in nb_params:
        # summarize the distributions using point estimate and naive stack summarizers
        point_estimate_ens = ri.estimation.algos.point_est_hist.point_est_hist_summarizer(
            input_data=estimated_photoz[(nb_min, nb_max)]["output"]
        )
        point_est_dict[(nb_min, nb_max)] = point_estimate_ens
        naive_stack_ens = ri.estimation.algos.naive_stack.naive_stack_summarizer(
            input_data=estimated_photoz[(nb_min, nb_max)]["output"]
        )
        naive_dict[(nb_min, nb_max)] = naive_stack_ens


.. parsed-literal::

    [2m2026-12-09 18:41:26[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, PointEstHistSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:41:26[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 250[0m


.. parsed-literal::

    [2m2026-12-09 18:41:26[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, PointEstHistSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:41:26[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_NZ: inprogress_single_NZ.hdf5, PointEstHistSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:41:26[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, NaiveStackSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:41:26[0m [[32m[1minfo     [0m] [1mProcess 0 running summarizer on chunk 0 - 250[0m


.. parsed-literal::

    [2m2026-12-09 18:41:26[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, NaiveStackSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:41:26[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_NZ: inprogress_single_NZ.hdf5, NaiveStackSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:41:26[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, PointEstHistSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:41:26[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 250[0m


.. parsed-literal::

    [2m2026-12-09 18:41:27[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, PointEstHistSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:41:27[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_NZ: inprogress_single_NZ.hdf5, PointEstHistSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:41:27[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, NaiveStackSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:41:27[0m [[32m[1minfo     [0m] [1mProcess 0 running summarizer on chunk 0 - 250[0m


.. parsed-literal::

    [2m2026-12-09 18:41:27[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, NaiveStackSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:41:27[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_NZ: inprogress_single_NZ.hdf5, NaiveStackSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:41:27[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, PointEstHistSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:41:27[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 250[0m


.. parsed-literal::

    [2m2026-12-09 18:41:27[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, PointEstHistSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:41:27[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_NZ: inprogress_single_NZ.hdf5, PointEstHistSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:41:27[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, NaiveStackSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:41:27[0m [[32m[1minfo     [0m] [1mProcess 0 running summarizer on chunk 0 - 250[0m


.. parsed-literal::

    [2m2026-12-09 18:41:27[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, NaiveStackSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:41:27[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_NZ: inprogress_single_NZ.hdf5, NaiveStackSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:41:27[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, PointEstHistSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:41:27[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 250[0m


.. parsed-literal::

    [2m2026-12-09 18:41:27[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, PointEstHistSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:41:27[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_NZ: inprogress_single_NZ.hdf5, PointEstHistSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:41:27[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, NaiveStackSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:41:27[0m [[32m[1minfo     [0m] [1mProcess 0 running summarizer on chunk 0 - 250[0m


.. parsed-literal::

    [2m2026-12-09 18:41:27[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, NaiveStackSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:41:27[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_NZ: inprogress_single_NZ.hdf5, NaiveStackSummarizer[0m


Now let’s take a look at the output dictionaries for both these
functions for one of the distributions:

.. code:: ipython3

    print(point_est_dict[(3, 7)])
    print(naive_dict[(3, 7)])


.. parsed-literal::

    {'output': Ensemble(the_class=hist,shape=(1000, 301)), 'single_NZ': Ensemble(the_class=hist,shape=(1, 301))}
    {'output': Ensemble(the_class=interp,shape=(1000, 302)), 'single_NZ': Ensemble(the_class=interp,shape=(1, 302))}


These functions output ``Ensembles``, just like the KNN estimation
algorithm. However, they output two separate ``Ensembles``: the
‘single_NZ’ one contains just one distribution, the actual stacked
distribution that has been created. The ‘output’ one contains a number
of bootstrapped distributions, to make further analysis easier.

We’re going to focus on the ‘single_NZ’ distribution here. We’ll start
by plotting the point estimate summarized distributions for all of the
runs, which are histograms:

.. code:: ipython3

    # get bin centers and widths
    bin_width = (
        point_est_dict[(3, 7)]["single_NZ"].metadata["bins"][1]
        - point_est_dict[(3, 7)]["single_NZ"].metadata["bins"][0]
    )
    bin_centers = (
        point_est_dict[(3, 7)]["single_NZ"].metadata["bins"][:-1]
        + point_est_dict[(3, 7)]["single_NZ"].metadata["bins"][1:]
    ) / 2
    
    # plot both histograms to compare
    plt.bar(
        bin_centers,
        point_est_dict[(3, 7)]["single_NZ"].objdata["pdfs"],
        width=bin_width,
        alpha=0.7,
        label="(3,7)",
    )
    plt.bar(
        bin_centers,
        point_est_dict[(2, 6)]["single_NZ"].objdata["pdfs"],
        width=bin_width,
        alpha=0.7,
        label="(2,6)",
    )
    plt.bar(
        bin_centers,
        point_est_dict[(2, 8)]["single_NZ"].objdata["pdfs"],
        width=bin_width,
        alpha=0.7,
        label="(2,8)",
    )
    plt.bar(
        bin_centers,
        point_est_dict[(4, 9)]["single_NZ"].objdata["pdfs"],
        width=bin_width,
        alpha=0.7,
        label="(4,9)",
    )
    
    plt.legend(loc="best", title="(min, max) neighbours")
    plt.xlabel("redshift")
    plt.ylabel("N(z)")




.. parsed-literal::

    Text(0, 0.5, 'N(z)')




.. image:: Estimating_Redshifts_and_Comparing_Results_for_Different_Parameters_files/Estimating_Redshifts_and_Comparing_Results_for_Different_Parameters_76_1.png


You can see that the distributions are not all the same, but the
variations that do exist are small.

Let’s plot the summarized distributions from the Naive Stacking
algorithm, which are smoothed distributions since it stacked the actual
distributions instead of point estimates:

.. code:: ipython3

    # Plot of naive stack summarized distribution
    plt.plot(
        naive_dict[(3, 7)]["single_NZ"].metadata["xvals"],
        naive_dict[(3, 7)]["single_NZ"].objdata["yvals"],
        label="(3,7)",
    )
    plt.plot(
        naive_dict[(2, 6)]["single_NZ"].metadata["xvals"],
        naive_dict[(2, 6)]["single_NZ"].objdata["yvals"],
        label="(2,6)",
    )
    plt.plot(
        naive_dict[(2, 8)]["single_NZ"].metadata["xvals"],
        naive_dict[(2, 8)]["single_NZ"].objdata["yvals"],
        label="(2,8)",
    )
    plt.plot(
        naive_dict[(4, 9)]["single_NZ"].metadata["xvals"],
        naive_dict[(4, 9)]["single_NZ"].objdata["yvals"],
        label="(4,9)",
    )
    
    plt.legend(loc="best", title="(min, max) neighbours")
    plt.xlabel("redshift")
    plt.ylabel("N(z)")




.. parsed-literal::

    Text(0, 0.5, 'N(z)')




.. image:: Estimating_Redshifts_and_Comparing_Results_for_Different_Parameters_files/Estimating_Redshifts_and_Comparing_Results_for_Different_Parameters_78_1.png


Similar to the histograms above, the summarized distributions of all the
galaxy photometric redshift probability density functions have some
slight differences but are overall quite similar.

4. Use the ``Evaluator`` stage to calculate some metrics
--------------------------------------------------------

Now that we have a sense of how the distributions of the estimated
photometric redshift probability distributions differ, let’s get a
little more technical. We’ll use the `evaluation
stage <https://rail-hub.readthedocs.io/en/latest/source/rail_stages/creation.html>`__
to calculate some metrics for each of the distributions of redshifts.
For a more detailed look at the available metrics and how to use them,
take a look at the ``Evaluation_by_Type.ipynb`` notebook.

| Here are the metrics we’ll calculate: 1. The `Brier
  score <https://en.wikipedia.org/wiki/Brier_score>`__, which assesses
  the accuracy of probabilistic predictions. The lower the score, the
  better the predictions.
| 2. The `Conditional Density Estimation
  loss <https://vitaliset.github.io/conditional-density-estimation/>`__,
  which is the averaged squared loss between the true and predicted
  conditional probability density functions. The lower the score, the
  better the predicted probability density, in this case, the
  photometric redshift distributions.

For the evaluation metrics, in general we need the estimated redshift
distributions, and the actual redshifts – these are the pre-degradation
redshifts from our initially sampled distribution.

.. code:: ipython3

    eval_dict = {}
    
    for nb_min, nb_max in nb_params:
        ### Evaluate the results
        evaluator_stage_dict = dict(
            metrics=["cdeloss", "brier"],
            _random_state=None,
            metric_config={
                # the limits of the redshifts to evaluate the distributions on
                "brier": {"limits": (0, 3.1)},
            },
        )
    
        the_eval = ri.evaluation.dist_to_point_evaluator.dist_to_point_evaluator(
            data=estimated_photoz[(nb_min, nb_max)]["output"],
            truth=targ_data_orig["output"],
            **evaluator_stage_dict,
            hdf5_groupname="",
        )
    
        # put the evaluation results in a dictionary so we have them
        eval_dict[(nb_min, nb_max)] = the_eval


.. parsed-literal::

    [2m2026-12-09 18:41:28[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:41:28[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  truth:      redshift  mag_u_lsst  mag_g_lsst  mag_r_lsst  mag_i_lsst  mag_z_lsst  \
    0    1.802616   25.420626   25.157070   24.850704   24.554081   24.002577   
    1    1.310055   25.007792   24.303117   23.513295   22.871765   22.347433   
    2    0.473205   29.019282   27.442580   26.067525   25.519372   25.278376   
    3    0.573827   27.192757   26.466047   25.497329   24.982187   24.846197   
    4    2.131952   30.509534   28.597006   27.712193   27.430240   26.944298   
    ..        ...         ...         ...         ...         ...         ...   
    245  0.637105   26.847383   25.994542   25.013356   24.369012   24.203769   
    246  0.408822   26.288686   24.054782   22.588289   21.907757   21.502190   
    247  0.250857   24.299867   22.471783   21.362373   20.942027   20.748945   
    248  1.524013   27.766550   26.601617   26.033352   25.293607   24.876583   
    249  0.488611   23.545118   21.858448   20.463464   19.885202   19.673092   
    
         mag_y_lsst  
    0     23.646318  
    1     21.701475  
    2     25.023485  
    3     24.663039  
    4     26.452050  
    ..          ...  
    245   24.038644  
    246   21.391698  
    247   20.677822  
    248   24.195006  
    249   19.512019  
    
    [250 rows x 7 columns], DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:41:28[0m [[32m[1minfo     [0m] [1mRequested metrics: ['cdeloss', 'brier'][0m


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    [2m2026-12-09 18:41:28[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:41:28[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  summary: inprogress_summary.hdf5, DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:41:28[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_distribution_summary: inprogress_single_distribution_summary.hdf5, DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:41:28[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:41:28[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  truth:      redshift  mag_u_lsst  mag_g_lsst  mag_r_lsst  mag_i_lsst  mag_z_lsst  \
    0    1.802616   25.420626   25.157070   24.850704   24.554081   24.002577   
    1    1.310055   25.007792   24.303117   23.513295   22.871765   22.347433   
    2    0.473205   29.019282   27.442580   26.067525   25.519372   25.278376   
    3    0.573827   27.192757   26.466047   25.497329   24.982187   24.846197   
    4    2.131952   30.509534   28.597006   27.712193   27.430240   26.944298   
    ..        ...         ...         ...         ...         ...         ...   
    245  0.637105   26.847383   25.994542   25.013356   24.369012   24.203769   
    246  0.408822   26.288686   24.054782   22.588289   21.907757   21.502190   
    247  0.250857   24.299867   22.471783   21.362373   20.942027   20.748945   
    248  1.524013   27.766550   26.601617   26.033352   25.293607   24.876583   
    249  0.488611   23.545118   21.858448   20.463464   19.885202   19.673092   
    
         mag_y_lsst  
    0     23.646318  
    1     21.701475  
    2     25.023485  
    3     24.663039  
    4     26.452050  
    ..          ...  
    245   24.038644  
    246   21.391698  
    247   20.677822  
    248   24.195006  
    249   19.512019  
    
    [250 rows x 7 columns], DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:41:28[0m [[32m[1minfo     [0m] [1mRequested metrics: ['cdeloss', 'brier'][0m


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    [2m2026-12-09 18:41:28[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:41:28[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  summary: inprogress_summary.hdf5, DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:41:28[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_distribution_summary: inprogress_single_distribution_summary.hdf5, DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:41:28[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:41:28[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  truth:      redshift  mag_u_lsst  mag_g_lsst  mag_r_lsst  mag_i_lsst  mag_z_lsst  \
    0    1.802616   25.420626   25.157070   24.850704   24.554081   24.002577   
    1    1.310055   25.007792   24.303117   23.513295   22.871765   22.347433   
    2    0.473205   29.019282   27.442580   26.067525   25.519372   25.278376   
    3    0.573827   27.192757   26.466047   25.497329   24.982187   24.846197   
    4    2.131952   30.509534   28.597006   27.712193   27.430240   26.944298   
    ..        ...         ...         ...         ...         ...         ...   
    245  0.637105   26.847383   25.994542   25.013356   24.369012   24.203769   
    246  0.408822   26.288686   24.054782   22.588289   21.907757   21.502190   
    247  0.250857   24.299867   22.471783   21.362373   20.942027   20.748945   
    248  1.524013   27.766550   26.601617   26.033352   25.293607   24.876583   
    249  0.488611   23.545118   21.858448   20.463464   19.885202   19.673092   
    
         mag_y_lsst  
    0     23.646318  
    1     21.701475  
    2     25.023485  
    3     24.663039  
    4     26.452050  
    ..          ...  
    245   24.038644  
    246   21.391698  
    247   20.677822  
    248   24.195006  
    249   19.512019  
    
    [250 rows x 7 columns], DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:41:28[0m [[32m[1minfo     [0m] [1mRequested metrics: ['cdeloss', 'brier'][0m


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    [2m2026-12-09 18:41:28[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:41:28[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  summary: inprogress_summary.hdf5, DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:41:28[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_distribution_summary: inprogress_single_distribution_summary.hdf5, DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:41:28[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:41:28[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  truth:      redshift  mag_u_lsst  mag_g_lsst  mag_r_lsst  mag_i_lsst  mag_z_lsst  \
    0    1.802616   25.420626   25.157070   24.850704   24.554081   24.002577   
    1    1.310055   25.007792   24.303117   23.513295   22.871765   22.347433   
    2    0.473205   29.019282   27.442580   26.067525   25.519372   25.278376   
    3    0.573827   27.192757   26.466047   25.497329   24.982187   24.846197   
    4    2.131952   30.509534   28.597006   27.712193   27.430240   26.944298   
    ..        ...         ...         ...         ...         ...         ...   
    245  0.637105   26.847383   25.994542   25.013356   24.369012   24.203769   
    246  0.408822   26.288686   24.054782   22.588289   21.907757   21.502190   
    247  0.250857   24.299867   22.471783   21.362373   20.942027   20.748945   
    248  1.524013   27.766550   26.601617   26.033352   25.293607   24.876583   
    249  0.488611   23.545118   21.858448   20.463464   19.885202   19.673092   
    
         mag_y_lsst  
    0     23.646318  
    1     21.701475  
    2     25.023485  
    3     24.663039  
    4     26.452050  
    ..          ...  
    245   24.038644  
    246   21.391698  
    247   20.677822  
    248   24.195006  
    249   19.512019  
    
    [250 rows x 7 columns], DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:41:28[0m [[32m[1minfo     [0m] [1mRequested metrics: ['cdeloss', 'brier'][0m


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    [2m2026-12-09 18:41:28[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:41:28[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  summary: inprogress_summary.hdf5, DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:41:28[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_distribution_summary: inprogress_single_distribution_summary.hdf5, DistToPointEvaluator[0m


Now let’s take a look at the metrics we calculated, and compare them.
The code below just selects the one dictionary output per run that we
want to look at, to make the dictionary a little easier to read.

.. code:: ipython3

    results_dict = {key: val["summary"] for key, val in eval_dict.items()}
    
    print(results_dict)


.. parsed-literal::

    {(3, 7): {'cdeloss': array([-1.07874225]), 'brier': array([191.3733684])}, (2, 6): {'cdeloss': array([-1.07874225]), 'brier': array([191.3733684])}, (2, 8): {'cdeloss': array([-1.07874225]), 'brier': array([191.3733684])}, (4, 9): {'cdeloss': array([-1.07874225]), 'brier': array([191.3733684])}}


We can see that the metrics are actually quite similar across most of
the runs. Typically, when there is a variation it’s because the actual
number of neighbours chosen is different. This doesn’t always happen
just because you change the limits, hence the lack of variation across
some of these runs. As mentioned above, smaller metrics are better – in
the case of CDE loss that can mean more negative. So those that have the
lower CDE loss and Brier scores are the runs that are better estimates

5. Using multiprocessing
------------------------

Let’s say we wanted to do the same as above but with a lot more
parameters. We can use the python
```multiprocessing`` <https://docs.python.org/3/library/multiprocessing.html#module-multiprocessing>`__
module to run the whole loop concurrently, and speed up the process a
little. To do this, we need to turn our loop above into its own
function, which takes a the tuple of parameters as an input, and outputs
the data that we want to keep.

.. code:: ipython3

    def estimate_photoz(nb_lims):
        """A function to estimate photo-zs using the KNN algorithm, given a minimum
        and maximum number of nearest neighbours. It will then evaluate the performance"""
    
        # train the informer
        inform_knn = ri.estimation.algos.k_nearneigh.k_near_neigh_informer(
            training_data=calib_data["output"],
            nondetect_val=np.nan,
            model="bpz.pkl",
            hdf5_groupname="",
            nneigh_min=nb_lims[0],
            nneigh_max=nb_lims[1],
        )
        # estimate redshifts
        knn_estimated = ri.estimation.algos.k_nearneigh.k_near_neigh_estimator(
            input_data=targ_data["output"],
            model=inform_knn["model"],
            nondetect_val=np.nan,
            hdf5_groupname="",
        )
    
        ### Evaluate the results
        evaluator_stage_dict = dict(
            metrics=["cdeloss", "brier"],
            _random_state=None,
            metric_config={
                "brier": {"limits": (0, 3.1)},
            },
        )
    
        the_eval = ri.evaluation.dist_to_point_evaluator.dist_to_point_evaluator(
            data=knn_estimated["output"],
            truth=targ_data_orig["output"],
            **evaluator_stage_dict,
            hdf5_groupname="",
        )
    
        # summarize the distributions using point estimate and naive stack summarizers
        point_estimate_ens = ri.estimation.algos.point_est_hist.point_est_hist_summarizer(
            input_data=knn_estimated["output"]
        )
        naive_stack_ens = ri.estimation.algos.naive_stack.naive_stack_summarizer(
            input_data=knn_estimated["output"]
        )
    
        return nb_lims, the_eval, point_estimate_ens, naive_stack_ens

Now we need to set up the parameters that we’ll be iterating over –
we’ll add another four sets of limits to iterate over, with a larger
range of possible neighbours, to slow it down a bit. We also need to set
up the dictionaries for all the outputs we’ll be storing. We’ll just
store the summarized distributions and evaluator results here, since
we’re looking for the differences, not the actual redshifts.

.. code:: ipython3

    from multiprocessing.pool import ThreadPool
    
    # set up parameters to iterate over and dictionaries to store data
    nb_params = [(3, 7), (2, 6), (2, 8), (4, 9), (5, 10), (1, 9), (2, 9), (3, 10)]
    eval_dict_lg = {}
    naive_dict_lg = {}
    point_est_dict_lg = {}

Now let’s actually run our loop.

We’re going to capture the output into the ``iter_out_2`` variable using
the ``%%capture`` magic command, since running it with this many
parameters is going to produce more output than we really need. The
``%%timeit -o`` magic command times how long the cell takes to run, and
stores that result in ``iter_out_2``.

The ``ThreadPool`` class takes the number of processes to use as a
parameter, and lets us use the
```imap_unordered`` <https://docs.python.org/3/library/multiprocessing.html#multiprocessing.pool.Pool.imap_unordered>`__
utility that accepts the function we’d like to run, as well as the
parameters to run it on. Calling ``imap_unordered(func, [a, b, c])``
returns the iterable ``[func(a), func(b), func(c)]`` – though the
ordering of the result is not guaranteed.

We’ll try the parallelization with 2 cores first and see how fast it is:

.. code:: ipython3

    %%capture iter_out_2
    %%timeit -o
    pool = ThreadPool(2) # use 2 cores
    for result in pool.imap_unordered(estimate_photoz, nb_params):
        # store the outputs in the dictionaries
        eval_dict_lg[result[0]] = result[1]
        point_est_dict_lg[result[0]] = result[2]
        naive_dict_lg[result[0]] = result[3]


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. code:: ipython3

    # print out the first entry of iter_out_2, which is the %%timeit result, stored with the -o option
    iter_out_2.outputs[0]




.. parsed-literal::

    <TimeitResult : 4.72 s +- 34 ms per loop (mean +- std. dev. of 7 runs, 1 loop each)>



If you want to take a look at the code output, you can do so by
uncommenting the line below.

.. code:: ipython3

    # show the entire captured output
    # iter_out_2.show()

Now let’s try re-running on the same set of parameters, but this time
with four cores. We’ll time this and compare it with the time it took
with two cores. As before, we need to set up some dictionaries to store
the data in:

.. code:: ipython3

    eval_dict_lg_2 = {}
    naive_dict_lg_2 = {}
    point_est_dict_lg_2 = {}

.. code:: ipython3

    %%capture iter_out_4
    %%timeit -o
    pool = ThreadPool(4) # use 4 cores
    for result in pool.imap_unordered(estimate_photoz, nb_params):
        eval_dict_lg_2[result[0]] = result[1]
        point_est_dict_lg_2[result[0]] = result[2]
        naive_dict_lg_2[result[0]] = result[3]


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. code:: ipython3

    iter_out_4.outputs[0]




.. parsed-literal::

    <TimeitResult : 4.82 s +- 25.5 ms per loop (mean +- std. dev. of 7 runs, 1 loop each)>



We can see it’s actually faster with two cores than four, just because
the overhead of assigning the work to each core is still dominating over
the actual work being done. If given a larger parameter set, or more
data, then the four core parallelization may be worth it.

Comparing results
~~~~~~~~~~~~~~~~~

We can use the dictionaries of data we stored to compare the results
we’ve gotten. We’ll follow the same method as above, so see there for
more explanation if needed.

First we’ll take a look at the dictionary of evaluation metrics we
calculated, and compare the results for the different parameters:

.. code:: ipython3

    results_dict_lg = {key: val["summary"] for key, val in eval_dict_lg.items()}
    
    print(results_dict_lg)


.. parsed-literal::

    {(2, 6): {'cdeloss': array([-1.07874225]), 'brier': array([191.3733684])}, (3, 7): {'cdeloss': array([-1.07874225]), 'brier': array([191.3733684])}, (2, 8): {'cdeloss': array([-1.07874225]), 'brier': array([191.3733684])}, (4, 9): {'cdeloss': array([-1.07874225]), 'brier': array([191.3733684])}, (5, 10): {'cdeloss': array([-1.07874225]), 'brier': array([191.3733684])}, (1, 9): {'cdeloss': array([-1.07874225]), 'brier': array([191.3733684])}, (2, 9): {'cdeloss': array([-1.07874225]), 'brier': array([191.3733684])}, (3, 10): {'cdeloss': array([-1.07874225]), 'brier': array([191.3733684])}}


We can see that as before, most of the distributions have similar
metrics. Let’s plot the summarized distributions of redshift estimates
from two different runs with different evalutation metrics to see how
the differences have manifested:

.. code:: ipython3

    # Plot of naive stack summarized distribution
    plt.plot(
        naive_dict_lg[(3, 7)]["single_NZ"].metadata["xvals"],
        naive_dict_lg[(3, 7)]["single_NZ"].objdata["yvals"],
        label="(3,7)",
    )
    plt.plot(
        naive_dict_lg[(5, 10)]["single_NZ"].metadata["xvals"],
        naive_dict_lg[(5, 10)]["single_NZ"].objdata["yvals"],
        label="(5,10)",
    )
    
    plt.legend(loc="best", title="(min, max) neighbours")
    plt.xlabel("redshift")
    plt.ylabel("p(z)")




.. parsed-literal::

    Text(0, 0.5, 'p(z)')




.. image:: Estimating_Redshifts_and_Comparing_Results_for_Different_Parameters_files/Estimating_Redshifts_and_Comparing_Results_for_Different_Parameters_102_1.png


As expected, the differences are relatively small, since the differences
in the evaluation metrics are relatively small.

Next Steps
----------

This is clearly a toy problem with a small number of galaxies, but
presumably you may want to do something similar with a larger dataset
and a more intensive algorithm. If you are planning to use very large
datasets, we recommend running using a pipeline instead of the
interactive notebook method (see instructions
`here <https://rail-hub.readthedocs.io/en/latest/source/user_guide/pipeline_usage.html>`__).
This method is made for production-level use, and so should be able to
operate more efficiently.

If you’d like to explore a little more with RAIL, we recommend taking a
look at the
`Exploring_the_Effects_of_Degraders <https://rail-hub.readthedocs.io/projects/rail-notebooks/en/latest/interactive_examples/rendered/creation_examples/Exploring_the_Effects_of_Degraders.html>`__
notebook, which takes a more in-depth look at the creation of datasets
and the effect the training data set has on the estimated redshift
distributions.
