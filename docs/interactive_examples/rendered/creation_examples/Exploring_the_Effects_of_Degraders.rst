Exploring the Effects of Different Degraders on Estimated Redshifts
===================================================================

**Authors:** Jennifer Scora, Mubdi Rahman

**Last run successfully:** Feb 9, 2026

Thanks to Matteo Moretti and Biprateep Dey for inspiring the use case.

In this notebook, we’ll explore how to create simulated datasets with
the `RAIL creation
stage <https://rail-hub.readthedocs.io/en/latest/source/rail_stages/creation.html>`__,
in particular focusing on how data sets created using different
degradation algorithms can affect the calibration of models to estimate
photometric redshifts (photo-zs). Here “degradation” algorithms refer to
any algorithms applied to alter the “true” sample, for example to add
biases or cuts.

Here are the main steps we’ll be following:

1. Simulating galaxies with photometric data and redshifts
2. “Degrading” photometry and redshift information to create different
   calibration data
3. Calibrating the photometric redshift algorithms with the differently
   degraded data
4. Estimating the photometric redshifts of a set of target galaxies
   using the calibrated models
5. Seeing how the algorithm calibration affected the output redshift
   distributions

1. Simulating galaxies with photometric data and redshifts
----------------------------------------------------------

In this step we want to create the data sets of galaxy magnitudes and
corresponding redshifts that we will use to calibrate and estimate
photometric redshifts. We use the `PZflow
algorithm <https://rail-hub.readthedocs.io/en/latarget/source/rail_stages/creation.html#pzflow-engine>`__
to generate our model, which is a machine learning package that we’re
going to use in this context to model galaxies. Then we sample two data
sets from the model, a calibration dataset and a target dataset. The
calibration data set will be used to calibrate our models, and the
target data set is the data we will get photo-z estimates for. These
data sets will be considered our “true” data, which means they contain
the “real” redshifts before we have made any alterations to make the
data more realistic.

Set up
~~~~~~

Let’s start by importing the packages we’ll need to create and analyze
the data sets.

.. code:: ipython3

    import rail.interactive as ri
    import numpy as np
    from pzflow.examples import get_galaxy_data
    
    # for plotting
    import matplotlib.pyplot as plt
    
    %matplotlib inline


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


We need to set up some column name dictionaries, as the expected column
names vary between some of the codes. In order to handle this, we can
pass in dictionaries of expected column names and the column name that
exists in the input data (``band_dict`` and ``rename_dict`` below). In
this notebook, we are using bands ugrizy, and each band will have a name
‘mag_u_lsst’, for example, with the error column name being
‘mag_err_u_lsst’.

The initial data we pull from our model won’t have any associated
errors. Those will be created when we degrade the datasets, but the
error columns will need to be renamed with the ``rename_dict`` later on.

.. code:: ipython3

    bands = ["u", "g", "r", "i", "z", "y"]
    band_dict = {band: f"mag_{band}_lsst" for band in bands}
    rename_dict = {f"mag_{band}_lsst_err": f"mag_err_{band}_lsst" for band in bands}

In order to generate the model with PZflow, we need to grab some sample
data to base the model off of. This sample data is only used to create
the model, and is seperate from the calibration and target data we’ll
get from the model later. We’ll rename the band columns in this data
table to match our desired band names as discussed above, using
``band_dict``. We can check that our columns have been renamed
appropriately by printing out the first few lines of the table:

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
magnitude. We’re passing in the default value here just so you can see
how it works. - **num_training_epochs (optional):** By default 30, here
we’re doing fewer so that it doesn’t take as long.

**NOTE:** This calibration may take a while depending on your setup.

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

    [2m2026-12-09 18:33:23[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, FlowModeler[0m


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
    [2m2026-12-09 18:34:27[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: inprogress_model.pkl, FlowModeler[0m


Now we’ll use the flow to produce some synthetic data for our
calibration data set and target data set. Since this is a test we’ll
create some small datasets, with 600 galaxies for this sample, so we’ll
pass in the argument: ``n_samples = 600``. We’ll also use a specific
seed for each one to ensure they’re reproducible but different from each
other.

**Note that when we pass the model to this function, we don’t pass the
dictionary, but the actual model object. This is true of all the
interactive functions.**

.. code:: ipython3

    # get sample calibration and target data sets
    calib_data_orig = ri.creation.engines.flowEngine.flow_creator(
        n_samples=600, model=flow_model["model"], seed=1235
    )
    targ_data_orig = ri.creation.engines.flowEngine.flow_creator(
        model=flow_model["model"], n_samples=600, seed=1234
    )


.. parsed-literal::

    [2m2026-12-09 18:34:27[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: <pzflow.flow.Flow object at 0x381d452b0>, FlowCreator[0m


.. parsed-literal::

    [2m2026-12-09 18:34:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, FlowCreator[0m


.. parsed-literal::

    [2m2026-12-09 18:34:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: <pzflow.flow.Flow object at 0x381d452b0>, FlowCreator[0m


.. parsed-literal::

    [2m2026-12-09 18:34:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, FlowCreator[0m


Let’s plot these data sets to check that they are in fact different:

.. code:: ipython3

    hist_options = {"bins": np.linspace(0, 3, 30), "histtype": "stepfilled", "alpha": 0.5}
    
    plt.hist(calib_data_orig["output"]["redshift"], label="calibration", **hist_options)
    plt.hist(targ_data_orig["output"]["redshift"], label="target", **hist_options)
    plt.legend(loc="best")
    plt.xlabel("redshift")
    plt.ylabel("number of galaxies")




.. parsed-literal::

    Text(0, 0.5, 'number of galaxies')




.. image:: Exploring_the_Effects_of_Degraders_files/Exploring_the_Effects_of_Degraders_17_1.png


2. “Degrading” photometry and redshift information to create different calibration data
---------------------------------------------------------------------------------------

The goal of this step is to create a bunch of realistic galaxy
observations that have been degraded in a variety of ways that we’re
going to use as calibration sets for our favourite photometric redshift
algorithm, and to degrade one target data set we want to use to get
estimated redshifts.

So in this step, we’re going to create four different calibration data
sets, where each data set has had one more degrader applied. Thus, the
fourth data has all four degraders applied, while the first only has one
applied. We’ll also create a set of target data will all of the same
four degradations applied, such that the target data should most closely
resemble the most degraded calibration data set.

The degraders we’ll be using, in order, are:

1. ``lsst_error_model`` to add photometric errors that are modelled
   based on the Vera Rubin telescope
2. ``inv_redshift_incompleteness`` to mimic redshift dependent
   incompleteness
3. ``line_confusion`` to simulate the effect of misidentified lines
4. ``quantity_cut`` mimics a band-dependent brightness cut

1. LSST Error Model
~~~~~~~~~~~~~~~~~~~

This method adds photometric errors, non-detections and extended source
errors that are modelled based on the Vera Rubin telescope. We’re going
to apply it to both calibration and target data sets. Once again, we’re
supplying different seeds to ensure the results are reproducible and
different from each other. We need to supply the ``band_dict`` we
created earlier, which tells the code what the band column names should
be. We are also supplying ``ndFlag=np.nan``, which just tells the code
to make non-detections ``np.nan`` in the output.

.. code:: ipython3

    # calibration data
    calib_data_photerrs = ri.creation.degraders.photometric_errors.lsst_error_model(
        sample=calib_data_orig["output"], seed=66, renameDict=band_dict, ndFlag=np.nan
    )
    
    # target data set
    targ_data_photerrs = ri.creation.degraders.photometric_errors.lsst_error_model(
        sample=targ_data_orig["output"], seed=66, renameDict=band_dict, ndFlag=np.nan
    )


.. parsed-literal::

    [2m2026-12-09 18:34:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, LSSTErrorModel[0m


.. parsed-literal::

    [2m2026-12-09 18:34:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, LSSTErrorModel[0m


.. parsed-literal::

    [2m2026-12-09 18:34:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, LSSTErrorModel[0m


.. parsed-literal::

    [2m2026-12-09 18:34:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, LSSTErrorModel[0m


.. code:: ipython3

    # let's see what the output looks like
    calib_data_photerrs["output"].head()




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



You can see that error columns have been added in for each of the
magnitude columns.

Now let’s take a look at what’s happened to the magnitudes. Below we’ll
plot the u-band magnitudes before and after running the degrader. You
can see that the higher magnitude objects now have a much wider variance
in magnitude compared to their initial magnitudes, but at lower
magnitudes they’ve remained similar:

.. code:: ipython3

    # we have to set the range because there are nans in the new dataset with errors, which messes up plt.hist2d
    range = [
        [
            np.min(calib_data_orig["output"]["mag_u_lsst"]),
            np.max(calib_data_orig["output"]["mag_u_lsst"]),
        ],
        [
            np.min(calib_data_photerrs["output"]["mag_u_lsst"]),
            np.max(calib_data_photerrs["output"]["mag_u_lsst"]),
        ],
    ]
    plt.hist2d(
        calib_data_orig["output"]["mag_u_lsst"],
        calib_data_photerrs["output"]["mag_u_lsst"],
        range=range,
        bins=20,
        cmap="viridis",
    )
    plt.xlabel("original u-band magnitude")
    plt.ylabel("new u-band magnitude")
    plt.colorbar(label="number of galaxies")




.. parsed-literal::

    <matplotlib.colorbar.Colorbar at 0x385ad56a0>




.. image:: Exploring_the_Effects_of_Degraders_files/Exploring_the_Effects_of_Degraders_23_1.png


You can make this plot for all the other magnitudes if you’d like.

2. Redshift Incompleteness
~~~~~~~~~~~~~~~~~~~~~~~~~~

This method applies a selection function, which keeps galaxies with
probability

:math:`p_{\text{keep}}(z) = \min(1, \frac{z_p}{z})`,

where :math:`z_p` is the ‘’pivot’’ redshift. We’ll use
:math:`z_p = 1.0`.

**NOTE**:

As you’ll see later with the evaluators, they’ll require the samples
that we want to compare to be the same length. But if you’ve removed
galaxies due to incompleteness, they won’t inherently be the same
length. So instead, what we’re going to do is flag those galaxies that
are removed.

To do this, we can use the parameter ``drop_rows=False``. This will
return a data table of the same length as before, with a “flag” column
that identifies which galaxies are to be kept, and which are to be
dropped.

.. code:: ipython3

    # calibration data set
    calib_data_inc = (
        ri.creation.degraders.spectroscopic_degraders.inv_redshift_incompleteness(
            sample=calib_data_photerrs["output"], pivot_redshift=1.0
        )
    )
    
    # target data set - use drop_rows to ensure it's the same length
    targ_data_inc = (
        ri.creation.degraders.spectroscopic_degraders.inv_redshift_incompleteness(
            sample=targ_data_photerrs["output"], pivot_redshift=1.0, drop_rows=False
        )
    )
    targ_data_inc["output"]  # look at the output


.. parsed-literal::

    [2m2026-12-09 18:34:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, InvRedshiftIncompleteness[0m


.. parsed-literal::

    [2m2026-12-09 18:34:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, InvRedshiftIncompleteness[0m


.. parsed-literal::

    [2m2026-12-09 18:34:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, InvRedshiftIncompleteness[0m


.. parsed-literal::

    [2m2026-12-09 18:34:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, InvRedshiftIncompleteness[0m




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
          <th>flag</th>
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
          <td>False</td>
          <td>1.802616</td>
          <td>25.333682</td>
          <td>0.144451</td>
          <td>25.180748</td>
          <td>0.043436</td>
          <td>24.865033</td>
          <td>0.028874</td>
          <td>24.593287</td>
          <td>0.037008</td>
          <td>24.060879</td>
          <td>0.044214</td>
          <td>23.763249</td>
          <td>0.076723</td>
        </tr>
        <tr>
          <th>1</th>
          <td>True</td>
          <td>1.310055</td>
          <td>24.951720</td>
          <td>0.103819</td>
          <td>24.280483</td>
          <td>0.019856</td>
          <td>23.508973</td>
          <td>0.009748</td>
          <td>22.869122</td>
          <td>0.009216</td>
          <td>22.344311</td>
          <td>0.010596</td>
          <td>21.703117</td>
          <td>0.012999</td>
        </tr>
        <tr>
          <th>2</th>
          <td>True</td>
          <td>0.473205</td>
          <td>27.249157</td>
          <td>0.654386</td>
          <td>27.756602</td>
          <td>0.389821</td>
          <td>25.978073</td>
          <td>0.077335</td>
          <td>25.533170</td>
          <td>0.085114</td>
          <td>25.285988</td>
          <td>0.130133</td>
          <td>25.388160</td>
          <td>0.306143</td>
        </tr>
        <tr>
          <th>3</th>
          <td>True</td>
          <td>0.573827</td>
          <td>27.126671</td>
          <td>0.600689</td>
          <td>26.159762</td>
          <td>0.103067</td>
          <td>25.501084</td>
          <td>0.050671</td>
          <td>25.003815</td>
          <td>0.053266</td>
          <td>24.810520</td>
          <td>0.085894</td>
          <td>24.496676</td>
          <td>0.145571</td>
        </tr>
        <tr>
          <th>4</th>
          <td>False</td>
          <td>2.131952</td>
          <td>27.352336</td>
          <td>0.702272</td>
          <td>29.752464</td>
          <td>1.424397</td>
          <td>28.319880</td>
          <td>0.534122</td>
          <td>28.168401</td>
          <td>0.708404</td>
          <td>26.982641</td>
          <td>0.514680</td>
          <td>NaN</td>
          <td>NaN</td>
        </tr>
        <tr>
          <th>...</th>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
        </tr>
        <tr>
          <th>595</th>
          <td>True</td>
          <td>0.380835</td>
          <td>28.235512</td>
          <td>1.210951</td>
          <td>26.408534</td>
          <td>0.127972</td>
          <td>25.367151</td>
          <td>0.044990</td>
          <td>25.133939</td>
          <td>0.059789</td>
          <td>24.713928</td>
          <td>0.078881</td>
          <td>25.256396</td>
          <td>0.275246</td>
        </tr>
        <tr>
          <th>596</th>
          <td>True</td>
          <td>1.277866</td>
          <td>26.677902</td>
          <td>0.432218</td>
          <td>26.971903</td>
          <td>0.206852</td>
          <td>26.755932</td>
          <td>0.152413</td>
          <td>26.294474</td>
          <td>0.164906</td>
          <td>25.582163</td>
          <td>0.167829</td>
          <td>25.241002</td>
          <td>0.271821</td>
        </tr>
        <tr>
          <th>597</th>
          <td>True</td>
          <td>0.362431</td>
          <td>24.627710</td>
          <td>0.078199</td>
          <td>24.001840</td>
          <td>0.015780</td>
          <td>23.251709</td>
          <td>0.008318</td>
          <td>23.145165</td>
          <td>0.011107</td>
          <td>22.911412</td>
          <td>0.016353</td>
          <td>23.040844</td>
          <td>0.040436</td>
        </tr>
        <tr>
          <th>598</th>
          <td>True</td>
          <td>0.157168</td>
          <td>27.729984</td>
          <td>0.898401</td>
          <td>26.232668</td>
          <td>0.109840</td>
          <td>25.654903</td>
          <td>0.058085</td>
          <td>25.583835</td>
          <td>0.088997</td>
          <td>25.517657</td>
          <td>0.158839</td>
          <td>25.190089</td>
          <td>0.260759</td>
        </tr>
        <tr>
          <th>599</th>
          <td>False</td>
          <td>1.968695</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>27.908537</td>
          <td>0.437894</td>
          <td>29.118513</td>
          <td>0.916446</td>
          <td>27.097236</td>
          <td>0.320403</td>
          <td>25.202907</td>
          <td>0.121087</td>
          <td>23.877476</td>
          <td>0.084858</td>
        </tr>
      </tbody>
    </table>
    <p>600 rows × 14 columns</p>
    </div>



We can see that, as expected, the target data set has the “flag” column,
and that the length of the data set is still 600. Now let’s take a look
at the calibration data set, where we left ``drop_rows`` as true:

.. code:: ipython3

    targ_data_inc["output"]  # look at the output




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
          <th>flag</th>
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
          <td>False</td>
          <td>1.802616</td>
          <td>25.333682</td>
          <td>0.144451</td>
          <td>25.180748</td>
          <td>0.043436</td>
          <td>24.865033</td>
          <td>0.028874</td>
          <td>24.593287</td>
          <td>0.037008</td>
          <td>24.060879</td>
          <td>0.044214</td>
          <td>23.763249</td>
          <td>0.076723</td>
        </tr>
        <tr>
          <th>1</th>
          <td>True</td>
          <td>1.310055</td>
          <td>24.951720</td>
          <td>0.103819</td>
          <td>24.280483</td>
          <td>0.019856</td>
          <td>23.508973</td>
          <td>0.009748</td>
          <td>22.869122</td>
          <td>0.009216</td>
          <td>22.344311</td>
          <td>0.010596</td>
          <td>21.703117</td>
          <td>0.012999</td>
        </tr>
        <tr>
          <th>2</th>
          <td>True</td>
          <td>0.473205</td>
          <td>27.249157</td>
          <td>0.654386</td>
          <td>27.756602</td>
          <td>0.389821</td>
          <td>25.978073</td>
          <td>0.077335</td>
          <td>25.533170</td>
          <td>0.085114</td>
          <td>25.285988</td>
          <td>0.130133</td>
          <td>25.388160</td>
          <td>0.306143</td>
        </tr>
        <tr>
          <th>3</th>
          <td>True</td>
          <td>0.573827</td>
          <td>27.126671</td>
          <td>0.600689</td>
          <td>26.159762</td>
          <td>0.103067</td>
          <td>25.501084</td>
          <td>0.050671</td>
          <td>25.003815</td>
          <td>0.053266</td>
          <td>24.810520</td>
          <td>0.085894</td>
          <td>24.496676</td>
          <td>0.145571</td>
        </tr>
        <tr>
          <th>4</th>
          <td>False</td>
          <td>2.131952</td>
          <td>27.352336</td>
          <td>0.702272</td>
          <td>29.752464</td>
          <td>1.424397</td>
          <td>28.319880</td>
          <td>0.534122</td>
          <td>28.168401</td>
          <td>0.708404</td>
          <td>26.982641</td>
          <td>0.514680</td>
          <td>NaN</td>
          <td>NaN</td>
        </tr>
        <tr>
          <th>...</th>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
        </tr>
        <tr>
          <th>595</th>
          <td>True</td>
          <td>0.380835</td>
          <td>28.235512</td>
          <td>1.210951</td>
          <td>26.408534</td>
          <td>0.127972</td>
          <td>25.367151</td>
          <td>0.044990</td>
          <td>25.133939</td>
          <td>0.059789</td>
          <td>24.713928</td>
          <td>0.078881</td>
          <td>25.256396</td>
          <td>0.275246</td>
        </tr>
        <tr>
          <th>596</th>
          <td>True</td>
          <td>1.277866</td>
          <td>26.677902</td>
          <td>0.432218</td>
          <td>26.971903</td>
          <td>0.206852</td>
          <td>26.755932</td>
          <td>0.152413</td>
          <td>26.294474</td>
          <td>0.164906</td>
          <td>25.582163</td>
          <td>0.167829</td>
          <td>25.241002</td>
          <td>0.271821</td>
        </tr>
        <tr>
          <th>597</th>
          <td>True</td>
          <td>0.362431</td>
          <td>24.627710</td>
          <td>0.078199</td>
          <td>24.001840</td>
          <td>0.015780</td>
          <td>23.251709</td>
          <td>0.008318</td>
          <td>23.145165</td>
          <td>0.011107</td>
          <td>22.911412</td>
          <td>0.016353</td>
          <td>23.040844</td>
          <td>0.040436</td>
        </tr>
        <tr>
          <th>598</th>
          <td>True</td>
          <td>0.157168</td>
          <td>27.729984</td>
          <td>0.898401</td>
          <td>26.232668</td>
          <td>0.109840</td>
          <td>25.654903</td>
          <td>0.058085</td>
          <td>25.583835</td>
          <td>0.088997</td>
          <td>25.517657</td>
          <td>0.158839</td>
          <td>25.190089</td>
          <td>0.260759</td>
        </tr>
        <tr>
          <th>599</th>
          <td>False</td>
          <td>1.968695</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>27.908537</td>
          <td>0.437894</td>
          <td>29.118513</td>
          <td>0.916446</td>
          <td>27.097236</td>
          <td>0.320403</td>
          <td>25.202907</td>
          <td>0.121087</td>
          <td>23.877476</td>
          <td>0.084858</td>
        </tr>
      </tbody>
    </table>
    <p>600 rows × 14 columns</p>
    </div>



This data set is shorter than the target data set now, since those
galaxies have just been removed from the data entirely. This isn’t a
problem for the calibration data set, since we don’t need to compare it
to anything later. Let’s plot a histogram of the calibration data set
redshifts with just the photometric errors, and compare it to our new
data set with both that and the redshift incompleteness:

.. code:: ipython3

    plt.hist(calib_data_photerrs["output"]["redshift"], label="input", **hist_options)
    plt.hist(calib_data_inc["output"]["redshift"], label="ouput", **hist_options)
    plt.legend(loc="best")
    plt.xlabel("redshift")
    plt.ylabel("number of galaxies")




.. parsed-literal::

    Text(0, 0.5, 'number of galaxies')




.. image:: Exploring_the_Effects_of_Degraders_files/Exploring_the_Effects_of_Degraders_29_1.png


The output data set clearly has fewer galaxies than the input data set
above redshift of 1, and the distributions are the same for redshifts
less than 1, as expected.

For the target data set, we just have one more step that we need to do
before we can feed it into any other degraders. We use the “flag” column
to mask all of the “dropped” galaxy rows and set them all as ``np.nan``
- this keeps the indices the same, allowing us to compare to the truth
data set as is our goal.

.. code:: ipython3

    # save the column as a separate variable
    inc_flag = targ_data_inc["output"]["flag"]
    
    # drop the flag column from the dataframe entirely
    targ_data_inc["output"].drop(columns="flag", inplace=True)
    
    # replace the lines that are cut out by the degrader with np.nan
    new_targ_data_inc = targ_data_inc["output"].where(inc_flag, np.nan)
    
    # take a look at the result
    new_targ_data_inc


.. parsed-literal::

    /var/folders/26/trd4y7vd4734y5jcm_1fkn448vb1ml/T/ipykernel_91463/1018171564.py:5: Pandas4Warning: The inplace keyword in DataFrame.drop is deprecated and will be removed in a future version (PDEP-8).
    See https://pandas.pydata.org/docs/dev/whatsnew/v3.1.0.html#deprecation-inplace for more details.
      targ_data_inc["output"].drop(columns="flag", inplace=True)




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
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
        </tr>
        <tr>
          <th>1</th>
          <td>1.310055</td>
          <td>24.951720</td>
          <td>0.103819</td>
          <td>24.280483</td>
          <td>0.019856</td>
          <td>23.508973</td>
          <td>0.009748</td>
          <td>22.869122</td>
          <td>0.009216</td>
          <td>22.344311</td>
          <td>0.010596</td>
          <td>21.703117</td>
          <td>0.012999</td>
        </tr>
        <tr>
          <th>2</th>
          <td>0.473205</td>
          <td>27.249157</td>
          <td>0.654386</td>
          <td>27.756602</td>
          <td>0.389821</td>
          <td>25.978073</td>
          <td>0.077335</td>
          <td>25.533170</td>
          <td>0.085114</td>
          <td>25.285988</td>
          <td>0.130133</td>
          <td>25.388160</td>
          <td>0.306143</td>
        </tr>
        <tr>
          <th>3</th>
          <td>0.573827</td>
          <td>27.126671</td>
          <td>0.600689</td>
          <td>26.159762</td>
          <td>0.103067</td>
          <td>25.501084</td>
          <td>0.050671</td>
          <td>25.003815</td>
          <td>0.053266</td>
          <td>24.810520</td>
          <td>0.085894</td>
          <td>24.496676</td>
          <td>0.145571</td>
        </tr>
        <tr>
          <th>4</th>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
        </tr>
        <tr>
          <th>...</th>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
        </tr>
        <tr>
          <th>595</th>
          <td>0.380835</td>
          <td>28.235512</td>
          <td>1.210951</td>
          <td>26.408534</td>
          <td>0.127972</td>
          <td>25.367151</td>
          <td>0.044990</td>
          <td>25.133939</td>
          <td>0.059789</td>
          <td>24.713928</td>
          <td>0.078881</td>
          <td>25.256396</td>
          <td>0.275246</td>
        </tr>
        <tr>
          <th>596</th>
          <td>1.277866</td>
          <td>26.677902</td>
          <td>0.432218</td>
          <td>26.971903</td>
          <td>0.206852</td>
          <td>26.755932</td>
          <td>0.152413</td>
          <td>26.294474</td>
          <td>0.164906</td>
          <td>25.582163</td>
          <td>0.167829</td>
          <td>25.241002</td>
          <td>0.271821</td>
        </tr>
        <tr>
          <th>597</th>
          <td>0.362431</td>
          <td>24.627710</td>
          <td>0.078199</td>
          <td>24.001840</td>
          <td>0.015780</td>
          <td>23.251709</td>
          <td>0.008318</td>
          <td>23.145165</td>
          <td>0.011107</td>
          <td>22.911412</td>
          <td>0.016353</td>
          <td>23.040844</td>
          <td>0.040436</td>
        </tr>
        <tr>
          <th>598</th>
          <td>0.157168</td>
          <td>27.729984</td>
          <td>0.898401</td>
          <td>26.232668</td>
          <td>0.109840</td>
          <td>25.654903</td>
          <td>0.058085</td>
          <td>25.583835</td>
          <td>0.088997</td>
          <td>25.517657</td>
          <td>0.158839</td>
          <td>25.190089</td>
          <td>0.260759</td>
        </tr>
        <tr>
          <th>599</th>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
        </tr>
      </tbody>
    </table>
    <p>600 rows × 13 columns</p>
    </div>



The new dataframe is the same length as the old one, but without the
flag column, and now those rows will just be ``np.nan``.

3. Line Confusion
~~~~~~~~~~~~~~~~~

This method simulates the effect of misidentified lines. The degrader
will misidentify some percentage (``frac_wrong``) of the actual lines
(here we’re picking :math:`5007.0~\mathring{\mathrm{A}}`, which are OIII
lines) as the line we pick for ``wrong_wavelen``. In this case, we’ll
pick :math:`3727.0~\mathring{\mathrm{A}}`, which are OII lines.

This degrader doesn’t cut any galaxies, so we don’t have to worry about
the ``drop_rows`` parameter.

.. code:: ipython3

    # dataset 3: add in line confusion
    calib_data_conf = ri.creation.degraders.spectroscopic_degraders.line_confusion(
        sample=calib_data_inc["output"],
        true_wavelen=5007.0,
        wrong_wavelen=3727.0,
        frac_wrong=0.05,
        seed=1337,
    )
    
    # dataset 3: add in line confusion using the modified data set
    targ_data_conf = ri.creation.degraders.spectroscopic_degraders.line_confusion(
        sample=new_targ_data_inc,
        true_wavelen=5007.0,
        wrong_wavelen=3727.0,
        frac_wrong=0.05,
        seed=1450,
    )


.. parsed-literal::

    [2m2026-12-09 18:34:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, LineConfusion[0m


.. parsed-literal::

    [2m2026-12-09 18:34:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, LineConfusion[0m


.. parsed-literal::

    [2m2026-12-09 18:34:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, LineConfusion[0m


.. parsed-literal::

    [2m2026-12-09 18:34:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, LineConfusion[0m


Now let’s take a look at what this has done to our redshift distribution
by plotting the input calibration data set against the one output by the
``line_confusion`` method:

.. code:: ipython3

    plt.hist(calib_data_inc["output"]["redshift"], label="input data", **hist_options)
    plt.hist(calib_data_conf["output"]["redshift"], label="output data", **hist_options)
    plt.legend(loc="best")
    plt.ylabel("redshift")
    plt.ylabel("number of galaxies")




.. parsed-literal::

    Text(0, 0.5, 'number of galaxies')




.. image:: Exploring_the_Effects_of_Degraders_files/Exploring_the_Effects_of_Degraders_36_1.png


We can see that the output data has a few small differences in the
distribution, spread across the whole range of redshifts.

4. Quantity Cut
~~~~~~~~~~~~~~~

This method cuts galaxies based on their band magnitudes. It takes a
dictionary of cuts, where you can provide the band name and the values
to cut that band on (for example, ``{"mag_i_lsst": 25.0}``). If one
value is given, it’s considered a maximum, and if a tuple is given, it’s
considered a range within which the sample is selected. For this, we’ll
just set a maximum magnitude for the i band of 25.

Since this method cuts galaxies, we’re going to follow the steps we used
for the ``inv_redshift_incompleteness`` method to keep our target
dataset at the same length:

.. code:: ipython3

    # cut some of the data below a certain magnitude
    calib_data_cut = ri.creation.degraders.quantityCut.quantity_cut(
        sample=calib_data_conf["output"], cuts={"mag_i_lsst": 25.0}
    )
    
    # cut some of the data below a certain magnitude, set drop_rows=False to keep data set the same length
    targ_data_cut = ri.creation.degraders.quantityCut.quantity_cut(
        sample=targ_data_conf["output"], cuts={"mag_i_lsst": 25.0}, drop_rows=False
    )
    targ_data_cut["output"]


.. parsed-literal::

    [2m2026-12-09 18:34:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, QuantityCut[0m


.. parsed-literal::

    [2m2026-12-09 18:34:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, QuantityCut[0m


.. parsed-literal::

    [2m2026-12-09 18:34:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, QuantityCut[0m


.. parsed-literal::

    [2m2026-12-09 18:34:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, QuantityCut[0m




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
          <th>flag</th>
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
          <td>0</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
        </tr>
        <tr>
          <th>1</th>
          <td>1</td>
          <td>1.310055</td>
          <td>24.951720</td>
          <td>0.103819</td>
          <td>24.280483</td>
          <td>0.019856</td>
          <td>23.508973</td>
          <td>0.009748</td>
          <td>22.869122</td>
          <td>0.009216</td>
          <td>22.344311</td>
          <td>0.010596</td>
          <td>21.703117</td>
          <td>0.012999</td>
        </tr>
        <tr>
          <th>2</th>
          <td>0</td>
          <td>0.473205</td>
          <td>27.249157</td>
          <td>0.654386</td>
          <td>27.756602</td>
          <td>0.389821</td>
          <td>25.978073</td>
          <td>0.077335</td>
          <td>25.533170</td>
          <td>0.085114</td>
          <td>25.285988</td>
          <td>0.130133</td>
          <td>25.388160</td>
          <td>0.306143</td>
        </tr>
        <tr>
          <th>3</th>
          <td>0</td>
          <td>0.573827</td>
          <td>27.126671</td>
          <td>0.600689</td>
          <td>26.159762</td>
          <td>0.103067</td>
          <td>25.501084</td>
          <td>0.050671</td>
          <td>25.003815</td>
          <td>0.053266</td>
          <td>24.810520</td>
          <td>0.085894</td>
          <td>24.496676</td>
          <td>0.145571</td>
        </tr>
        <tr>
          <th>4</th>
          <td>0</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
        </tr>
        <tr>
          <th>...</th>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
        </tr>
        <tr>
          <th>595</th>
          <td>0</td>
          <td>0.380835</td>
          <td>28.235512</td>
          <td>1.210951</td>
          <td>26.408534</td>
          <td>0.127972</td>
          <td>25.367151</td>
          <td>0.044990</td>
          <td>25.133939</td>
          <td>0.059789</td>
          <td>24.713928</td>
          <td>0.078881</td>
          <td>25.256396</td>
          <td>0.275246</td>
        </tr>
        <tr>
          <th>596</th>
          <td>0</td>
          <td>1.277866</td>
          <td>26.677902</td>
          <td>0.432218</td>
          <td>26.971903</td>
          <td>0.206852</td>
          <td>26.755932</td>
          <td>0.152413</td>
          <td>26.294474</td>
          <td>0.164906</td>
          <td>25.582163</td>
          <td>0.167829</td>
          <td>25.241002</td>
          <td>0.271821</td>
        </tr>
        <tr>
          <th>597</th>
          <td>1</td>
          <td>0.362431</td>
          <td>24.627710</td>
          <td>0.078199</td>
          <td>24.001840</td>
          <td>0.015780</td>
          <td>23.251709</td>
          <td>0.008318</td>
          <td>23.145165</td>
          <td>0.011107</td>
          <td>22.911412</td>
          <td>0.016353</td>
          <td>23.040844</td>
          <td>0.040436</td>
        </tr>
        <tr>
          <th>598</th>
          <td>0</td>
          <td>0.554586</td>
          <td>27.729984</td>
          <td>0.898401</td>
          <td>26.232668</td>
          <td>0.109840</td>
          <td>25.654903</td>
          <td>0.058085</td>
          <td>25.583835</td>
          <td>0.088997</td>
          <td>25.517657</td>
          <td>0.158839</td>
          <td>25.190089</td>
          <td>0.260759</td>
        </tr>
        <tr>
          <th>599</th>
          <td>0</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>NaN</td>
        </tr>
      </tbody>
    </table>
    <p>600 rows × 14 columns</p>
    </div>



We can see that there’s been a flag column added to the target data
again, but this time the flags are 1 and 0 instead of True and False.
Let’s save the flag column and drop it from the main DataFrame. We’re
going to do something a little different with the data later so we don’t
need do the ``np.nan`` substitution from earlier.

.. code:: ipython3

    # save flag column
    cut_flag = targ_data_cut["output"]["flag"]
    
    # drop flag column from dataframe
    targ_data_cut["output"].drop(columns="flag", inplace=True)


.. parsed-literal::

    /var/folders/26/trd4y7vd4734y5jcm_1fkn448vb1ml/T/ipykernel_91463/1647992248.py:5: Pandas4Warning: The inplace keyword in DataFrame.drop is deprecated and will be removed in a future version (PDEP-8).
    See https://pandas.pydata.org/docs/dev/whatsnew/v3.1.0.html#deprecation-inplace for more details.
      targ_data_cut["output"].drop(columns="flag", inplace=True)


Now let’s plot a histogram of the calibration data set we input into the
``quantity_cut`` method compared to the output calibration data set to
see how it’s changed the number and distribution of galaxies:

.. code:: ipython3

    plt.hist(calib_data_conf["output"]["redshift"], label="input data", **hist_options)
    plt.hist(calib_data_cut["output"]["redshift"], label="output data", **hist_options)
    plt.legend(loc="best")
    plt.xlabel("redshift")
    plt.ylabel("number of galaxies")




.. parsed-literal::

    Text(0, 0.5, 'number of galaxies')




.. image:: Exploring_the_Effects_of_Degraders_files/Exploring_the_Effects_of_Degraders_42_1.png


We can see our output distribution has roughly the same shape, but with
significantly fewer galaxies overall.

Now we have applied four different degraders, so we’ve set up our
various calibration data sets, and our target data set. The final step
is to use the dictionary we made earlier of error column names
(``rename_dict``) and the RAIL function ``column_mapper`` to rename the
error columns, so they match the expected names for the later steps:

.. code:: ipython3

    # renames error columns to match DC2 for calibration data sets
    
    # photerrs
    df_calib_data_photerrs = ri.tools.table_tools.column_mapper(
        data=calib_data_photerrs["output"], columns=rename_dict
    )
    
    # photerrs
    df_calib_data_inc = ri.tools.table_tools.column_mapper(
        data=targ_data_inc["output"], columns=rename_dict
    )
    
    # photerrs
    df_calib_data_conf = ri.tools.table_tools.column_mapper(
        data=calib_data_conf["output"], columns=rename_dict
    )
    
    # photerrs
    df_calib_data_cut = ri.tools.table_tools.column_mapper(
        data=calib_data_cut["output"], columns=rename_dict
    )
    
    
    # renames error columns for target data set
    df_targ_data = ri.tools.table_tools.column_mapper(
        data=targ_data_cut["output"], columns=rename_dict
    )


.. parsed-literal::

    [2m2026-12-09 18:34:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, ColumnMapper[0m


.. parsed-literal::

    [2m2026-12-09 18:34:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, ColumnMapper[0m


.. parsed-literal::

    [2m2026-12-09 18:34:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, ColumnMapper[0m


.. parsed-literal::

    [2m2026-12-09 18:34:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, ColumnMapper[0m


.. parsed-literal::

    [2m2026-12-09 18:34:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, ColumnMapper[0m


.. parsed-literal::

    [2m2026-12-09 18:34:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, ColumnMapper[0m


.. parsed-literal::

    [2m2026-12-09 18:34:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, ColumnMapper[0m


.. parsed-literal::

    [2m2026-12-09 18:34:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, ColumnMapper[0m


.. parsed-literal::

    [2m2026-12-09 18:34:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, ColumnMapper[0m


.. parsed-literal::

    [2m2026-12-09 18:34:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, ColumnMapper[0m


Now that we have all four of our calibration data sets, let’s plot them
all together to get a final look at their differences:

.. code:: ipython3

    plt.hist(
        df_calib_data_photerrs["output"]["redshift"],
        label="photometric errors",
        **hist_options,
    )
    plt.hist(
        df_calib_data_inc["output"]["redshift"], label="z incompleteness", **hist_options
    )
    plt.hist(
        df_calib_data_conf["output"]["redshift"], label="line confusion", **hist_options
    )
    plt.hist(df_calib_data_cut["output"]["redshift"], label="quantity cut", **hist_options)
    
    plt.legend(loc="best")
    plt.xlabel("redshift")
    plt.ylabel("number of galaxies")




.. parsed-literal::

    Text(0, 0.5, 'number of galaxies')




.. image:: Exploring_the_Effects_of_Degraders_files/Exploring_the_Effects_of_Degraders_46_1.png


We have one final step to do to our target data set before we can use it
in the estimation and evaluation stages. For this data set to work with
the RAIL evaluate stages, we want a couple of things:

1. Our degraded (and cut down) target DataFrame indices to match up with
   our original target DataFrame indices
2. Our target data sets to not have columns with all NaNs
3. Our target data to have linearly increasing indices (i.e. not retain
   the masked indices)

In order to accomplish this, we’re going to do the following: 1. Mask
the degraded target data set using our existing masks 2. Mask the
“truth” target data set using the existing masks 3. Reindex both of
these arrays

.. code:: ipython3

    # mask the degraded test data
    masked_targ_data = df_targ_data["output"][cut_flag & inc_flag]
    
    # reset the index
    reindexed_targ_data = masked_targ_data.reset_index(drop=True)
    reindexed_targ_data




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
          <td>1.310055</td>
          <td>24.951720</td>
          <td>0.103819</td>
          <td>24.280483</td>
          <td>0.019856</td>
          <td>23.508973</td>
          <td>0.009748</td>
          <td>22.869122</td>
          <td>0.009216</td>
          <td>22.344311</td>
          <td>0.010596</td>
          <td>21.703117</td>
          <td>0.012999</td>
        </tr>
        <tr>
          <th>1</th>
          <td>0.910644</td>
          <td>26.203210</td>
          <td>0.298177</td>
          <td>25.636368</td>
          <td>0.065020</td>
          <td>25.144271</td>
          <td>0.036926</td>
          <td>24.444265</td>
          <td>0.032445</td>
          <td>24.107925</td>
          <td>0.046099</td>
          <td>23.817665</td>
          <td>0.080499</td>
        </tr>
        <tr>
          <th>2</th>
          <td>0.953538</td>
          <td>23.960333</td>
          <td>0.043487</td>
          <td>23.767166</td>
          <td>0.013124</td>
          <td>23.221578</td>
          <td>0.008178</td>
          <td>22.568691</td>
          <td>0.007749</td>
          <td>22.054282</td>
          <td>0.008771</td>
          <td>21.867157</td>
          <td>0.014782</td>
        </tr>
        <tr>
          <th>3</th>
          <td>0.997785</td>
          <td>NaN</td>
          <td>NaN</td>
          <td>26.637642</td>
          <td>0.155867</td>
          <td>25.112654</td>
          <td>0.035908</td>
          <td>24.206137</td>
          <td>0.026333</td>
          <td>23.414767</td>
          <td>0.025039</td>
          <td>23.044839</td>
          <td>0.040579</td>
        </tr>
        <tr>
          <th>4</th>
          <td>0.773948</td>
          <td>25.090331</td>
          <td>0.117106</td>
          <td>24.831166</td>
          <td>0.031918</td>
          <td>24.157796</td>
          <td>0.015819</td>
          <td>23.278085</td>
          <td>0.012247</td>
          <td>23.014650</td>
          <td>0.017808</td>
          <td>22.922900</td>
          <td>0.036428</td>
        </tr>
        <tr>
          <th>...</th>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
        </tr>
        <tr>
          <th>249</th>
          <td>0.734274</td>
          <td>27.600280</td>
          <td>0.827351</td>
          <td>26.225607</td>
          <td>0.109166</td>
          <td>25.280025</td>
          <td>0.041644</td>
          <td>24.976496</td>
          <td>0.051990</td>
          <td>24.673384</td>
          <td>0.076107</td>
          <td>24.645544</td>
          <td>0.165363</td>
        </tr>
        <tr>
          <th>250</th>
          <td>1.378207</td>
          <td>27.456307</td>
          <td>0.752999</td>
          <td>26.223264</td>
          <td>0.108943</td>
          <td>25.452829</td>
          <td>0.048546</td>
          <td>24.343332</td>
          <td>0.029690</td>
          <td>23.842592</td>
          <td>0.036440</td>
          <td>22.979836</td>
          <td>0.038309</td>
        </tr>
        <tr>
          <th>251</th>
          <td>0.575514</td>
          <td>25.357039</td>
          <td>0.147372</td>
          <td>25.245950</td>
          <td>0.046016</td>
          <td>24.791047</td>
          <td>0.027066</td>
          <td>24.559433</td>
          <td>0.035916</td>
          <td>24.280459</td>
          <td>0.053729</td>
          <td>24.649924</td>
          <td>0.165982</td>
        </tr>
        <tr>
          <th>252</th>
          <td>0.575634</td>
          <td>24.954468</td>
          <td>0.104067</td>
          <td>23.753183</td>
          <td>0.012985</td>
          <td>22.458687</td>
          <td>0.005994</td>
          <td>21.782467</td>
          <td>0.005815</td>
          <td>21.545788</td>
          <td>0.006788</td>
          <td>21.276355</td>
          <td>0.009586</td>
        </tr>
        <tr>
          <th>253</th>
          <td>0.362431</td>
          <td>24.627710</td>
          <td>0.078199</td>
          <td>24.001840</td>
          <td>0.015780</td>
          <td>23.251709</td>
          <td>0.008318</td>
          <td>23.145165</td>
          <td>0.011107</td>
          <td>22.911412</td>
          <td>0.016353</td>
          <td>23.040844</td>
          <td>0.040436</td>
        </tr>
      </tbody>
    </table>
    <p>254 rows × 13 columns</p>
    </div>



.. code:: ipython3

    # mask the degraded target data
    masked_targ_data_orig = targ_data_orig["output"][cut_flag & inc_flag]
    
    # reset the index
    reindexed_targ_data_orig = masked_targ_data_orig.reset_index(drop=True)
    reindexed_targ_data_orig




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
          <td>1.310055</td>
          <td>25.007792</td>
          <td>24.303117</td>
          <td>23.513295</td>
          <td>22.871765</td>
          <td>22.347433</td>
          <td>21.701475</td>
        </tr>
        <tr>
          <th>1</th>
          <td>0.910644</td>
          <td>25.991540</td>
          <td>25.676207</td>
          <td>25.119148</td>
          <td>24.452978</td>
          <td>24.070055</td>
          <td>23.903321</td>
        </tr>
        <tr>
          <th>2</th>
          <td>0.953538</td>
          <td>23.975155</td>
          <td>23.768709</td>
          <td>23.231663</td>
          <td>22.569079</td>
          <td>22.052560</td>
          <td>21.858677</td>
        </tr>
        <tr>
          <th>3</th>
          <td>0.997785</td>
          <td>27.765208</td>
          <td>26.842546</td>
          <td>25.188286</td>
          <td>24.262851</td>
          <td>23.398371</td>
          <td>22.997695</td>
        </tr>
        <tr>
          <th>4</th>
          <td>0.773948</td>
          <td>25.260764</td>
          <td>24.839226</td>
          <td>24.138171</td>
          <td>23.297311</td>
          <td>23.010630</td>
          <td>22.923961</td>
        </tr>
        <tr>
          <th>...</th>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
          <td>...</td>
        </tr>
        <tr>
          <th>249</th>
          <td>0.290921</td>
          <td>27.194206</td>
          <td>26.179202</td>
          <td>25.301930</td>
          <td>25.038192</td>
          <td>24.758154</td>
          <td>24.699196</td>
        </tr>
        <tr>
          <th>250</th>
          <td>1.378207</td>
          <td>27.411130</td>
          <td>26.249889</td>
          <td>25.509186</td>
          <td>24.403721</td>
          <td>23.794729</td>
          <td>23.000389</td>
        </tr>
        <tr>
          <th>251</th>
          <td>0.575514</td>
          <td>25.360151</td>
          <td>25.298136</td>
          <td>24.820434</td>
          <td>24.594240</td>
          <td>24.477897</td>
          <td>24.445711</td>
        </tr>
        <tr>
          <th>252</th>
          <td>0.575634</td>
          <td>24.887032</td>
          <td>23.727156</td>
          <td>22.460074</td>
          <td>21.782764</td>
          <td>21.549172</td>
          <td>21.278299</td>
        </tr>
        <tr>
          <th>253</th>
          <td>0.362431</td>
          <td>24.693484</td>
          <td>24.014064</td>
          <td>23.262244</td>
          <td>23.137062</td>
          <td>22.932046</td>
          <td>23.022031</td>
        </tr>
      </tbody>
    </table>
    <p>254 rows × 7 columns</p>
    </div>



We can see that these DataFrames are now the same length, with indices
that actually match the length of the arrays and that are linearly
increasing, which is what we wanted. Now these can be appropriately
compared to each other in the later steps.

3. Calibrating the photometric redshift algorithms with the differently degraded data
-------------------------------------------------------------------------------------

Now we can loop through each of the calibration datasets to calibrate
our algorithms. We’ll use all four of our calibration data sets to
calibrate our models.

For this notebook, we’ll use the `K-Nearest
Neighbours <https://rail-hub.readthedocs.io/en/latarget/source/rail_stages/estimation.html#k-nearest-neighbor>`__
(KNN) algorithm, which is a wrapper around ``sklearn``\ ’s nearest
neighbour (NN) machine learning model. Essentially, it takes a given
galaxy, identifies its nearest neighbours in the space, in this case
galaxies that have similar colours, and then constructs the photometric
redshift PDF as a sum of Gaussians from each neighbour. For more details
on how this algorithm works, you can see the `wikipedia
page <https://en.wikipedia.org/wiki/K-nearest_neighbors_algorithm>`__ or
the `Quick Start in
Estimation <https://rail-hub.readthedocs.io/projects/rail-notebooks/en/latest/interactive_examples/rendered/estimation_examples/00_Quick_Start_in_Estimation.html>`__
notebook.

The calibration methods of RAIL algorithms are called *informers*, so
the function we want to use is called ``k_near_neigh_informer()``.

Useful parameters: - ``nondetect_val``: This tells the code which values
are considered non-detections. We pass in ``np.nan`` here, since that’s
what we used as the ``ndFlag`` in the degradation stage for
non-detections. - ``hdf5_groupname``: the dictionary key the code will
find the data under. Set to ``""`` if the data is passed in directly.

First, we’ll set up a dictionary with all four of the calibration
datasets, and empty dictionaries to store the calibrated models:

.. code:: ipython3

    # make a dictionary of the calibration datasets to iterate through
    calib_datasets = {
        "lsst_error_model": df_calib_data_photerrs,
        "inv_redshift_inc": df_calib_data_inc,
        "line_confusion": df_calib_data_conf,
        "quantity_cut": df_calib_data_cut,
    }
    
    # set up dictionary for output
    knn_models = {}

Now we’ll iterate through the datasets, calibrating a model for each
calibration set:

.. code:: ipython3

    for key, item in calib_datasets.items():
    
        # calibrate the model
        inform_knn = ri.estimation.algos.k_nearneigh.k_near_neigh_informer(
            training_data=item["output"], nondetect_val=np.nan, hdf5_groupname=""
        )
        
        knn_models[key] = inform_knn


.. parsed-literal::

    [2m2026-12-09 18:34:29[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, KNearNeighInformer[0m


.. parsed-literal::

    [2m2026-12-09 18:34:29[0m [[32m[1minfo     [0m] [1msplit into 450 training and 150 validation samples[0m


.. parsed-literal::

    [2m2026-12-09 18:34:29[0m [[32m[1minfo     [0m] [1mfinding best fit sigma and NNeigh...[0m


.. parsed-literal::

    [2m2026-12-09 18:34:30[0m [[32m[1minfo     [0m] [1m
    
    
    best fit values are sigma=0.075 and numneigh=7
    
    
    [0m


.. parsed-literal::

    [2m2026-12-09 18:34:30[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: inprogress_model.pkl, KNearNeighInformer[0m


.. parsed-literal::

    [2m2026-12-09 18:34:30[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, KNearNeighInformer[0m


.. parsed-literal::

    [2m2026-12-09 18:34:30[0m [[32m[1minfo     [0m] [1msplit into 450 training and 150 validation samples[0m


.. parsed-literal::

    [2m2026-12-09 18:34:30[0m [[32m[1minfo     [0m] [1mfinding best fit sigma and NNeigh...[0m


.. parsed-literal::

    [2m2026-12-09 18:34:30[0m [[32m[1minfo     [0m] [1m
    
    
    best fit values are sigma=0.075 and numneigh=6
    
    
    [0m


.. parsed-literal::

    [2m2026-12-09 18:34:30[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: inprogress_model.pkl, KNearNeighInformer[0m


.. parsed-literal::

    [2m2026-12-09 18:34:30[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, KNearNeighInformer[0m


.. parsed-literal::

    [2m2026-12-09 18:34:30[0m [[32m[1minfo     [0m] [1msplit into 382 training and 128 validation samples[0m


.. parsed-literal::

    [2m2026-12-09 18:34:30[0m [[32m[1minfo     [0m] [1mfinding best fit sigma and NNeigh...[0m


.. parsed-literal::

    [2m2026-12-09 18:34:30[0m [[32m[1minfo     [0m] [1m
    
    
    best fit values are sigma=0.075 and numneigh=7
    
    
    [0m


.. parsed-literal::

    [2m2026-12-09 18:34:30[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: inprogress_model.pkl, KNearNeighInformer[0m


.. parsed-literal::

    [2m2026-12-09 18:34:30[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, KNearNeighInformer[0m


.. parsed-literal::

    [2m2026-12-09 18:34:30[0m [[32m[1minfo     [0m] [1msplit into 196 training and 66 validation samples[0m


.. parsed-literal::

    [2m2026-12-09 18:34:30[0m [[32m[1minfo     [0m] [1mfinding best fit sigma and NNeigh...[0m


.. parsed-literal::

    [2m2026-12-09 18:34:31[0m [[32m[1minfo     [0m] [1m
    
    
    best fit values are sigma=0.05333333333333334 and numneigh=7
    
    
    [0m


.. parsed-literal::

    [2m2026-12-09 18:34:31[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: inprogress_model.pkl, KNearNeighInformer[0m


.. code:: ipython3

    # let's see what the output looks like 
    knn_models["lsst_error_model"]




.. parsed-literal::

    {'model': {'kdtree': <sklearn.neighbors._kd_tree.KDTree at 0x382315820>,
      'bestsig': np.float64(0.075),
      'nneigh': 7,
      'truezs': array([0.43312477, 0.3657149 , 0.31383322, 0.38697231, 0.55479006,
             2.18509549, 0.29749423, 0.96126329, 1.76467652, 1.83092026,
             1.96025445, 0.6826192 , 0.48074277, 0.13760507, 0.45323819,
             0.21566767, 0.25498074, 0.96472011, 0.21204538, 0.62708727,
             1.21433628, 0.43469819, 1.17832674, 0.28058867, 0.36856636,
             0.38510922, 0.22684545, 1.11818127, 1.03849834, 1.29824817,
             1.40854337, 1.58882838, 0.66482402, 0.35565699, 0.54252729,
             0.28645508, 1.29407572, 1.28642031, 0.21896413, 1.38748632,
             0.4776929 , 1.97761728, 0.59819354, 0.40501388, 1.531457  ,
             0.38813497, 0.39521264, 1.34725351, 0.29555399, 1.76451102,
             0.67861719, 0.66124137, 1.02707928, 0.23586837, 0.5184424 ,
             0.26752457, 0.24068144, 1.74872356, 1.36463664, 1.86428007,
             0.94335604, 1.71519836, 0.19916739, 0.55328367, 0.66769513,
             0.64319462, 1.72939784, 0.29489799, 0.6567687 , 0.26404543,
             1.69909188, 0.16697944, 1.45652817, 0.73083199, 0.9657913 ,
             1.92703696, 0.51083603, 1.16407687, 1.25778601, 1.3395073 ,
             1.09311743, 0.83689912, 0.63526249, 1.24178729, 0.67527499,
             1.74681973, 0.51007739, 1.21428989, 0.75231947, 1.76571062,
             0.12538401, 0.29385941, 1.09957435, 0.74081422, 1.41517452,
             1.83804652, 1.06815572, 0.49593871, 1.31392381, 1.27591078,
             0.24971259, 1.05064628, 0.3336941 , 1.82357578, 0.97824217,
             0.36421037, 0.84663389, 0.9945974 , 1.9448461 , 1.61393418,
             2.02067324, 1.8312243 , 1.70634973, 1.2046365 , 0.82070029,
             1.84945851, 0.99700611, 0.52154045, 0.86173403, 0.51853543,
             0.27988079, 0.58481016, 0.31397461, 1.31263318, 0.31619723,
             1.01290288, 1.0834781 , 2.19788435, 1.04447382, 0.11653394,
             0.22968697, 1.6355738 , 0.3646667 , 1.69332187, 1.31335292,
             0.11094813, 0.31684058, 0.72375243, 1.27717791, 0.26196662,
             0.48161536, 0.77313817, 2.00192726, 1.83913426, 1.08979201,
             0.28698414, 0.63098982, 1.8818765 , 1.63744202, 2.01234346,
             0.65786527, 0.27729017, 1.39740633, 1.17251682, 0.21474345,
             1.35891362, 1.32092501, 1.12856306, 0.26629368, 0.47403684,
             0.77531917, 1.50953983, 0.50734057, 1.01808366, 1.96771084,
             0.94574349, 1.04939789, 1.8633161 , 0.40708916, 1.46661075,
             0.23391296, 0.42544888, 2.00540044, 0.60049136, 0.54526217,
             0.47476077, 0.61820793, 0.39426512, 1.39739   , 1.87144862,
             2.07534468, 1.80826598, 0.36184488, 1.65686073, 0.41783295,
             0.8372707 , 0.34946893, 0.93514408, 0.33897683, 0.50030766,
             2.26396046, 1.35712558, 0.2972368 , 0.69394355, 0.72355716,
             0.50792637, 0.64736311, 0.52200479, 0.55537481, 0.49555986,
             0.22813178, 2.12473094, 1.00030768, 0.74100522, 1.42008524,
             1.30000778, 0.1261466 , 0.37474398, 1.57138246, 0.47190886,
             0.59918666, 1.96482031, 0.65793872, 0.83756686, 0.31280897,
             0.31760722, 0.5220115 , 0.37539256, 0.35527314, 0.25225831,
             0.66525051, 1.90800535, 0.59066268, 1.84745579, 0.1533759 ,
             1.95456009, 0.2668047 , 0.63033754, 0.98368969, 0.55207592,
             0.2656962 , 1.65479145, 0.72454626, 0.3255368 , 0.344727  ,
             1.83413135, 1.85765337, 2.09009055, 1.33474077, 0.38292923,
             1.08723299, 1.2928608 , 1.39924904, 1.96700918, 0.61859994,
             0.12773545, 0.15995961, 1.57575568, 1.86865207, 0.42079766,
             0.64541622, 1.99772734, 0.80764274, 2.21867332, 1.02361509,
             1.19433061, 1.39341336, 1.70451221, 0.37302546, 0.88054038,
             1.6907332 , 0.39072115, 0.61772817, 0.37797082, 1.65115131,
             0.48528907, 0.3228865 , 1.37218978, 1.2827037 , 0.43144403,
             1.78588089, 1.98578829, 0.78221521, 0.46100267, 0.8423375 ,
             0.43357423, 0.17306016, 0.50412241, 1.30655819, 0.62294804,
             2.0077283 , 1.17788038, 0.69704591, 0.53954175, 0.69099256,
             0.18256079, 1.85996064, 1.90096387, 1.01490789, 1.32671374,
             1.16551483, 0.92292581, 2.23781325, 0.25852208, 1.1063105 ,
             1.57240947, 1.99000539, 0.8097156 , 0.15198175, 0.62646976,
             1.54591886, 0.91756117, 0.21824919, 0.78750318, 1.30717719,
             2.27054721, 1.899531  , 0.99964787, 0.75826431, 1.35865592,
             0.99108655, 0.8035262 , 0.16877638, 1.66221579, 0.57825261,
             0.2942866 , 1.59268826, 0.14830828, 1.90507782, 1.10197769,
             1.36277192, 1.15074796, 0.31406055, 0.38162504, 1.17410511,
             1.11054512, 0.24969745, 0.59008125, 1.02660323, 1.61114351,
             0.94040571, 0.4763342 , 0.46384824, 1.88105984, 1.22287523,
             0.54199713, 0.33108105, 1.42965606, 1.41588999, 0.6777272 ,
             1.17503348, 1.61657493, 0.66035294, 0.85831488, 0.21538347,
             1.20151298, 1.59449187, 2.17558727, 0.47966635, 0.84582811,
             0.61237996, 0.44819431, 1.52693859, 1.74728549, 0.24062263,
             0.29749454, 0.26924532, 0.88839603, 0.90175125, 1.18407446,
             2.061591  , 1.26143874, 1.06562659, 2.16608634, 0.45396298,
             1.59282962, 0.39586183, 0.41490526, 0.57970132, 0.2561785 ,
             0.35543212, 0.66999126, 0.35328606, 0.2489254 , 0.62950131,
             0.90061249, 1.70570917, 0.74599241, 0.72134864, 0.76353536,
             1.93423633, 0.70546713, 0.64163009, 1.15529753, 1.50615046,
             0.56687747, 0.43493792, 1.58674487, 0.10407725, 0.83696173,
             0.93160176, 1.17205455, 0.54722465, 0.7361147 , 1.28021024,
             0.5138713 , 1.3726509 , 1.01337722, 1.29826124, 1.23974951,
             0.65652718, 0.68885677, 1.74409377, 0.59777434, 0.12423623,
             1.24039642, 0.68405352, 1.82176763, 2.15532196, 0.35652542,
             0.47491316, 0.77977957, 0.45955426, 1.28253843, 0.6926344 ,
             0.25034005, 1.18748612, 1.21797316, 0.75385135, 0.18301492,
             1.84535703, 0.53692525, 0.83941783, 0.35080341, 0.30596619,
             0.48017072, 1.54507522, 0.89955064, 0.78111329, 1.12633998,
             0.60607366, 1.50482137, 2.01426971, 1.21652193, 2.03042208,
             1.65464644, 2.10738123, 2.13564624, 0.4420053 , 1.20121562,
             0.65075005, 0.45776781, 0.7600811 , 1.45048333, 0.32276765,
             0.75541889, 0.86214146, 0.07408857, 0.11577503, 1.757775  ,
             1.07433101, 0.29457817, 1.57601115, 0.2787973 , 0.97946098,
             0.7391927 , 0.15960877, 2.06922137, 0.88520225, 0.86738378,
             1.21468209, 0.34299214, 1.91989058, 1.40066022, 1.07452938,
             0.37853744, 2.25515331, 0.26925036, 1.65290892, 0.30143872,
             0.78944904, 0.30592725, 1.5225172 , 1.93903447, 0.58824139,
             1.20505298, 1.39245835, 0.13804396, 0.20928732, 0.36213052,
             1.45491372, 0.92688608, 1.24837318, 1.16347847, 0.64109225,
             1.34919512, 0.64268965, 1.4008202 , 1.16389679, 0.62343086,
             0.71148083, 2.27982664, 1.12541364, 1.6031393 , 0.49738686,
             0.27876407, 0.6905685 , 0.83282816, 1.49238534, 0.50192996,
             0.46509009, 0.24526439, 1.37907413, 1.37693188, 1.77891362,
             2.16808214, 0.62560441, 0.80460029, 0.78923418, 2.10354059,
             1.02514364, 2.04265181, 0.7707383 , 0.61023462, 1.19977369,
             0.20582799, 0.29406072, 0.7562941 , 0.35342548, 0.6358699 ,
             1.06867462, 0.64798988, 1.47905358, 0.77481053, 2.1896601 ,
             1.43104297, 0.65286501, 1.83158218, 2.15196672, 0.6153938 ,
             0.91172078, 0.79331013, 0.41271953, 0.16194724, 1.12574598,
             2.11343816, 0.85797777, 1.35364869, 1.29551275, 0.13743306,
             0.63576759, 1.30997967, 0.72418899, 1.31975276, 1.82560231,
             0.20389522, 1.48811493, 0.34926552, 1.40788298, 0.52772695,
             1.10477982, 0.47609798, 0.51600744, 0.3396025 , 1.08706836,
             0.16638474, 2.16714857, 0.54022001, 1.76573832, 0.21789346,
             0.5573865 , 0.10189065, 0.79429233, 0.49398699, 1.10465972,
             0.55496971, 0.33406473, 0.94839305, 1.7466067 , 1.33781284,
             0.33221311, 1.2549852 , 0.8064308 , 0.90701214, 2.24086792,
             0.51382142, 0.65899376, 2.15690827, 1.3376774 , 1.33809783,
             0.77014704, 1.43022413, 0.32649481, 1.34218361, 0.65489396,
             0.65628904, 0.73753344, 0.57173701, 0.61439945, 1.00893487,
             1.1952722 , 1.20694156, 0.42976716, 0.88804925, 0.49646607,
             1.31244651, 1.9718767 , 1.2968041 , 0.7012362 , 0.28086742]),
      'only_colors': False}}



We can see that the models output by this algorithm include a dictionary
of data and an ``sklearn`` object.

Estimating the photometric redshifts of a set of target galaxies using the calibrated models
--------------------------------------------------------------------------------------------

Now that we’ve got all four of our models, we can use the *Estimator* of
the KNN Algorithm on our target data set to get our photometric redshift
probability distribution functions. It takes the same parameters we gave
to the *informer* above that relate to the data format, as well as the
galaxy data to estimate redshifts for as ``input_data``, and the model
from the *informer* stage as ``model``.

We’ll iterate over each of the models, storing the estimated redshifts
in a dictionary:

.. code:: ipython3

    estimated_photoz = {} # set up a dictionary to store estimates in 
    
    for key, item in knn_models.items():
    
        # estimate the photozs
        knn_estimated = ri.estimation.algos.k_nearneigh.k_near_neigh_estimator(
            input_data=reindexed_targ_data,
            model=item["model"],
            nondetect_val=np.nan,
            hdf5_groupname="",
        )
    
        # add estimates to dictionary under the appropriate key
        estimated_photoz[key] = knn_estimated


.. parsed-literal::

    [2m2026-12-09 18:34:31[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, KNearNeighEstimator[0m


.. parsed-literal::

    [2m2026-12-09 18:34:31[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: {'kdtree': <sklearn.neighbors._kd_tree.KDTree object at 0x382315820>, 'bestsig': np.float64(0.075), 'nneigh': 7, 'truezs': array([0.43312477, 0.3657149 , 0.31383322, 0.38697231, 0.55479006,
           2.18509549, 0.29749423, 0.96126329, 1.76467652, 1.83092026,
           1.96025445, 0.6826192 , 0.48074277, 0.13760507, 0.45323819,
           0.21566767, 0.25498074, 0.96472011, 0.21204538, 0.62708727,
           1.21433628, 0.43469819, 1.17832674, 0.28058867, 0.36856636,
           0.38510922, 0.22684545, 1.11818127, 1.03849834, 1.29824817,
           1.40854337, 1.58882838, 0.66482402, 0.35565699, 0.54252729,
           0.28645508, 1.29407572, 1.28642031, 0.21896413, 1.38748632,
           0.4776929 , 1.97761728, 0.59819354, 0.40501388, 1.531457  ,
           0.38813497, 0.39521264, 1.34725351, 0.29555399, 1.76451102,
           0.67861719, 0.66124137, 1.02707928, 0.23586837, 0.5184424 ,
           0.26752457, 0.24068144, 1.74872356, 1.36463664, 1.86428007,
           0.94335604, 1.71519836, 0.19916739, 0.55328367, 0.66769513,
           0.64319462, 1.72939784, 0.29489799, 0.6567687 , 0.26404543,
           1.69909188, 0.16697944, 1.45652817, 0.73083199, 0.9657913 ,
           1.92703696, 0.51083603, 1.16407687, 1.25778601, 1.3395073 ,
           1.09311743, 0.83689912, 0.63526249, 1.24178729, 0.67527499,
           1.74681973, 0.51007739, 1.21428989, 0.75231947, 1.76571062,
           0.12538401, 0.29385941, 1.09957435, 0.74081422, 1.41517452,
           1.83804652, 1.06815572, 0.49593871, 1.31392381, 1.27591078,
           0.24971259, 1.05064628, 0.3336941 , 1.82357578, 0.97824217,
           0.36421037, 0.84663389, 0.9945974 , 1.9448461 , 1.61393418,
           2.02067324, 1.8312243 , 1.70634973, 1.2046365 , 0.82070029,
           1.84945851, 0.99700611, 0.52154045, 0.86173403, 0.51853543,
           0.27988079, 0.58481016, 0.31397461, 1.31263318, 0.31619723,
           1.01290288, 1.0834781 , 2.19788435, 1.04447382, 0.11653394,
           0.22968697, 1.6355738 , 0.3646667 , 1.69332187, 1.31335292,
           0.11094813, 0.31684058, 0.72375243, 1.27717791, 0.26196662,
           0.48161536, 0.77313817, 2.00192726, 1.83913426, 1.08979201,
           0.28698414, 0.63098982, 1.8818765 , 1.63744202, 2.01234346,
           0.65786527, 0.27729017, 1.39740633, 1.17251682, 0.21474345,
           1.35891362, 1.32092501, 1.12856306, 0.26629368, 0.47403684,
           0.77531917, 1.50953983, 0.50734057, 1.01808366, 1.96771084,
           0.94574349, 1.04939789, 1.8633161 , 0.40708916, 1.46661075,
           0.23391296, 0.42544888, 2.00540044, 0.60049136, 0.54526217,
           0.47476077, 0.61820793, 0.39426512, 1.39739   , 1.87144862,
           2.07534468, 1.80826598, 0.36184488, 1.65686073, 0.41783295,
           0.8372707 , 0.34946893, 0.93514408, 0.33897683, 0.50030766,
           2.26396046, 1.35712558, 0.2972368 , 0.69394355, 0.72355716,
           0.50792637, 0.64736311, 0.52200479, 0.55537481, 0.49555986,
           0.22813178, 2.12473094, 1.00030768, 0.74100522, 1.42008524,
           1.30000778, 0.1261466 , 0.37474398, 1.57138246, 0.47190886,
           0.59918666, 1.96482031, 0.65793872, 0.83756686, 0.31280897,
           0.31760722, 0.5220115 , 0.37539256, 0.35527314, 0.25225831,
           0.66525051, 1.90800535, 0.59066268, 1.84745579, 0.1533759 ,
           1.95456009, 0.2668047 , 0.63033754, 0.98368969, 0.55207592,
           0.2656962 , 1.65479145, 0.72454626, 0.3255368 , 0.344727  ,
           1.83413135, 1.85765337, 2.09009055, 1.33474077, 0.38292923,
           1.08723299, 1.2928608 , 1.39924904, 1.96700918, 0.61859994,
           0.12773545, 0.15995961, 1.57575568, 1.86865207, 0.42079766,
           0.64541622, 1.99772734, 0.80764274, 2.21867332, 1.02361509,
           1.19433061, 1.39341336, 1.70451221, 0.37302546, 0.88054038,
           1.6907332 , 0.39072115, 0.61772817, 0.37797082, 1.65115131,
           0.48528907, 0.3228865 , 1.37218978, 1.2827037 , 0.43144403,
           1.78588089, 1.98578829, 0.78221521, 0.46100267, 0.8423375 ,
           0.43357423, 0.17306016, 0.50412241, 1.30655819, 0.62294804,
           2.0077283 , 1.17788038, 0.69704591, 0.53954175, 0.69099256,
           0.18256079, 1.85996064, 1.90096387, 1.01490789, 1.32671374,
           1.16551483, 0.92292581, 2.23781325, 0.25852208, 1.1063105 ,
           1.57240947, 1.99000539, 0.8097156 , 0.15198175, 0.62646976,
           1.54591886, 0.91756117, 0.21824919, 0.78750318, 1.30717719,
           2.27054721, 1.899531  , 0.99964787, 0.75826431, 1.35865592,
           0.99108655, 0.8035262 , 0.16877638, 1.66221579, 0.57825261,
           0.2942866 , 1.59268826, 0.14830828, 1.90507782, 1.10197769,
           1.36277192, 1.15074796, 0.31406055, 0.38162504, 1.17410511,
           1.11054512, 0.24969745, 0.59008125, 1.02660323, 1.61114351,
           0.94040571, 0.4763342 , 0.46384824, 1.88105984, 1.22287523,
           0.54199713, 0.33108105, 1.42965606, 1.41588999, 0.6777272 ,
           1.17503348, 1.61657493, 0.66035294, 0.85831488, 0.21538347,
           1.20151298, 1.59449187, 2.17558727, 0.47966635, 0.84582811,
           0.61237996, 0.44819431, 1.52693859, 1.74728549, 0.24062263,
           0.29749454, 0.26924532, 0.88839603, 0.90175125, 1.18407446,
           2.061591  , 1.26143874, 1.06562659, 2.16608634, 0.45396298,
           1.59282962, 0.39586183, 0.41490526, 0.57970132, 0.2561785 ,
           0.35543212, 0.66999126, 0.35328606, 0.2489254 , 0.62950131,
           0.90061249, 1.70570917, 0.74599241, 0.72134864, 0.76353536,
           1.93423633, 0.70546713, 0.64163009, 1.15529753, 1.50615046,
           0.56687747, 0.43493792, 1.58674487, 0.10407725, 0.83696173,
           0.93160176, 1.17205455, 0.54722465, 0.7361147 , 1.28021024,
           0.5138713 , 1.3726509 , 1.01337722, 1.29826124, 1.23974951,
           0.65652718, 0.68885677, 1.74409377, 0.59777434, 0.12423623,
           1.24039642, 0.68405352, 1.82176763, 2.15532196, 0.35652542,
           0.47491316, 0.77977957, 0.45955426, 1.28253843, 0.6926344 ,
           0.25034005, 1.18748612, 1.21797316, 0.75385135, 0.18301492,
           1.84535703, 0.53692525, 0.83941783, 0.35080341, 0.30596619,
           0.48017072, 1.54507522, 0.89955064, 0.78111329, 1.12633998,
           0.60607366, 1.50482137, 2.01426971, 1.21652193, 2.03042208,
           1.65464644, 2.10738123, 2.13564624, 0.4420053 , 1.20121562,
           0.65075005, 0.45776781, 0.7600811 , 1.45048333, 0.32276765,
           0.75541889, 0.86214146, 0.07408857, 0.11577503, 1.757775  ,
           1.07433101, 0.29457817, 1.57601115, 0.2787973 , 0.97946098,
           0.7391927 , 0.15960877, 2.06922137, 0.88520225, 0.86738378,
           1.21468209, 0.34299214, 1.91989058, 1.40066022, 1.07452938,
           0.37853744, 2.25515331, 0.26925036, 1.65290892, 0.30143872,
           0.78944904, 0.30592725, 1.5225172 , 1.93903447, 0.58824139,
           1.20505298, 1.39245835, 0.13804396, 0.20928732, 0.36213052,
           1.45491372, 0.92688608, 1.24837318, 1.16347847, 0.64109225,
           1.34919512, 0.64268965, 1.4008202 , 1.16389679, 0.62343086,
           0.71148083, 2.27982664, 1.12541364, 1.6031393 , 0.49738686,
           0.27876407, 0.6905685 , 0.83282816, 1.49238534, 0.50192996,
           0.46509009, 0.24526439, 1.37907413, 1.37693188, 1.77891362,
           2.16808214, 0.62560441, 0.80460029, 0.78923418, 2.10354059,
           1.02514364, 2.04265181, 0.7707383 , 0.61023462, 1.19977369,
           0.20582799, 0.29406072, 0.7562941 , 0.35342548, 0.6358699 ,
           1.06867462, 0.64798988, 1.47905358, 0.77481053, 2.1896601 ,
           1.43104297, 0.65286501, 1.83158218, 2.15196672, 0.6153938 ,
           0.91172078, 0.79331013, 0.41271953, 0.16194724, 1.12574598,
           2.11343816, 0.85797777, 1.35364869, 1.29551275, 0.13743306,
           0.63576759, 1.30997967, 0.72418899, 1.31975276, 1.82560231,
           0.20389522, 1.48811493, 0.34926552, 1.40788298, 0.52772695,
           1.10477982, 0.47609798, 0.51600744, 0.3396025 , 1.08706836,
           0.16638474, 2.16714857, 0.54022001, 1.76573832, 0.21789346,
           0.5573865 , 0.10189065, 0.79429233, 0.49398699, 1.10465972,
           0.55496971, 0.33406473, 0.94839305, 1.7466067 , 1.33781284,
           0.33221311, 1.2549852 , 0.8064308 , 0.90701214, 2.24086792,
           0.51382142, 0.65899376, 2.15690827, 1.3376774 , 1.33809783,
           0.77014704, 1.43022413, 0.32649481, 1.34218361, 0.65489396,
           0.65628904, 0.73753344, 0.57173701, 0.61439945, 1.00893487,
           1.1952722 , 1.20694156, 0.42976716, 0.88804925, 0.49646607,
           1.31244651, 1.9718767 , 1.2968041 , 0.7012362 , 0.28086742]), 'only_colors': False}, KNearNeighEstimator[0m


.. parsed-literal::

    [2m2026-12-09 18:34:31[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 254[0m


.. parsed-literal::

    [2m2026-12-09 18:34:31[0m [[32m[1minfo     [0m] [1mProcess 0 estimating PZ PDF for rows 0 - 254[0m


.. parsed-literal::

    [2m2026-12-09 18:34:31[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, KNearNeighEstimator[0m


.. parsed-literal::

    [2m2026-12-09 18:34:31[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, KNearNeighEstimator[0m


.. parsed-literal::

    [2m2026-12-09 18:34:31[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: {'kdtree': <sklearn.neighbors._kd_tree.KDTree object at 0x105fb3820>, 'bestsig': np.float64(0.075), 'nneigh': 6, 'truezs': array([1.80261554, 1.31005465, 0.47320521, 0.5738274 , 2.13195165,
           0.34396802, 0.91064389, 1.20764986, 0.95353846, 0.13778032,
           0.82695547, 0.60867595, 0.99778526, 0.77394804, 0.73424901,
           0.73174053, 1.49993684, 0.28929085, 2.03390818, 1.22522032,
           1.13533704, 0.90897663, 0.79464548, 0.38413431, 0.12906137,
           2.02968154, 0.60070472, 0.24988547, 1.95271059, 0.85817774,
           0.85077929, 0.315141  , 1.1491978 , 1.45139658, 0.73144162,
           0.84263167, 1.18948326, 1.71584582, 1.36447322, 2.03156036,
           0.97231274, 0.42655416, 0.28533703, 0.83475997, 0.98717358,
           2.18604814, 0.36128185, 0.19746748, 0.60301808, 0.75792224,
           0.27491397, 0.24491109, 0.8967074 , 2.27331337, 1.0078185 ,
           1.60450086, 1.03085467, 0.6855907 , 1.66527194, 0.50568506,
           0.25401074, 0.44096778, 0.15597178, 0.36840927, 1.60342921,
           1.22114116, 1.90976182, 0.23539168, 1.15252267, 0.37470521,
           0.43694018, 0.18492495, 0.8330411 , 0.2733407 , 1.13468345,
           1.68767709, 1.99145537, 0.8266544 , 2.24263472, 1.21179458,
           0.50476609, 1.191591  , 0.94619679, 0.57545502, 2.00517706,
           1.92380649, 0.86414983, 0.45653519, 0.36813668, 1.14826881,
           0.12156272, 1.07278844, 1.89939335, 1.56720395, 1.13699056,
           0.55524795, 0.83126964, 0.26609958, 1.16520886, 1.11663881,
           0.63996655, 1.33508738, 0.75096879, 0.41697579, 1.02764632,
           1.5476434 , 0.47018485, 1.24220037, 0.18569928, 0.73868801,
           2.05888779, 2.01889172, 1.28296307, 0.7793119 , 1.65559793,
           0.96002554, 1.46474414, 0.35626357, 0.50963904, 0.20493231,
           0.80498298, 0.63497983, 1.05094105, 0.33628853, 0.77209617,
           0.89863139, 0.44905783, 0.64810785, 0.54233577, 1.51374319,
           1.2035608 , 2.06557126, 0.17228425, 0.78821876, 1.26894472,
           0.46237355, 0.39994947, 0.5833071 , 1.04184164, 1.20280348,
           1.00925068, 0.26991211, 0.42330703, 1.16940173, 1.55204165,
           0.30701374, 0.15108667, 2.22865924, 1.61011548, 0.70095407,
           2.12129172, 1.21228189, 0.25312501, 0.63629929, 1.63830045,
           0.43157863, 0.69508129, 1.20979684, 0.77084301, 1.78418601,
           1.05351824, 0.6726058 , 1.53370668, 0.32785383, 0.12362242,
           0.97928731, 0.39464851, 1.22479846, 0.65166761, 1.27003523,
           0.42036148, 2.15358444, 1.76766177, 1.34869398, 1.48356372,
           2.00013177, 0.78475746, 1.77500382, 0.66294361, 1.53104623,
           1.19876356, 1.68000861, 0.54104024, 1.2874839 , 1.63212925,
           0.20626862, 0.30621873, 0.69650787, 1.121829  , 1.72824042,
           0.34085303, 1.23548838, 0.67837427, 1.42207158, 0.31310698,
           1.19340696, 1.47829078, 1.01548596, 0.55905637, 0.6480075 ,
           0.41363458, 0.25890667, 0.59113062, 0.83513508, 1.38157957,
           0.2820431 , 0.24699349, 0.31017667, 0.81643616, 0.44770432,
           0.34341387, 0.34888961, 1.49963716, 2.28033986, 0.46788388,
           0.58228164, 1.09623302, 1.36853304, 0.49361113, 1.9701213 ,
           0.3564628 , 1.09454794, 0.45469082, 0.34135947, 0.47604478,
           0.58300956, 0.36004705, 0.89209141, 1.30983385, 0.67862904,
           1.16970425, 1.08108451, 1.40353939, 0.35482735, 1.73517217,
           1.96723447, 1.41234456, 1.31082648, 1.20748917, 0.20660396,
           1.26978924, 1.29408833, 2.16806774, 2.09068085, 0.51527268,
           0.63710463, 0.40882159, 0.25085727, 1.52401305, 0.48861073,
           0.22421536, 0.15747499, 1.3593128 , 0.55471106, 0.70883911,
           1.52571551, 0.23659706, 0.63304416, 0.71032053, 1.8163919 ,
           0.60565719, 0.34512462, 0.35409499, 0.39898532, 0.51051746,
           0.67729887, 0.29180781, 1.54794743, 1.13976769, 1.93551958,
           0.06504565, 0.97623111, 1.7551692 , 0.1979956 , 0.16551054,
           0.72297232, 0.42931762, 0.45683703, 1.29321092, 1.78504813,
           0.96378797, 2.03086002, 0.30848178, 0.80571922, 0.35011531,
           1.16397591, 1.53604364, 1.03255531, 0.42777484, 0.9340107 ,
           0.41227711, 0.99157584, 1.19056123, 2.17659513, 0.20729473,
           1.90727918, 2.24526842, 0.59226594, 1.28842681, 1.49688353,
           0.68914237, 0.7071021 , 1.17146611, 1.03986029, 0.64346353,
           0.32116256, 0.20112298, 0.61098997, 0.5470521 , 0.78060503,
           0.48134288, 0.81879201, 0.89011863, 1.29879089, 0.80701925,
           0.9506972 , 1.3954458 , 0.37211786, 0.21886568, 0.70517686,
           0.75664581, 2.18037619, 1.26497148, 0.56710869, 2.07977992,
           2.0298544 , 1.23576831, 0.72780343, 0.45220832, 0.44164105,
           1.59733505, 2.00480952, 1.40739272, 1.10767162, 1.99372267,
           1.49237659, 0.90580534, 0.2849437 , 0.542731  , 0.35435309,
           1.51291031, 1.10131006, 1.55632396, 0.18522311, 1.74888258,
           0.29997834, 0.49372042, 0.36017735, 0.57922611, 0.32546031,
           1.66592791, 0.58845908, 0.46717569, 0.5136546 , 1.22477523,
           1.68231254, 1.45854274, 0.29887713, 1.38272646, 1.17119513,
           0.1119181 , 1.91014659, 0.56494084, 1.72804043, 0.34097304,
           1.62424999, 0.59032457, 1.69385632, 0.26864088, 0.65916331,
           0.46984778, 0.23207609, 0.69424903, 1.3145094 , 0.51316994,
           0.23091364, 1.38660981, 0.09721904, 1.49224944, 2.21288307,
           1.26243152, 0.18446885, 0.73097799, 0.38463307, 0.19506774,
           1.90020666, 1.5818212 , 0.29340932, 2.07658147, 0.81134454,
           1.78115672, 0.82054614, 0.39709822, 1.68266347, 0.80740756,
           0.39449676, 1.94836249, 0.63143833, 0.34858396, 0.29987722,
           1.7363564 , 2.13465046, 0.63965134, 1.35406729, 0.71650103,
           1.7742434 , 2.06067971, 1.43728867, 1.72031452, 1.18538578,
           0.48955034, 2.10544165, 0.8583157 , 1.99323784, 0.85893556,
           0.94659739, 0.89673958, 1.49104309, 0.30378207, 0.48288716,
           0.18301475, 0.48613624, 1.64962722, 0.22686044, 0.7694263 ,
           0.4532464 , 0.2596357 , 0.85153841, 0.5088757 , 0.87399135,
           0.74362701, 0.71313022, 0.34380786, 1.05843249, 2.01656861,
           0.6454072 , 1.38166449, 2.25370173, 0.26393382, 2.16889957,
           1.94255404, 0.69369067, 0.66902126, 1.35075807, 0.55406902,
           0.5494209 , 0.45616114, 0.77181051, 1.10664455, 0.23041028,
           1.07096464, 0.91579263, 0.24986847, 1.27938768, 1.4810787 ,
           0.64279093, 1.1649771 , 2.11714811, 1.45422998, 0.14762934,
           1.69146133, 0.21575101, 0.43877381, 0.35646351, 0.95714248,
           0.98314637, 0.46953783, 0.322387  , 0.43237276, 0.45640846,
           1.42375063, 1.23585471, 0.85681484, 1.47004135, 1.55062713,
           1.54843081, 0.35742346, 0.64583448, 2.26799718, 1.29465727,
           0.13850033, 1.9119425 , 1.50377788, 1.8572009 , 1.10925665,
           1.77264564, 0.50579891, 1.25421271, 0.92450473, 1.00509044,
           0.92812713, 0.2435358 , 0.56789306, 0.47361861, 0.67026384,
           1.68228503, 0.2268986 , 0.49294208, 0.92945039, 0.23051264,
           0.87972689, 1.19832955, 0.28725442, 0.6566097 , 0.43202464,
           0.2423829 , 1.27201689, 1.03980389, 0.36352066, 2.10954294,
           1.55395741, 1.32224932, 0.69690586, 0.28308064, 2.2169337 ,
           2.06827834, 2.18490568, 1.01306836, 2.14800595, 1.72950474,
           0.39616845, 0.71334501, 0.6549026 , 1.21899281, 0.308893  ,
           0.30830573, 2.17480138, 0.13557974, 0.37371637, 0.82459568,
           0.60280142, 0.83076393, 0.51171299, 1.0103355 , 0.23164953,
           1.59384796, 1.55223172, 0.87586954, 1.11326059, 2.21360222,
           1.05468345, 0.41113278, 0.29240611, 0.98969238, 0.20576702,
           1.62737563, 2.13105014, 0.64576471, 2.27042928, 2.03130407,
           1.38134112, 0.66787099, 1.71163568, 0.92880983, 0.19933574,
           2.02556621, 0.26884253, 1.28195575, 0.35272374, 0.85421525,
           0.52280071, 1.11958884, 2.00566717, 1.03381138, 0.36070323,
           0.66886858, 0.26352844, 0.65140554, 1.3846374 , 0.1727618 ,
           2.12853041, 0.99666123, 2.00418531, 1.29178615, 0.55386871,
           0.1411584 , 0.6248277 , 1.51804436, 1.65409654, 0.6070261 ,
           2.33056155, 1.25104111, 0.77125821, 1.76465425, 1.01009892,
           2.290879  , 1.3081988 , 0.29092067, 1.37901887, 1.29304012,
           1.37820659, 1.23010868, 1.6279316 , 0.57551362, 0.57563368,
           0.38083453, 1.27786644, 0.36243121, 0.15716822, 1.9686952 ]), 'only_colors': False}, KNearNeighEstimator[0m


.. parsed-literal::

    [2m2026-12-09 18:34:31[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 254[0m


.. parsed-literal::

    [2m2026-12-09 18:34:31[0m [[32m[1minfo     [0m] [1mProcess 0 estimating PZ PDF for rows 0 - 254[0m


.. parsed-literal::

    [2m2026-12-09 18:34:31[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, KNearNeighEstimator[0m


.. parsed-literal::

    [2m2026-12-09 18:34:31[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, KNearNeighEstimator[0m

.. parsed-literal::

    


.. parsed-literal::

    [2m2026-12-09 18:34:31[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: {'kdtree': <sklearn.neighbors._kd_tree.KDTree object at 0x3823f6a20>, 'bestsig': np.float64(0.075), 'nneigh': 7, 'truezs': array([0.43312477, 0.3657149 , 0.31383322, 0.86331375, 0.55479006,
           2.18509549, 0.29749423, 0.96126329, 1.83092026, 0.6826192 ,
           0.48074277, 0.13760507, 0.45323819, 0.21566767, 0.25498074,
           0.96472011, 0.21204538, 0.62708727, 1.21433628, 0.43469819,
           0.28058867, 0.36856636, 0.38510922, 0.22684545, 1.11818127,
           1.03849834, 1.29824817, 1.40854337, 1.58882838, 1.23659079,
           0.35565699, 0.54252729, 0.28645508, 1.29407572, 1.28642031,
           0.21896413, 1.38748632, 0.4776929 , 0.59819354, 0.40501388,
           1.531457  , 0.38813497, 0.39521264, 1.34725351, 0.29555399,
           0.67861719, 0.66124137, 1.02707928, 0.23586837, 0.5184424 ,
           0.26752457, 0.24068144, 1.74872356, 1.86428007, 0.94335604,
           0.19916739, 0.55328367, 1.24044795, 0.64319462, 0.29489799,
           0.6567687 , 0.26404543, 0.16697944, 1.45652817, 0.73083199,
           0.9657913 , 1.92703696, 0.51083603, 1.16407687, 1.25778601,
           1.3395073 , 1.09311743, 0.83689912, 0.63526249, 1.24178729,
           0.67527499, 1.74681973, 0.51007739, 1.21428989, 0.75231947,
           0.12538401, 0.29385941, 1.82065167, 0.74081422, 1.41517452,
           1.06815572, 0.49593871, 1.27591078, 0.24971259, 1.05064628,
           0.79173769, 0.97824217, 0.36421037, 0.84663389, 0.9945974 ,
           1.61393418, 2.8035793 , 1.70634973, 1.2046365 , 0.82070029,
           0.99700611, 0.52154045, 0.86173403, 0.51853543, 0.27988079,
           0.58481016, 0.31397461, 1.31263318, 0.31619723, 1.01290288,
           1.0834781 , 1.04447382, 0.11653394, 0.22968697, 1.6355738 ,
           0.83334751, 1.69332187, 1.31335292, 0.11094813, 0.31684058,
           0.72375243, 2.05925135, 0.26196662, 0.48161536, 0.77313817,
           1.83913426, 1.08979201, 0.28698414, 0.63098982, 1.8818765 ,
           0.65786527, 0.27729017, 1.39740633, 1.17251682, 0.21474345,
           1.32092501, 1.12856306, 0.26629368, 0.9802797 , 0.77531917,
           1.50953983, 0.50734057, 1.01808366, 2.98694075, 0.94574349,
           1.04939789, 1.8633161 , 0.40708916, 0.23391296, 0.42544888,
           0.60049136, 0.54526217, 0.47476077, 0.61820793, 0.39426512,
           1.39739   , 1.87144862, 1.80826598, 0.36184488, 1.65686073,
           0.41783295, 0.8372707 , 0.34946893, 0.93514408, 0.33897683,
           0.50030766, 0.2972368 , 0.69394355, 0.72355716, 0.50792637,
           0.64736311, 1.04472176, 0.55537481, 0.49555986, 0.22813178,
           1.00030768, 0.74100522, 1.30000778, 0.1261466 , 0.37474398,
           1.57138246, 0.47190886, 0.59918666, 0.65793872, 0.83756686,
           0.31280897, 0.31760722, 0.5220115 , 0.37539256, 0.35527314,
           0.25225831, 0.66525051, 1.13695949, 1.84745579, 0.1533759 ,
           0.2668047 , 0.63033754, 0.98368969, 0.55207592, 0.2656962 ,
           0.72454626, 0.3255368 , 0.344727  , 1.83413135, 2.09009055,
           1.33474077, 0.38292923, 1.08723299, 1.2928608 , 1.39924904,
           1.96700918, 0.61859994, 0.12773545, 0.15995961, 0.42079766,
           0.64541622, 0.80764274, 1.02361509, 1.19433061, 1.39341336,
           1.70451221, 0.37302546, 0.88054038, 1.6907332 , 0.39072115,
           0.61772817, 0.37797082, 1.65115131, 0.99539639, 0.3228865 ,
           1.37218978, 1.2827037 , 0.43144403, 1.98578829, 0.78221521,
           0.46100267, 0.8423375 , 0.43357423, 0.17306016, 0.50412241,
           1.30655819, 0.62294804, 2.0077283 , 1.17788038, 0.69704591,
           0.53954175, 0.69099256, 0.18256079, 1.85996064, 2.89727021,
           1.01490789, 0.92292581, 0.25852208, 1.1063105 , 1.57240947,
           1.99000539, 0.8097156 , 0.15198175, 0.62646976, 1.54591886,
           0.91756117, 0.21824919, 0.78750318, 1.30717719, 3.39378317,
           1.68640646, 0.75826431, 0.99108655, 0.8035262 , 0.16877638,
           1.66221579, 0.57825261, 0.2942866 , 1.59268826, 0.14830828,
           1.10197769, 1.36277192, 1.15074796, 0.31406055, 0.38162504,
           0.24969745, 0.59008125, 1.02660323, 0.94040571, 0.98336607,
           0.46384824, 1.22287523, 0.54199713, 0.33108105, 1.41588999,
           0.6777272 , 1.17503348, 0.66035294, 0.85831488, 0.21538347,
           1.20151298, 1.59449187, 0.47966635, 0.84582811, 0.61237996,
           0.44819431, 1.52693859, 0.24062263, 0.29749454, 0.26924532,
           0.88839603, 0.90175125, 1.18407446, 1.26143874, 1.06562659,
           2.16608634, 0.45396298, 0.39586183, 0.41490526, 0.57970132,
           0.2561785 , 0.35543212, 0.66999126, 0.35328606, 0.2489254 ,
           0.62950131, 0.90061249, 0.74599241, 0.72134864, 0.76353536,
           1.93423633, 0.70546713, 0.64163009, 1.15529753, 1.50615046,
           0.56687747, 0.43493792, 0.10407725, 0.83696173, 0.93160176,
           1.17205455, 0.54722465, 0.7361147 , 1.28021024, 0.5138713 ,
           1.3726509 , 1.01337722, 0.65652718, 0.68885677, 0.59777434,
           0.12423623, 1.24039642, 0.68405352, 0.35652542, 0.47491316,
           0.77977957, 0.45955426, 1.28253843, 0.6926344 , 0.67975654,
           1.18748612, 0.75385135, 0.18301492, 0.53692525, 0.83941783,
           0.35080341, 0.30596619, 0.48017072, 1.54507522, 0.89955064,
           0.78111329, 0.60607366, 1.50482137, 1.21652193, 2.03042208,
           0.4420053 , 1.20121562, 0.65075005, 0.45776781, 0.7600811 ,
           1.45048333, 0.32276765, 0.75541889, 0.86214146, 0.07408857,
           0.11577503, 1.757775  , 1.07433101, 0.29457817, 0.2787973 ,
           0.97946098, 0.7391927 , 0.15960877, 0.88520225, 0.86738378,
           0.34299214, 1.91989058, 1.40066022, 1.07452938, 0.37853744,
           2.25515331, 0.26925036, 0.30143872, 0.78944904, 0.30592725,
           1.5225172 , 1.93903447, 0.58824139, 1.39245835, 0.13804396,
           0.20928732, 0.36213052, 1.45491372, 0.92688608, 1.24837318,
           1.16347847, 0.64109225, 1.34919512, 0.64268965, 1.16389679,
           0.62343086, 0.71148083, 1.12541364, 1.6031393 , 0.49738686,
           0.27876407, 0.6905685 , 0.83282816, 0.50192996, 0.46509009,
           0.24526439, 1.37693188, 2.73330305, 2.16808214, 0.62560441,
           0.80460029, 0.78923418, 3.16941984, 1.02514364, 0.7707383 ,
           0.61023462, 1.19977369, 0.20582799, 0.29406072, 0.7562941 ,
           0.35342548, 0.6358699 , 1.06867462, 0.64798988, 1.47905358,
           0.77481053, 2.1896601 , 1.43104297, 0.65286501, 1.83158218,
           2.15196672, 0.6153938 , 1.56828172, 1.40920414, 0.41271953,
           0.56100613, 1.12574598, 2.11343816, 0.85797777, 1.29551275,
           0.13743306, 0.63576759, 0.72418899, 1.31975276, 0.20389522,
           1.48811493, 0.81265695, 0.52772695, 1.10477982, 0.47609798,
           0.51600744, 0.3396025 , 0.16638474, 0.54022001, 1.76573832,
           0.21789346, 0.5573865 , 0.10189065, 0.79429233, 0.49398699,
           1.10465972, 0.55496971, 0.33406473, 0.94839305, 1.7466067 ,
           1.33781284, 0.33221311, 1.2549852 , 0.8064308 , 0.90701214,
           0.51382142, 0.65899376, 1.33809783, 0.77014704, 1.43022413,
           0.32649481, 0.65489396, 0.65628904, 0.73753344, 0.57173701,
           0.61439945, 1.00893487, 1.1952722 , 0.42976716, 0.88804925,
           0.49646607, 1.31244651, 2.99253734, 0.7012362 , 0.28086742]), 'only_colors': False}, KNearNeighEstimator[0m


.. parsed-literal::

    [2m2026-12-09 18:34:31[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 254[0m


.. parsed-literal::

    [2m2026-12-09 18:34:31[0m [[32m[1minfo     [0m] [1mProcess 0 estimating PZ PDF for rows 0 - 254[0m


.. parsed-literal::

    [2m2026-12-09 18:34:31[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, KNearNeighEstimator[0m


.. parsed-literal::

    [2m2026-12-09 18:34:31[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, KNearNeighEstimator[0m

.. parsed-literal::

    


.. parsed-literal::

    [2m2026-12-09 18:34:31[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: {'kdtree': <sklearn.neighbors._kd_tree.KDTree object at 0x385287420>, 'bestsig': np.float64(0.05333333333333334), 'nneigh': 7, 'truezs': array([0.43312477, 0.3657149 , 0.31383322, 0.86331375, 0.55479006,
           0.96126329, 0.6826192 , 0.48074277, 0.13760507, 0.45323819,
           0.21566767, 0.96472011, 0.21204538, 0.62708727, 1.21433628,
           0.36856636, 0.38510922, 0.22684545, 1.11818127, 1.03849834,
           1.40854337, 0.54252729, 0.28645508, 1.29407572, 0.21896413,
           0.40501388, 0.38813497, 0.29555399, 0.67861719, 0.26752457,
           0.24068144, 0.94335604, 0.26404543, 0.16697944, 0.73083199,
           0.9657913 , 0.51083603, 1.25778601, 0.83689912, 0.63526249,
           0.67527499, 1.21428989, 0.75231947, 0.12538401, 0.29385941,
           1.82065167, 1.06815572, 0.49593871, 1.27591078, 1.05064628,
           0.79173769, 0.36421037, 0.84663389, 1.2046365 , 0.82070029,
           0.99700611, 0.86173403, 0.51853543, 0.58481016, 0.22968697,
           0.83334751, 0.11094813, 0.72375243, 2.05925135, 0.77313817,
           0.28698414, 0.63098982, 0.65786527, 0.27729017, 0.21474345,
           1.01808366, 1.04939789, 0.40708916, 0.60049136, 0.54526217,
           0.61820793, 0.36184488, 0.41783295, 0.93514408, 0.50030766,
           0.69394355, 0.72355716, 0.64736311, 1.04472176, 0.22813178,
           1.00030768, 0.74100522, 1.30000778, 0.37474398, 0.59918666,
           0.83756686, 0.31280897, 0.31760722, 0.25225831, 0.66525051,
           1.13695949, 0.1533759 , 0.2668047 , 0.63033754, 0.55207592,
           0.2656962 , 0.72454626, 0.344727  , 1.08723299, 1.2928608 ,
           0.61859994, 0.12773545, 0.15995961, 0.64541622, 0.80764274,
           0.88054038, 1.6907332 , 0.39072115, 0.61772817, 0.46100267,
           0.43357423, 0.50412241, 1.30655819, 1.17788038, 0.69704591,
           0.53954175, 0.18256079, 1.85996064, 0.92292581, 1.57240947,
           0.8097156 , 0.62646976, 0.91756117, 0.21824919, 0.78750318,
           1.30717719, 0.75826431, 0.99108655, 0.16877638, 0.2942866 ,
           1.10197769, 1.15074796, 0.24969745, 0.59008125, 1.02660323,
           0.94040571, 0.46384824, 0.54199713, 0.33108105, 1.41588999,
           0.85831488, 1.20151298, 0.47966635, 0.84582811, 0.29749454,
           0.26924532, 0.90175125, 1.06562659, 0.45396298, 0.39586183,
           0.57970132, 0.35543212, 0.35328606, 0.90061249, 0.74599241,
           0.72134864, 0.76353536, 0.64163009, 1.50615046, 0.56687747,
           0.10407725, 1.17205455, 0.54722465, 0.7361147 , 0.5138713 ,
           0.68885677, 0.12423623, 0.68405352, 0.35652542, 0.77977957,
           0.6926344 , 0.67975654, 1.18748612, 0.75385135, 0.18301492,
           0.83941783, 0.35080341, 0.30596619, 0.89955064, 1.50482137,
           0.4420053 , 1.20121562, 0.65075005, 0.45776781, 0.32276765,
           0.86214146, 0.07408857, 0.11577503, 1.07433101, 0.29457817,
           0.15960877, 0.88520225, 0.86738378, 1.07452938, 0.26925036,
           0.30143872, 0.30592725, 1.5225172 , 0.58824139, 1.39245835,
           0.13804396, 0.20928732, 0.36213052, 1.45491372, 0.92688608,
           1.24837318, 0.64109225, 0.64268965, 0.71148083, 0.27876407,
           0.6905685 , 0.83282816, 0.50192996, 0.46509009, 0.24526439,
           3.16941984, 1.02514364, 0.61023462, 0.29406072, 0.7562941 ,
           0.6358699 , 1.06867462, 0.64798988, 0.77481053, 0.65286501,
           0.6153938 , 1.56828172, 1.40920414, 0.41271953, 1.12574598,
           0.85797777, 0.72418899, 1.31975276, 0.20389522, 0.81265695,
           0.52772695, 0.51600744, 0.3396025 , 0.16638474, 0.5573865 ,
           0.49398699, 0.33406473, 1.33781284, 0.33221311, 0.8064308 ,
           0.90701214, 0.51382142, 0.65899376, 1.33809783, 0.77014704,
           0.32649481, 0.65628904, 0.73753344, 0.42976716, 0.88804925,
           0.7012362 , 0.28086742]), 'only_colors': False}, KNearNeighEstimator[0m


.. parsed-literal::

    [2m2026-12-09 18:34:31[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 254[0m


.. parsed-literal::

    [2m2026-12-09 18:34:31[0m [[32m[1minfo     [0m] [1mProcess 0 estimating PZ PDF for rows 0 - 254[0m


.. parsed-literal::

    [2m2026-12-09 18:34:31[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, KNearNeighEstimator[0m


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
    print(estimated_photoz["lsst_error_model"])


.. parsed-literal::

    {'output': Ensemble(the_class=mixmod,shape=(254, 7))}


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
    print(estimated_photoz["lsst_error_model"]["output"].metadata)


.. parsed-literal::

    {'pdf_name': array([b'mixmod'], dtype='|S6'), 'pdf_version': array([0])}


.. code:: ipython3

    # this is the actual distribution data of that output Ensemble, which contains
    # the data points that describe each photometric redshift probability distribution
    print(estimated_photoz["lsst_error_model"]["output"].objdata)


.. parsed-literal::

    {'weights': array([[0.19466162, 0.17152114, 0.14020039, ..., 0.12522876, 0.12408022,
            0.11324976],
           [0.21586603, 0.16211396, 0.13779765, ..., 0.12210995, 0.11405255,
            0.1116724 ],
           [0.23255009, 0.19974742, 0.12032294, ..., 0.11229953, 0.10821102,
            0.10767001],
           ...,
           [0.16057855, 0.14833836, 0.14579339, ..., 0.13728473, 0.13324212,
            0.13126078],
           [0.18728468, 0.17683311, 0.16911402, ..., 0.11858045, 0.11801857,
            0.10858663],
           [0.20916139, 0.14467489, 0.13623997, ..., 0.12678583, 0.12488392,
            0.1245759 ]], shape=(254, 7)), 'stds': array([[0.075, 0.075, 0.075, ..., 0.075, 0.075, 0.075],
           [0.075, 0.075, 0.075, ..., 0.075, 0.075, 0.075],
           [0.075, 0.075, 0.075, ..., 0.075, 0.075, 0.075],
           ...,
           [0.075, 0.075, 0.075, ..., 0.075, 0.075, 0.075],
           [0.075, 0.075, 0.075, ..., 0.075, 0.075, 0.075],
           [0.075, 0.075, 0.075, ..., 0.075, 0.075, 0.075]], shape=(254, 7)), 'means': array([[1.30717719, 1.57240947, 1.45048333, ..., 1.27717791, 1.57575568,
            1.27591078],
           [0.7707383 , 0.80764274, 1.40788298, ..., 1.21797316, 1.43022413,
            0.90061249],
           [0.94335604, 0.99700611, 0.92292581, ..., 1.07433101, 1.06815572,
            1.01808366],
           ...,
           [1.97761728, 0.26924532, 0.65793872, ..., 1.76451102, 0.47190886,
            0.59066268],
           [0.45396298, 0.45323819, 0.50192996, ..., 0.54199713, 0.30592725,
            0.40501388],
           [0.36421037, 0.97946098, 0.35543212, ..., 0.16877638, 0.53692525,
            0.3396025 ]], shape=(254, 7))}


Typically the ancillary data table includes a photo-z point estimate
derived from the PDFs, by default this is the mode of the distribution,
called ‘zmode’ in the ancillary dictionary below:

.. code:: ipython3

    # this is the ancillary dictionary of the output Ensemble, which in this case
    # contains the zmode, redshift, and distribution type
    print(estimated_photoz["lsst_error_model"]["output"].ancil)


.. parsed-literal::

    {'zmode': array([[1.28],
           [0.8 ],
           [0.98],
           [0.71],
           [0.78],
           [0.84],
           [1.47],
           [0.62],
           [0.74],
           [0.29],
           [0.84],
           [0.8 ],
           [0.56],
           [1.82],
           [0.31],
           [0.22],
           [0.67],
           [0.74],
           [0.75],
           [1.03],
           [0.7 ],
           [0.66],
           [0.24],
           [0.2 ],
           [1.24],
           [0.36],
           [0.4 ],
           [1.16],
           [0.73],
           [0.51],
           [1.84],
           [0.51],
           [0.91],
           [0.26],
           [0.32],
           [1.05],
           [0.28],
           [1.01],
           [1.15],
           [0.84],
           [0.25],
           [0.65],
           [0.83],
           [1.12],
           [0.66],
           [1.05],
           [0.71],
           [1.5 ],
           [0.3 ],
           [0.53],
           [0.82],
           [0.67],
           [1.06],
           [0.71],
           [0.64],
           [0.37],
           [0.82],
           [1.25],
           [0.55],
           [0.56],
           [0.94],
           [0.5 ],
           [1.04],
           [0.12],
           [0.69],
           [0.29],
           [0.56],
           [0.6 ],
           [0.79],
           [0.69],
           [0.32],
           [0.96],
           [0.3 ],
           [1.03],
           [0.68],
           [1.3 ],
           [0.67],
           [1.41],
           [0.51],
           [1.32],
           [0.18],
           [0.69],
           [0.45],
           [0.66],
           [0.59],
           [0.6 ],
           [0.66],
           [0.56],
           [0.44],
           [0.2 ],
           [0.56],
           [0.52],
           [0.47],
           [0.92],
           [0.97],
           [0.29],
           [0.36],
           [1.87],
           [1.37],
           [0.19],
           [1.33],
           [0.57],
           [0.33],
           [0.67],
           [0.3 ],
           [0.49],
           [0.68],
           [1.33],
           [0.67],
           [0.59],
           [0.48],
           [0.55],
           [0.61],
           [0.21],
           [1.02],
           [0.78],
           [0.29],
           [1.03],
           [0.28],
           [0.88],
           [0.34],
           [1.09],
           [0.96],
           [0.43],
           [1.03],
           [0.59],
           [0.64],
           [0.71],
           [0.91],
           [0.72],
           [0.79],
           [0.74],
           [0.7 ],
           [0.7 ],
           [0.65],
           [0.73],
           [0.36],
           [0.49],
           [0.91],
           [0.28],
           [0.55],
           [0.27],
           [0.27],
           [1.86],
           [0.59],
           [0.5 ],
           [0.37],
           [0.35],
           [0.43],
           [1.1 ],
           [0.47],
           [0.65],
           [0.44],
           [0.26],
           [0.79],
           [0.56],
           [0.29],
           [0.17],
           [1.35],
           [1.36],
           [0.26],
           [0.63],
           [0.28],
           [0.72],
           [0.44],
           [0.28],
           [0.22],
           [0.57],
           [1.87],
           [1.51],
           [0.7 ],
           [1.19],
           [0.52],
           [0.7 ],
           [0.85],
           [0.97],
           [0.33],
           [0.46],
           [0.28],
           [0.51],
           [0.24],
           [0.73],
           [0.25],
           [0.7 ],
           [0.51],
           [1.69],
           [1.83],
           [0.31],
           [0.69],
           [0.6 ],
           [0.68],
           [0.51],
           [0.41],
           [0.71],
           [1.14],
           [0.28],
           [1.34],
           [0.29],
           [0.47],
           [0.44],
           [0.48],
           [0.46],
           [0.32],
           [1.25],
           [0.76],
           [0.39],
           [0.21],
           [0.35],
           [1.23],
           [0.78],
           [1.14],
           [0.43],
           [0.56],
           [0.69],
           [0.48],
           [0.82],
           [0.57],
           [0.56],
           [1.4 ],
           [0.71],
           [0.53],
           [1.02],
           [0.27],
           [0.73],
           [0.6 ],
           [0.27],
           [0.84],
           [0.49],
           [0.22],
           [0.97],
           [0.33],
           [0.75],
           [0.95],
           [0.68],
           [0.7 ],
           [0.9 ],
           [0.27],
           [0.32],
           [1.35],
           [0.24],
           [0.89],
           [0.59],
           [1.1 ],
           [0.68],
           [0.6 ],
           [0.48],
           [0.22],
           [0.77],
           [0.76],
           [0.25],
           [1.4 ],
           [0.3 ],
           [0.45],
           [0.34]]), 'redshift': 0      1.310055
    1      0.910644
    2      0.953538
    3      0.997785
    4      0.773948
             ...   
    249    0.734274
    250    1.378207
    251    0.575514
    252    0.575634
    253    0.362431
    Name: redshift, Length: 254, dtype: float64, 'distribution_type': array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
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
           0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])}


The nice thing about the ``Ensemble`` is that you don’t actually need to
access these dictionaries at all. You can just use the ``.pdf()``
method, which calculates the value(s) of the distribution(s) at any
redshift(s) you provide, and works the same for all types of
``Ensemble``. This is quite useful for plotting, since the different
estimation algorithms can store data in different ways, which makes
plotting the actual data points more confusing, but we can always use
the ``.pdf()`` method.

Now let’s use this method to plot one redshift PDF from each of our four
estimated redshift distribution datasets to compare them:

.. code:: ipython3

    xvals = np.linspace(0, 3, 200)  # we want to cover the whole available redshift space
    gal_id = 100 # the galaxy we'll look at 
    for key, df in estimated_photoz.items():
        plt.plot(xvals, df["output"][gal_id].pdf(xvals), label=key)
    
    # plot the true redshift
    plt.axvline(
        targ_data_orig["output"]["redshift"].iloc[gal_id],
        color="k",
        ls="--",
        label="true redshift",
    )
    
    plt.legend(loc="best", title="calibration dataset")
    plt.xlabel("redshift")
    plt.ylabel("p(z)")




.. parsed-literal::

    Text(0, 0.5, 'p(z)')




.. image:: Exploring_the_Effects_of_Degraders_files/Exploring_the_Effects_of_Degraders_66_1.png


This plot shows us the estimated photo-z PDF for the first galaxy with
each of the different calibration sets, compared to the redshift from
the “true” target dataset we sampled at the beginning.

Plotting one distribution at a time isn’t the best way to get a sense of
how the whole set of galaxy redshift distributions changes, so let’s
summarize these distributions. This will give us a sense of how all of
the estimated redshift distributions change with each different
calibration data set. There are a number of summarizing algorithms, but
here we’ll use two of the most basic:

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

    # set up dictionaries for output
    point_est_dict = {}
    naive_stack_dict = {}
    
    for key, item in estimated_photoz.items():
    
        # get the summary of the point estimates
        point_estimate_ens = ri.estimation.algos.point_est_hist.point_est_hist_summarizer(
            input_data=item["output"]
        )
        point_est_dict[key] = point_estimate_ens
    
        # get a summary of the PDFs
        naive_stack_ens = ri.estimation.algos.naive_stack.naive_stack_summarizer(
            input_data=item["output"]
        )
        naive_stack_dict[key] = naive_stack_ens


.. parsed-literal::

    [2m2026-12-09 18:34:31[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, PointEstHistSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:34:31[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 254[0m


.. parsed-literal::

    [2m2026-12-09 18:34:31[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, PointEstHistSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:34:31[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_NZ: inprogress_single_NZ.hdf5, PointEstHistSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:34:31[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, NaiveStackSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:34:31[0m [[32m[1minfo     [0m] [1mProcess 0 running summarizer on chunk 0 - 254[0m


.. parsed-literal::

    [2m2026-12-09 18:34:32[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, NaiveStackSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:34:32[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_NZ: inprogress_single_NZ.hdf5, NaiveStackSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:34:32[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, PointEstHistSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:34:32[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 254[0m


.. parsed-literal::

    [2m2026-12-09 18:34:32[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, PointEstHistSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:34:32[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_NZ: inprogress_single_NZ.hdf5, PointEstHistSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:34:32[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, NaiveStackSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:34:32[0m [[32m[1minfo     [0m] [1mProcess 0 running summarizer on chunk 0 - 254[0m


.. parsed-literal::

    [2m2026-12-09 18:34:32[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, NaiveStackSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:34:32[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_NZ: inprogress_single_NZ.hdf5, NaiveStackSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:34:32[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, PointEstHistSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:34:32[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 254[0m


.. parsed-literal::

    [2m2026-12-09 18:34:32[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, PointEstHistSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:34:32[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_NZ: inprogress_single_NZ.hdf5, PointEstHistSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:34:32[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, NaiveStackSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:34:32[0m [[32m[1minfo     [0m] [1mProcess 0 running summarizer on chunk 0 - 254[0m


.. parsed-literal::

    [2m2026-12-09 18:34:32[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, NaiveStackSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:34:32[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_NZ: inprogress_single_NZ.hdf5, NaiveStackSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:34:32[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, PointEstHistSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:34:32[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 254[0m


.. parsed-literal::

    [2m2026-12-09 18:34:32[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, PointEstHistSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:34:32[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_NZ: inprogress_single_NZ.hdf5, PointEstHistSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:34:32[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, NaiveStackSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:34:32[0m [[32m[1minfo     [0m] [1mProcess 0 running summarizer on chunk 0 - 254[0m


.. parsed-literal::

    [2m2026-12-09 18:34:33[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, NaiveStackSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 18:34:33[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_NZ: inprogress_single_NZ.hdf5, NaiveStackSummarizer[0m


Now let’s take a look at the output dictionaries for both these
functions for one of the distributions:

.. code:: ipython3

    print(point_est_dict["lsst_error_model"])
    print(naive_stack_dict["lsst_error_model"])


.. parsed-literal::

    {'output': Ensemble(the_class=hist,shape=(1000, 301)), 'single_NZ': Ensemble(the_class=hist,shape=(1, 301))}
    {'output': Ensemble(the_class=interp,shape=(1000, 302)), 'single_NZ': Ensemble(the_class=interp,shape=(1, 302))}


These functions output ``Ensembles``, just like the KNN estimation
algorithm. However, they output two separate ``Ensembles``: the
“single_NZ” one contains just one distribution, the actual stacked
distribution that has been created. The ‘output’ one contains a number
of bootstrapped distributions, to make further analysis easier.

We’re going to focus on the “single_NZ” distribution here. We’ll start
by plotting the point estimate summarized distributions for all of the
runs, which are histograms:

.. code:: ipython3

    # get bin centers and widths
    bin_width = (
        point_est_dict["lsst_error_model"]["single_NZ"].metadata["bins"][1]
        - point_est_dict["lsst_error_model"]["single_NZ"].metadata["bins"][0]
    )
    bin_centers = (
        point_est_dict["lsst_error_model"]["single_NZ"].metadata["bins"][:-1]
        + point_est_dict["lsst_error_model"]["single_NZ"].metadata["bins"][1:]
    ) / 2
    
    for key, df in point_est_dict.items():
        plt.bar(
            bin_centers,
            df["single_NZ"].objdata["pdfs"],
            width=bin_width,
            alpha=0.7,
            label=key,
        )
    
    plt.legend(loc="best")
    plt.xlabel("redshift")
    plt.ylabel("N(z)")




.. parsed-literal::

    Text(0, 0.5, 'N(z)')




.. image:: Exploring_the_Effects_of_Degraders_files/Exploring_the_Effects_of_Degraders_72_1.png


It’s a little difficult to see the differences between so many
distributions in this format, but you can get a sense that there are
some distinct differences in the distributions of redshifts.

Let’s plot the summarized distributions from the Naive Stacking
algorithm, which are smoothed distributions since they are created by
stacking the full photo-z PDFs instead of point estimates:

.. code:: ipython3

    for key, df in naive_stack_dict.items():
        plt.plot(
            df["single_NZ"].metadata["xvals"], df["single_NZ"].objdata["yvals"], label=key
        )
    
    plt.legend(loc="best")
    plt.xlabel("redshift")
    plt.ylabel("N(z)")




.. parsed-literal::

    Text(0, 0.5, 'N(z)')




.. image:: Exploring_the_Effects_of_Degraders_files/Exploring_the_Effects_of_Degraders_74_1.png


It’s a bit easier to see the differences between the distributions of
redshifts in this plot. We can see that the overall shape of the
distributions is the same, but there are some significant differences,
in particular at higher redshifts.

If you’d like to save these summarized distributions so you can use them
elsewhere, or compare them using your own algorithms, you likely want
them as just an array instead of an Ensemble. These Ensembles are of the
type “interp”, which means that they have their data already stored in a
grid of x and y values. So it’s easy to just pull those values out into
an array, like so:

.. code:: ipython3

    # returns the array of y values of the summarized photo-z distribution for all the galaxies 
    y_arr = naive_stack_dict["lsst_error_model"]["single_NZ"].objdata['yvals']
    type(y_arr) 




.. parsed-literal::

    numpy.ndarray



However, if you want to do this for any type of Ensemble, the method
that works the most consistently is to use the ``.pdf()`` function,
which will return the values of the PDF at a given set of redshifts. We
can use this to get a dictionary of arrays, one for each of the
distributions we’ve summarized, and turn it into a pandas DataFrame:

.. code:: ipython3

    import pandas as pd
    
    array_dict = {}
    z_grid_out = np.linspace(0,3,301) # create a set of z values to sample the PDFs on 
    # add the z grid into the dictionary
    array_dict["z_grid_values"] = z_grid_out
    
    # calculate the PDF values for each of the different distributions 
    for key, item in naive_stack_dict.items():
        array_dict[key] = item["single_NZ"].pdf(z_grid_out) 
    
    df_summarized_dist = pd.DataFrame(array_dict)
    df_summarized_dist.head()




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
          <th>z_grid_values</th>
          <th>lsst_error_model</th>
          <th>inv_redshift_inc</th>
          <th>line_confusion</th>
          <th>quantity_cut</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th>0</th>
          <td>0.00</td>
          <td>0.039424</td>
          <td>0.053324</td>
          <td>0.039902</td>
          <td>0.019529</td>
        </tr>
        <tr>
          <th>1</th>
          <td>0.01</td>
          <td>0.049376</td>
          <td>0.065842</td>
          <td>0.049970</td>
          <td>0.027765</td>
        </tr>
        <tr>
          <th>2</th>
          <td>0.02</td>
          <td>0.061109</td>
          <td>0.080443</td>
          <td>0.061832</td>
          <td>0.038540</td>
        </tr>
        <tr>
          <th>3</th>
          <td>0.03</td>
          <td>0.074773</td>
          <td>0.097275</td>
          <td>0.075633</td>
          <td>0.052261</td>
        </tr>
        <tr>
          <th>4</th>
          <td>0.04</td>
          <td>0.090499</td>
          <td>0.116454</td>
          <td>0.091496</td>
          <td>0.069267</td>
        </tr>
      </tbody>
    </table>
    </div>



Now you can save the pandas DataFrame to whatever file type you would
like, or pass it on to another algorithm.

4. Seeing how the algorithm calibration affected the output redshift distributions
----------------------------------------------------------------------------------

You can compare your estimated redshift distributions however you want,
but RAIL has a bunch of built in metrics that compare the distributions,
so we’ll use that here. They are a part of the `evaluation
stage <https://rail-hub.readthedocs.io/en/latest/source/rail_stages/creation.html>`__.
For a more detailed look at all of the available metrics and how to use
them, take a look at the ``01_Evaluation_by_Type.ipynb`` notebook.

| Here we’re just going to use two of the available metrics: 1. The
  `Brier score <https://en.wikipedia.org/wiki/Brier_score>`__, which
  assesses the accuracy of probabilistic predictions. The lower the
  score, the better the predictions.
| 2. The `Conditional Density Estimation
  loss <https://vitaliset.github.io/conditional-density-estimation/>`__,
  which is the averaged squared loss between the true and predicted
  conditional probability density functions. The lower the score, the
  better the predicted probability density, in this case, the
  photometric redshift distributions.

For the evaluation metrics, in general we need the estimated redshift
distributions, and the actual redshifts – these are the pre-degradation
redshifts from our initially sampled distribution. This is why we did
all of that data wrangling earlier to get our estimated redshifts to
line up with our pre-degradation photometry data.

.. code:: ipython3

    # set up dictionaries for output
    eval_dict = {}
    
    for key, item in estimated_photoz.items():
        # evaluate the results
        evaluator_stage_dict = dict(
            metrics=["cdeloss", "brier"],
            _random_state=None,
            metric_config={
                "brier": {"limits": (0, 3.1)},
            },
        )
    
        the_eval = ri.evaluation.dist_to_point_evaluator.dist_to_point_evaluator(
            data=item["output"],
            truth=reindexed_targ_data_orig,
            **evaluator_stage_dict,
            hdf5_groupname="",
        )
    
        # put the evaluation results in a dictionary so we have them
        eval_dict[key] = the_eval


.. parsed-literal::

    [2m2026-12-09 18:34:33[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:34:33[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  truth:      redshift  mag_u_lsst  mag_g_lsst  mag_r_lsst  mag_i_lsst  mag_z_lsst  \
    0    1.310055   25.007792   24.303117   23.513295   22.871765   22.347433   
    1    0.910644   25.991540   25.676207   25.119148   24.452978   24.070055   
    2    0.953538   23.975155   23.768709   23.231663   22.569079   22.052560   
    3    0.997785   27.765208   26.842546   25.188286   24.262851   23.398371   
    4    0.773948   25.260764   24.839226   24.138171   23.297311   23.010630   
    ..        ...         ...         ...         ...         ...         ...   
    249  0.290921   27.194206   26.179202   25.301930   25.038192   24.758154   
    250  1.378207   27.411130   26.249889   25.509186   24.403721   23.794729   
    251  0.575514   25.360151   25.298136   24.820434   24.594240   24.477897   
    252  0.575634   24.887032   23.727156   22.460074   21.782764   21.549172   
    253  0.362431   24.693484   24.014064   23.262244   23.137062   22.932046   
    
         mag_y_lsst  
    0     21.701475  
    1     23.903321  
    2     21.858677  
    3     22.997695  
    4     22.923961  
    ..          ...  
    249   24.699196  
    250   23.000389  
    251   24.445711  
    252   21.278299  
    253   23.022031  
    
    [254 rows x 7 columns], DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:34:33[0m [[32m[1minfo     [0m] [1mRequested metrics: ['cdeloss', 'brier'][0m


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    [2m2026-12-09 18:34:33[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:34:33[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  summary: inprogress_summary.hdf5, DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:34:33[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_distribution_summary: inprogress_single_distribution_summary.hdf5, DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:34:33[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:34:33[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  truth:      redshift  mag_u_lsst  mag_g_lsst  mag_r_lsst  mag_i_lsst  mag_z_lsst  \
    0    1.310055   25.007792   24.303117   23.513295   22.871765   22.347433   
    1    0.910644   25.991540   25.676207   25.119148   24.452978   24.070055   
    2    0.953538   23.975155   23.768709   23.231663   22.569079   22.052560   
    3    0.997785   27.765208   26.842546   25.188286   24.262851   23.398371   
    4    0.773948   25.260764   24.839226   24.138171   23.297311   23.010630   
    ..        ...         ...         ...         ...         ...         ...   
    249  0.290921   27.194206   26.179202   25.301930   25.038192   24.758154   
    250  1.378207   27.411130   26.249889   25.509186   24.403721   23.794729   
    251  0.575514   25.360151   25.298136   24.820434   24.594240   24.477897   
    252  0.575634   24.887032   23.727156   22.460074   21.782764   21.549172   
    253  0.362431   24.693484   24.014064   23.262244   23.137062   22.932046   
    
         mag_y_lsst  
    0     21.701475  
    1     23.903321  
    2     21.858677  
    3     22.997695  
    4     22.923961  
    ..          ...  
    249   24.699196  
    250   23.000389  
    251   24.445711  
    252   21.278299  
    253   23.022031  
    
    [254 rows x 7 columns], DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:34:33[0m [[32m[1minfo     [0m] [1mRequested metrics: ['cdeloss', 'brier'][0m


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    [2m2026-12-09 18:34:33[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:34:33[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  summary: inprogress_summary.hdf5, DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:34:33[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_distribution_summary: inprogress_single_distribution_summary.hdf5, DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:34:33[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:34:33[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  truth:      redshift  mag_u_lsst  mag_g_lsst  mag_r_lsst  mag_i_lsst  mag_z_lsst  \
    0    1.310055   25.007792   24.303117   23.513295   22.871765   22.347433   
    1    0.910644   25.991540   25.676207   25.119148   24.452978   24.070055   
    2    0.953538   23.975155   23.768709   23.231663   22.569079   22.052560   
    3    0.997785   27.765208   26.842546   25.188286   24.262851   23.398371   
    4    0.773948   25.260764   24.839226   24.138171   23.297311   23.010630   
    ..        ...         ...         ...         ...         ...         ...   
    249  0.290921   27.194206   26.179202   25.301930   25.038192   24.758154   
    250  1.378207   27.411130   26.249889   25.509186   24.403721   23.794729   
    251  0.575514   25.360151   25.298136   24.820434   24.594240   24.477897   
    252  0.575634   24.887032   23.727156   22.460074   21.782764   21.549172   
    253  0.362431   24.693484   24.014064   23.262244   23.137062   22.932046   
    
         mag_y_lsst  
    0     21.701475  
    1     23.903321  
    2     21.858677  
    3     22.997695  
    4     22.923961  
    ..          ...  
    249   24.699196  
    250   23.000389  
    251   24.445711  
    252   21.278299  
    253   23.022031  
    
    [254 rows x 7 columns], DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:34:33[0m [[32m[1minfo     [0m] [1mRequested metrics: ['cdeloss', 'brier'][0m


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    [2m2026-12-09 18:34:33[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:34:33[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  summary: inprogress_summary.hdf5, DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:34:33[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_distribution_summary: inprogress_single_distribution_summary.hdf5, DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:34:33[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:34:33[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  truth:      redshift  mag_u_lsst  mag_g_lsst  mag_r_lsst  mag_i_lsst  mag_z_lsst  \
    0    1.310055   25.007792   24.303117   23.513295   22.871765   22.347433   
    1    0.910644   25.991540   25.676207   25.119148   24.452978   24.070055   
    2    0.953538   23.975155   23.768709   23.231663   22.569079   22.052560   
    3    0.997785   27.765208   26.842546   25.188286   24.262851   23.398371   
    4    0.773948   25.260764   24.839226   24.138171   23.297311   23.010630   
    ..        ...         ...         ...         ...         ...         ...   
    249  0.290921   27.194206   26.179202   25.301930   25.038192   24.758154   
    250  1.378207   27.411130   26.249889   25.509186   24.403721   23.794729   
    251  0.575514   25.360151   25.298136   24.820434   24.594240   24.477897   
    252  0.575634   24.887032   23.727156   22.460074   21.782764   21.549172   
    253  0.362431   24.693484   24.014064   23.262244   23.137062   22.932046   
    
         mag_y_lsst  
    0     21.701475  
    1     23.903321  
    2     21.858677  
    3     22.997695  
    4     22.923961  
    ..          ...  
    249   24.699196  
    250   23.000389  
    251   24.445711  
    252   21.278299  
    253   23.022031  
    
    [254 rows x 7 columns], DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:34:33[0m [[32m[1minfo     [0m] [1mRequested metrics: ['cdeloss', 'brier'][0m


.. parsed-literal::

    WARNING:root:Input predictions do not sum to 1.


.. parsed-literal::

    [2m2026-12-09 18:34:33[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:34:33[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  summary: inprogress_summary.hdf5, DistToPointEvaluator[0m


.. parsed-literal::

    [2m2026-12-09 18:34:33[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_distribution_summary: inprogress_single_distribution_summary.hdf5, DistToPointEvaluator[0m


Now let’s take a look at the metrics we calculated, and compare them.
The code below just selects the one dictionary output per run that we
want to look at, to make the dictionary a little easier to read.

.. code:: ipython3

    # pull data out of the sub-directory to make the dictionaries easier to read
    results_dict = {key: val["summary"] for key, val in eval_dict.items()}
    
    results_dict




.. parsed-literal::

    {'lsst_error_model': {'cdeloss': array([-2.94711863]),
      'brier': array([208.52359835])},
     'inv_redshift_inc': {'cdeloss': array([-6.87464639]),
      'brier': array([365.07550603])},
     'line_confusion': {'cdeloss': array([-2.87075037]),
      'brier': array([204.92030832])},
     'quantity_cut': {'cdeloss': array([-2.97418444]),
      'brier': array([255.80670981])}}



We can also plot these metrics to better visualize which trianing data
sets gave better scores, ‘better’ here meaning lower for both of the
metrics:

.. code:: ipython3

    for key, value in eval_dict.items():
        plt.scatter(value["summary"]["brier"], value["summary"]["cdeloss"], label=key)
    
    plt.legend(loc="best")
    plt.xlabel("Brier score")
    plt.ylabel("CDE loss")




.. parsed-literal::

    Text(0, 0.5, 'CDE loss')




.. image:: Exploring_the_Effects_of_Degraders_files/Exploring_the_Effects_of_Degraders_85_1.png


This gives us a bit of a clearer picture of which calibration
distributions did better than others. It’s also clear from this why
multiple metrics can be useful, since some of these distributions do
better in one metric than the other.

Next Steps
----------

If you’d like to parallelize your iteration in order to speed things up,
take a look at the `introduction to RAIL
interactive <https://rail-hub.readthedocs.io/projects/rail-notebooks/en/latest/interactive_examples/rendered/estimation_examples/Estimating_Redshifts_and_Comparing_Results_for_Different_Parameters.html>`__
notebook.

To learn more about the creation stage of RAIL, and the available
degraders, take a look at the `RAIL Creation
docs <https://rail-hub.readthedocs.io/en/latest/source/rail_stages/creation.html>`__.

Similarly, if you’d like to learn more about the Evaluation stage, you
can take a look at the `RAIL Evaluation
docs <https://rail-hub.readthedocs.io/en/latest/source/rail_stages/evaluation.html>`__,
or try out the `Evaluation by
type <https://rail-hub.readthedocs.io/projects/rail-notebooks/en/latest/interactive_examples/rendered/evaluation_examples/01_Evaluation_by_Type.html>`__
notebook.
