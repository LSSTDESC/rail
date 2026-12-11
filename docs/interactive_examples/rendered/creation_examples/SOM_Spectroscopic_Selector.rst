SOMSpecSelector Demo
====================

**Author**: Sam Schmidt

**Last successfully run**: Feb 9, 2026

This is a short demo of the use of the SOM-based degrader
``SOMSpecSelector`` that is designed to select a subset of an input
galaxy sample via SOM classification such that they match the properties
of a reference sample, e.g. to make mock spectroscopic selections for a
training set.

The code works by training a SOM using the (presumably larger) input
dataset, then classifying each galaxy from both the input dataset and
the reference dataset to find the best SOM cell. It then loops over all
occupied SOM cells, counts the number of reference galaxies in a cell,
and selects the same number of input objects in that cell to include in
the degraded sample (if there are more objects in the reference sample
than are available to pick from in the reference sample, then it simply
takes all available objects, which does mean that you can end up with
some incompleteness if areas of your parameter space have more objects
in the reference sample than the input). This should naturally force the
chosen subsample to match (as much as possible given SOM cell
classification given the input parameters) the properties of the
reference sample.

Note that, like other RAIL degraders, this degrader expects the input to
be in a Pandas dataframe.

We will demonstrate below, starting with some necessary imports. Note
that the ``SOMSpecSelector`` code is in the ``rail_som`` package, so
make sure that you have installed either the full RAIL package, or at
least the ``rail_som`` algorithms with either
``pip install pz-rail-som`` or by going to
https://github.com/LSSTDESC/rail_som and cloning and installing the
package there.

**Note:** If you’re interested in running this in pipeline mode, see
`10_SOM_Spectroscopic_Selector.ipynb <https://github.com/LSSTDESC/rail/blob/main/pipeline_examples/creation_examples/10_SOM_Spectroscopic_Selector.ipynb>`__
in the ``pipeline_examples/creation_examples/`` folder.

.. code:: ipython3

    import os
    from pathlib import Path
    
    import matplotlib.pyplot as plt
    import numpy as np
    import rail.interactive as ri
    import tables_io
    from rail.utils.path_utils import find_rail_file
    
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


First, let’s set up the RAIL DataStore, which is explained in other RAIL
demo notebooks, as our interface to the data. We will read in two files,
one for reference (e.g. a specz sample that we would wish to model), and
an input dataset. Because the samples that are included with RAIL are
both representative, we will first make a few cuts to mimic
incompleteness before adding to the datastore.

**Note:** The SOMSpecSelector stage requires a reference/spectroscopic
set, and the stage expects that stage to be labeled as “spec_data” in
the DataStore! So, once we make a few cuts to our example file, we will
specify the name in the datastore as “spec_data”. Later in the notebook
we will have to set a different name in the ``aliases`` for a second
instance of the stage if we want to use a file with a different label as
the reference/specz file (more on that below):

.. code:: ipython3

    trainfile = find_rail_file("examples_data/testdata/test_dc2_training_9816.hdf5")
    testfile = find_rail_file("examples_data/testdata/test_dc2_validation_9816.hdf5")
    testhdf5 = tables_io.read(testfile)["photometry"]
    trainhdf5 = tables_io.read(trainfile)["photometry"]
    # convert the data to pandas dataframe
    testpq = tables_io.convert(testhdf5, tables_io.types.PD_DATAFRAME)
    trainpq = tables_io.convert(trainhdf5, tables_io.types.PD_DATAFRAME)
    test_data = testpq
    
    # make a few cuts to the "training" data to simulate some incompleteness so that the distributions do not match
    # we'll cut all galaxies with redshift > 1.5 and mag_i_lsst > 24.4 and g-r color > 1.0
    mask = np.logical_and(
        trainpq["redshift"] < 1.5,
        np.logical_and(
            trainpq["mag_i_lsst"] < 24.4,
            trainpq["mag_g_lsst"] - trainpq["mag_r_lsst"] < 1.0,
        ),
    )
    cutpq = trainpq[mask]
    
    ref_data = cutpq

Let’s plot our two samples in redshift and color to compare:

.. code:: ipython3

    plt.figure(figsize=(8, 5))
    zbins = np.linspace(-0.01, 3.01, 51)
    plt.hist(ref_data["redshift"], bins=zbins, alpha=0.5, color="k", label="specz data")
    plt.hist(
        test_data["redshift"], bins=zbins, alpha=0.5, color="orange", label="input data"
    )
    plt.legend(loc="upper right", fontsize=12)
    plt.xlabel("redshift", fontsize=14)
    plt.ylabel("Number", fontsize=14)




.. parsed-literal::

    Text(0, 0.5, 'Number')




.. image:: SOM_Spectroscopic_Selector_files/SOM_Spectroscopic_Selector_5_1.png


.. code:: ipython3

    fig, axs = plt.subplots(2, 1, figsize=(7, 10))
    axs[0].scatter(
        test_data["mag_i_lsst"],
        test_data["mag_g_lsst"] - test_data["mag_r_lsst"],
        s=1,
        label="input data",
        alpha=0.4,
        color="orange",
    )
    axs[0].scatter(
        ref_data["mag_i_lsst"],
        ref_data["mag_g_lsst"] - ref_data["mag_r_lsst"],
        s=4,
        label="specz data",
        alpha=0.4,
        color="k",
    )
    axs[0].legend(loc="upper left", fontsize=12)
    axs[0].set_xlabel("i-band magnitude", fontsize=14)
    axs[0].set_ylabel("g - r", fontsize=14)
    
    
    axs[1].scatter(
        test_data["mag_g_lsst"] - test_data["mag_r_lsst"],
        test_data["mag_r_lsst"] - test_data["mag_i_lsst"],
        s=1,
        label="input data",
        alpha=0.4,
        color="orange",
    )
    axs[1].scatter(
        ref_data["mag_g_lsst"] - ref_data["mag_r_lsst"],
        ref_data["mag_r_lsst"] - ref_data["mag_i_lsst"],
        s=4,
        label="specz data",
        alpha=0.4,
        color="k",
    )
    axs[1].legend(loc="upper right", fontsize=12)
    axs[1].set_xlabel("g - r", fontsize=14)
    axs[1].set_ylabel("r - i", fontsize=14)




.. parsed-literal::

    Text(0, 0.5, 'r - i')




.. image:: SOM_Spectroscopic_Selector_files/SOM_Spectroscopic_Selector_6_1.png


We can see that, given our cuts, our “specz” data is no longer
representaive of the input sample. Now, let’s set up our degrader to try
to select a subset of galaxies that matches the number and distribution
of the specz sample. We’ll start by setting up the ``SOMSpecSelector``
stage. As input, the stage takes in multiple config parameters, these
are:

-  noncolor_cols: a list of column names in the files that will be used
   directly in training the SOM

-  color_cols: a list of column names in the files, these will be taken
   in order and differenced to make, e.g. colors. So, if you want to
   include u-g, g-r, and r-i as inputs to the SOM, you would specify
   [‘u’, ‘g’, ‘r’, ‘i’] as the ``color_cols`` values, and these will be
   differenced before inclusion in the SOM.

-  nondetect_val: if this value is present in either ``noncolor_cols``
   or ``color_cols`` columns as a value, it will be replaced with the
   corresponding “nondetection value” in ``noncolor_nondet``
   and\ ``color_nondet`` respectively.

-  noncolor_nondet: the list of nondetect values that a non-detection in
   ``noncolor_cols`` should be replaced with

-  color_nondet: the list of nondetect values that a non-detection in
   ``color_cols`` should be replaced with

-  som_size: a tuple, e.g. (32, 32), that specifies the shape of the
   SOM. (32, 32) is the default.

Let’s set up our inputs. As an example, let’s train our SOM using i-band
magnitude, redshift, and the colors u-g, g-r, r-i, i-z, and z-y. To do
this, we will specify ``noncolor_cols`` of ‘mag_i_lsst’ and ‘redshift’,
and color_cols with all six magnitudes. The code will difference the six
magnitudes, producing the desired five colors. Thus, our SOM inputs will
be trained on six inputs: ``mag_i_lsst``, ``u-g``, ``g-r``, ``r-i``,
``i-z``, and ``z-y``. Given that our mock data has true redshifts, we
could also include ``redshift`` as an explicit feature, which would lead
to even better results; however, for this demo we will test without
redshift included as a test of how well the method does in recovering
the redshift distribution with only the implicit color -> redshift
relation information included.

We also need to specify the magnitude and color limits, we’ll use the 1
sigma i-band 10 year limit for i-band and just put -1.0 for redshift.
For colors we’ll just put 0.0 for all colors.

.. code:: ipython3

    bands = ["u", "g", "r", "i", "z", "y"]
    noncol_cols = ["mag_i_lsst"]
    col_cols = []
    for band in bands:
        col_cols.append(f"mag_{band}_lsst")
    
    noncol_nondet = [28.62, -1.0]
    col_nondet = np.zeros(5, dtype=float)
    
    som_dict = dict(
        color_cols=col_cols,
        noncolor_cols=noncol_cols,
        nondetect_val=99.0,
        noncolor_nondet=noncol_nondet,
        color_nondet=col_nondet,
    )

.. code:: ipython3

    trimdf = ri.creation.degraders.specz_som.som_spec_selector(
        input_data=test_data,
        spec_data=ref_data,
        **som_dict,
    )


.. parsed-literal::

    [2m2026-12-09 18:33:10[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, SOMSpecSelector[0m


.. parsed-literal::

    [2m2026-12-09 18:33:10[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  spec_data:               id  mag_err_g_lsst  mag_err_i_lsst  mag_err_r_lsst  \
    0     8062500000        0.005001        0.005001        0.005001   
    1     8062500062        0.005084        0.005075        0.005048   
    2     8062500124        0.005057        0.005016        0.005015   
    3     8062500186        0.005011        0.005007        0.005005   
    4     8062500248        0.005182        0.005118        0.005084   
    ...          ...             ...             ...             ...   
    9221  8068171290        0.014150        0.016149        0.013585   
    9226  8068173512        0.033024        0.018766        0.023404   
    9227  8068173890        0.011490        0.020694        0.013339   
    9232  8068176092        0.013162        0.013926        0.012192   
    9233  8068176429        0.041034        0.026585        0.032279   
    
          mag_err_u_lsst  mag_err_y_lsst  mag_err_z_lsst  mag_g_lsst  mag_i_lsst  \
    0           0.005046        0.005003        0.005001   16.960892   16.506310   
    1           0.009552        0.005804        0.005193   20.709402   20.437565   
    2           0.011148        0.005063        0.005023   20.437067   19.312630   
    3           0.005477        0.005041        0.005014   19.128675   18.619995   
    4           0.015486        0.006211        0.005308   21.242783   20.731707   
    ...              ...             ...             ...         ...         ...   
    9221        0.070572        0.034883        0.024580   23.912655   23.770496   
    9226        0.242888        0.024886        0.022271   24.906456   23.950239   
    9227        0.041388        0.065508        0.038227   23.638525   24.064877   
    9232        0.062922        0.028453        0.020556   23.819784   23.587015   
    9233        0.301438        0.038115        0.033100   25.148569   24.352304   
    
          mag_r_lsst  mag_u_lsst  mag_y_lsst  mag_z_lsst  redshift  
    0      16.653412   18.040369   16.423904   16.466377  0.020435  
    1      20.533852   21.615589   20.388210   20.408886  0.019361  
    2      19.709715   21.851952   18.770441   18.953411  0.036721  
    3      18.803484   19.976501   18.479452   18.546589  0.039469  
    4      20.911802   22.294912   20.645004   20.700289  0.026994  
    ...          ...         ...         ...         ...       ...  
    9221   23.959574   24.038853   23.127001   23.639498  1.494560  
    9226   24.611040   25.390799   22.746622   23.526274  1.491540  
    9227   23.936251   23.446657   23.822262   24.135853  1.492076  
    9232   23.819036   23.912283   22.898573   23.433342  1.498544  
    9233   24.974796   25.625952   23.225594   23.975431  1.492876  
    
    [3212 rows x 14 columns], SOMSpecSelector[0m


.. parsed-literal::

    [2m2026-12-09 18:33:11[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, SOMSpecSelector[0m


let’s plot the redshift histogram and mag vs color plot to see how well
our selection matches the reference set:

.. code:: ipython3

    fig, axs = plt.subplots(4, 1, figsize=(8, 24))
    xbins = np.linspace(-0.005, 3.005, 52)
    magbins = np.linspace(14, 25.5, 52)
    axs[0].hist(
        test_data["redshift"],
        bins=xbins,
        alpha=0.15,
        color="orange",
        label="input sample",
    )
    axs[0].hist(
        ref_data["redshift"], bins=xbins, alpha=0.5, color="k", label="specz sample"
    )
    axs[0].hist(
        trimdf["output"]["redshift"],
        bins=xbins,
        alpha=0.15,
        color="b",
        label="degraded sample",
    )
    axs[0].set_xlabel("redshift", fontsize=14)
    axs[0].legend(loc="upper right", fontsize=12)
    axs[0].set_ylabel("number", fontsize=14)
    
    axs[1].scatter(
        test_data["mag_i_lsst"],
        test_data["mag_g_lsst"] - test_data["mag_r_lsst"],
        s=2,
        label="input data",
        alpha=0.4,
        color="orange",
    )
    axs[1].scatter(
        ref_data["mag_i_lsst"],
        ref_data["mag_g_lsst"] - ref_data["mag_r_lsst"],
        s=4,
        label="specz data",
        alpha=0.4,
        color="k",
    )
    axs[1].scatter(
        trimdf["output"]["mag_i_lsst"],
        trimdf["output"]["mag_g_lsst"] - trimdf["output"]["mag_r_lsst"],
        s=4,
        label="degraded data",
        alpha=0.4,
        color="b",
    )
    axs[1].legend(loc="upper left", fontsize=12)
    axs[1].set_ylim(-1, 3.5)
    axs[1].set_xlabel("i-band mag", fontsize=14)
    axs[1].set_ylabel("g - r", fontsize=14)
    
    axs[2].scatter(
        test_data["mag_g_lsst"] - test_data["mag_r_lsst"],
        test_data["mag_r_lsst"] - test_data["mag_i_lsst"],
        s=2,
        label="input data",
        alpha=0.4,
        color="orange",
    )
    axs[2].scatter(
        ref_data["mag_g_lsst"] - ref_data["mag_r_lsst"],
        ref_data["mag_r_lsst"] - ref_data["mag_i_lsst"],
        s=4,
        label="specz data",
        alpha=0.4,
        color="k",
    )
    axs[2].scatter(
        trimdf["output"]["mag_g_lsst"] - trimdf["output"]["mag_r_lsst"],
        trimdf["output"]["mag_r_lsst"] - trimdf["output"]["mag_i_lsst"],
        s=4,
        label="degraded data",
        alpha=0.3,
        color="b",
    )
    axs[2].legend(loc="upper right", fontsize=12)
    axs[2].set_xlabel("g - r", fontsize=14)
    axs[2].set_ylabel("r - i", fontsize=14)
    
    axs[3].hist(
        test_data["mag_i_lsst"],
        bins=magbins,
        alpha=0.15,
        color="orange",
        label="input sample",
    )
    axs[3].hist(
        ref_data["mag_i_lsst"], bins=magbins, alpha=0.5, color="k", label="specz sample"
    )
    axs[3].hist(
        trimdf["output"]["mag_i_lsst"],
        bins=magbins,
        alpha=0.15,
        color="b",
        label="degraded sample",
    )
    axs[3].set_xlabel("i-band magnitude", fontsize=14)
    axs[3].legend(loc="upper left", fontsize=12)
    axs[3].set_ylabel("number", fontsize=14)




.. parsed-literal::

    Text(0, 0.5, 'number')




.. image:: SOM_Spectroscopic_Selector_files/SOM_Spectroscopic_Selector_11_1.png


The redshift distribution of our degraded sample matches very well with
the reference data, the magnitude vs color distribution is not as clean;
however, this is very likely due to the small number of objects used to
train the SOM, and performance and matchup should improve with larger
samples. Below we will download a slightly larger data samples, and we
can (optionally) test how well the results agree when more data is
available.

**Note:** The files are rather large, so you will need to uncomment the
lines below in order to download the files and have the second half of
this notebook run. Let’s grab some data from the Roman-DESC sims, we’ll
grab a tar file with two files, one with 37,500 galaxies, and one with
75,000 galaxies:

.. code:: ipython3

    training_file = DOWNLOADS_DIR / "romandesc_specdeep.tar"
    
    if not os.path.exists(training_file):
        os.system(
            f"curl -O https://portal.nersc.gov/cfs/lsst/PZ/romandesc_specdeep.tar --output-dir {DOWNLOADS_DIR}"
        )
    
    os.system(f"tar -xvf {training_file} --directory {DOWNLOADS_DIR}")


.. parsed-literal::

      % Total    % Received % Xferd  Average Speed   Time    Time     Time  Current
                                     Dload  Upload   Total   Spent    Left  Speed
      0     0    0     0    0     0      0      0 --:--:-- --:--:-- --:--:--     0

.. parsed-literal::

     74 32.6M   74 24.1M    0     0  77.9M      0 --:--:-- --:--:-- --:--:-- 77.9M100 32.6M  100 32.6M    0     0  83.4M      0 --:--:-- --:--:-- --:--:-- 83.3M
    x romandesc_spec_data_37k.hdf5
    x romandesc_deep_data_75k.hdf5




.. parsed-literal::

    0



We will read in the two files, make similar cuts to the mock “spec” file
as we did in the example above, and then add the files to the datastore

.. code:: ipython3

    rdspecfile = DOWNLOADS_DIR / "romandesc_spec_data_37k.hdf5"
    rdtestfile = DOWNLOADS_DIR / "romandesc_deep_data_75k.hdf5"
    
    rdtest = tables_io.read(rdtestfile)
    big_test_data = tables_io.convert(rdtest, tables_io.types.PD_DATAFRAME)
    rdspec = tables_io.read(rdspecfile)
    rdspecpq = tables_io.convert(rdspec, tables_io.types.PD_DATAFRAME)
    
    mask = np.logical_and(
        rdspecpq["redshift"] < 1.5,
        np.logical_and(rdspecpq["i"] < 24.4, rdspecpq["g"] - rdspecpq["r"] < 1.0),
    )
    big_spec_data = rdspecpq[mask]

Let’s take a look at the columns available, this file should contain
both the magnitudes and colors for the Roman-DESC sims:

.. code:: ipython3

    big_spec_data.head()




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
          <th>F</th>
          <th>F_err</th>
          <th>H</th>
          <th>HF</th>
          <th>HF_err</th>
          <th>H_err</th>
          <th>J</th>
          <th>JH</th>
          <th>JH_err</th>
          <th>J_err</th>
          <th>...</th>
          <th>ug</th>
          <th>ug_err</th>
          <th>y</th>
          <th>yJ</th>
          <th>yJ_err</th>
          <th>y_err</th>
          <th>z</th>
          <th>z_err</th>
          <th>zy</th>
          <th>zy_err</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th>0</th>
          <td>22.668509</td>
          <td>0.009416</td>
          <td>22.670394</td>
          <td>0.001886</td>
          <td>0.011532</td>
          <td>0.006658</td>
          <td>22.863637</td>
          <td>0.193243</td>
          <td>0.009721</td>
          <td>0.007083</td>
          <td>...</td>
          <td>0.052752</td>
          <td>0.054803</td>
          <td>23.055371</td>
          <td>0.191734</td>
          <td>0.041568</td>
          <td>0.040960</td>
          <td>23.133485</td>
          <td>0.019674</td>
          <td>0.078114</td>
          <td>0.045440</td>
        </tr>
        <tr>
          <th>4</th>
          <td>23.381875</td>
          <td>0.016141</td>
          <td>23.610780</td>
          <td>0.228905</td>
          <td>0.019860</td>
          <td>0.011570</td>
          <td>23.635874</td>
          <td>0.025094</td>
          <td>0.016213</td>
          <td>0.011358</td>
          <td>...</td>
          <td>-0.053434</td>
          <td>0.084056</td>
          <td>23.729567</td>
          <td>0.093693</td>
          <td>0.075335</td>
          <td>0.074473</td>
          <td>23.856372</td>
          <td>0.036887</td>
          <td>0.126805</td>
          <td>0.083108</td>
        </tr>
        <tr>
          <th>5</th>
          <td>23.168731</td>
          <td>0.013580</td>
          <td>23.407798</td>
          <td>0.239067</td>
          <td>0.016865</td>
          <td>0.010000</td>
          <td>23.441274</td>
          <td>0.033476</td>
          <td>0.014063</td>
          <td>0.009887</td>
          <td>...</td>
          <td>0.050993</td>
          <td>0.070531</td>
          <td>23.593863</td>
          <td>0.152589</td>
          <td>0.066782</td>
          <td>0.066046</td>
          <td>23.670904</td>
          <td>0.031320</td>
          <td>0.077041</td>
          <td>0.073096</td>
        </tr>
        <tr>
          <th>6</th>
          <td>23.580251</td>
          <td>0.019068</td>
          <td>23.697910</td>
          <td>0.117659</td>
          <td>0.022723</td>
          <td>0.012359</td>
          <td>23.683574</td>
          <td>-0.014335</td>
          <td>0.017066</td>
          <td>0.011769</td>
          <td>...</td>
          <td>0.536931</td>
          <td>0.124959</td>
          <td>23.838711</td>
          <td>0.155137</td>
          <td>0.082847</td>
          <td>0.082007</td>
          <td>23.975645</td>
          <td>0.040996</td>
          <td>0.136934</td>
          <td>0.091683</td>
        </tr>
        <tr>
          <th>11</th>
          <td>23.560218</td>
          <td>0.018746</td>
          <td>23.498393</td>
          <td>-0.061825</td>
          <td>0.021563</td>
          <td>0.010657</td>
          <td>23.626236</td>
          <td>0.127843</td>
          <td>0.015516</td>
          <td>0.011277</td>
          <td>...</td>
          <td>0.305268</td>
          <td>0.146536</td>
          <td>23.642759</td>
          <td>0.016523</td>
          <td>0.069884</td>
          <td>0.068969</td>
          <td>24.036394</td>
          <td>0.043264</td>
          <td>0.393635</td>
          <td>0.081415</td>
        </tr>
      </tbody>
    </table>
    <p>5 rows × 38 columns</p>
    </div>



As in the first example, we will just use one magnitude, ``i``, and the
five colors to build the SOM. Because the colors are already present we
can just add them directly to the non-color columns. Let’s set things up
appropriately:

.. code:: ipython3

    noncol_cols = ["i", "ug", "gr", "ri", "iz", "zy"]
    col_cols = []
    
    noncol_nondet = [28.62, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    col_nondet = []
    
    som_dict = dict(
        color_cols=col_cols,
        noncolor_cols=noncol_cols,
        nondetect_val=99.0,
        noncolor_nondet=noncol_nondet,
        color_nondet=col_nondet,
    )

**Note:** as mentioned earlier in this demo, the ``SOMSpecSelector``
stage expects the reference/spectroscopic data file to be labeled as
“spec_data” in the DataStore. As we already loaded the previous example
data with that name, we’ll need to tell this second copy of the
``SOMSpecSelector`` stage that we will be using a dataset with a
different label. We do this by setting the new label in a dictionary fed
in as ``aliases`` to the stage. We added the new reference/specz file
with the label “big_spec”, so we can simply add
``aliases=dict(spec_data="big_spec")`` to let the stage know which file
to use as the reference/spec data.

.. code:: ipython3

    roman_trim = ri.creation.degraders.specz_som.som_spec_selector(
        input_data=big_test_data, spec_data=big_spec_data, **som_dict
    )


.. parsed-literal::

    [2m2026-12-09 18:33:12[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, SOMSpecSelector[0m


.. parsed-literal::

    [2m2026-12-09 18:33:12[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  spec_data:                F     F_err          H        HF    HF_err     H_err  \
    0      22.668509  0.009416  22.670394  0.001886  0.011532  0.006658   
    4      23.381875  0.016141  23.610780  0.228905  0.019860  0.011570   
    5      23.168731  0.013580  23.407798  0.239067  0.016865  0.010000   
    6      23.580251  0.019068  23.697910  0.117659  0.022723  0.012359   
    11     23.560218  0.018746  23.498393 -0.061825  0.021563  0.010657   
    ...          ...       ...        ...       ...       ...       ...   
    37493  20.178554  0.005065  20.508860  0.330305  0.007142  0.005036   
    37495  21.867107  0.006291  22.217291  0.350185  0.008543  0.005779   
    37496  18.633685  0.005004  18.633379 -0.000306  0.007075  0.005001   
    37497  22.902916  0.011086  23.004339  0.101423  0.013551  0.007793   
    37498  19.642132  0.005024  19.715033  0.072901  0.007094  0.005008   
    
                   J        JH    JH_err     J_err  ...        ug    ug_err  \
    0      22.863637  0.193243  0.009721  0.007083  ...  0.052752  0.054803   
    4      23.635874  0.025094  0.016213  0.011358  ... -0.053434  0.084056   
    5      23.441274  0.033476  0.014063  0.009887  ...  0.050993  0.070531   
    6      23.683574 -0.014335  0.017066  0.011769  ...  0.536931  0.124959   
    11     23.626236  0.127843  0.015516  0.011277  ...  0.305268  0.146536   
    ...          ...       ...       ...       ...  ...       ...       ...   
    37493  20.669222  0.160362  0.007128  0.005044  ...  0.073479  0.015864   
    37495  22.442615  0.225323  0.008366  0.006049  ...  0.433673  0.174191   
    37496  18.680442  0.047063  0.007073  0.005001  ...  0.846335  0.007539   
    37497  22.995746 -0.008593  0.010854  0.007555  ...  0.495177  0.066651   
    37498  19.973327  0.258294  0.007086  0.005012  ...  0.566102  0.017935   
    
                   y        yJ    yJ_err     y_err          z     z_err        zy  \
    0      23.055371  0.191734  0.041568  0.040960  23.133485  0.019674  0.078114   
    4      23.729567  0.093693  0.075335  0.074473  23.856372  0.036887  0.126805   
    5      23.593863  0.152589  0.066782  0.066046  23.670904  0.031320  0.077041   
    6      23.838711  0.155137  0.082847  0.082007  23.975645  0.040996  0.136934   
    11     23.642759  0.016523  0.069884  0.068969  24.036394  0.043264  0.393635   
    ...          ...       ...       ...       ...        ...       ...       ...   
    37493  20.952644  0.283423  0.009380  0.007909  21.213100  0.006066  0.260456   
    37495  22.785941  0.343327  0.032843  0.032281  23.077116  0.018762  0.291175   
    37496  18.859144  0.178701  0.007150  0.005110  19.001512  0.005036  0.142369   
    37497  23.182797  0.187051  0.046479  0.045861  23.342843  0.023528  0.160046   
    37498  20.320331  0.347004  0.007904  0.006112  20.549671  0.005368  0.229340   
    
             zy_err  
    0      0.045440  
    4      0.083108  
    5      0.073096  
    6      0.091683  
    11     0.081415  
    ...         ...  
    37493  0.009967  
    37495  0.037338  
    37496  0.007174  
    37497  0.051544  
    37498  0.008135  
    
    [19562 rows x 38 columns], SOMSpecSelector[0m


.. parsed-literal::

    Warning: data was not float32. A 32-bit copy was made


.. parsed-literal::

    [2m2026-12-09 18:33:14[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, SOMSpecSelector[0m


Let’s make the same plots as above:

.. code:: ipython3

    fig, axs = plt.subplots(4, 1, figsize=(8, 24))
    xbins = np.linspace(-0.005, 3.005, 52)
    magbins = np.linspace(14, 25.5, 52)
    axs[0].hist(
        big_test_data["redshift"],
        bins=xbins,
        alpha=0.15,
        color="orange",
        label="input sample",
    )
    axs[0].hist(
        big_spec_data["redshift"], bins=xbins, alpha=0.5, color="k", label="specz sample"
    )
    axs[0].hist(
        roman_trim["output"]["redshift"],
        bins=xbins,
        alpha=0.15,
        color="b",
        label="degraded sample",
    )
    axs[0].set_xlabel("redshift", fontsize=14)
    axs[0].legend(loc="upper right", fontsize=12)
    axs[0].set_ylabel("number", fontsize=14)
    
    axs[1].scatter(
        big_test_data["i"],
        big_test_data["gr"],
        s=2,
        label="input data",
        alpha=0.4,
        color="orange",
    )
    axs[1].scatter(
        big_spec_data["i"],
        big_spec_data["gr"],
        s=4,
        label="specz data",
        alpha=0.4,
        color="k",
    )
    axs[1].scatter(
        roman_trim["output"]["i"],
        roman_trim["output"]["gr"],
        s=4,
        label="degraded data",
        alpha=0.4,
        color="b",
    )
    axs[1].legend(loc="upper left", fontsize=12)
    axs[1].set_ylim(-0.5, 2.2)
    
    axs[2].scatter(
        big_test_data["gr"],
        big_test_data["ri"],
        s=2,
        label="input data",
        alpha=0.4,
        color="orange",
    )
    axs[2].scatter(
        big_spec_data["gr"],
        big_spec_data["ri"],
        s=4,
        label="specz data",
        alpha=0.4,
        color="k",
    )
    axs[2].scatter(
        roman_trim["output"]["gr"],
        roman_trim["output"]["ri"],
        s=4,
        label="degraded data",
        alpha=0.3,
        color="b",
    )
    axs[2].legend(loc="upper right", fontsize=12)
    axs[2].set_xlabel("g - r", fontsize=14)
    axs[2].set_ylabel("r - i", fontsize=14)
    
    axs[3].hist(
        big_test_data["i"], bins=magbins, alpha=0.15, color="orange", label="input sample"
    )
    axs[3].hist(
        big_spec_data["i"], bins=magbins, alpha=0.5, color="k", label="specz sample"
    )
    axs[3].hist(
        roman_trim["output"]["i"],
        bins=magbins,
        alpha=0.15,
        color="b",
        label="degraded sample",
    )
    axs[3].set_xlabel("i-band magnitude", fontsize=14)
    axs[3].legend(loc="upper left", fontsize=12)
    axs[3].set_ylabel("number", fontsize=14)




.. parsed-literal::

    Text(0, 0.5, 'number')




.. image:: SOM_Spectroscopic_Selector_files/SOM_Spectroscopic_Selector_23_1.png


We again see good agreement on the redshift and i-band magnitude
distributions, and good but not perfect agreement on magnitude-color and
color-color distributions. So, it appears that our mock specz selection
algorithm is working as expected.

Cleanup our files
-----------------

.. code:: ipython3

    for file in [training_file, rdspecfile, rdtestfile]:
        file.unlink()
