Spectroscopic Selection Degrader to Emulate zCOSMOS Training Samples
====================================================================

last run successfully: April 26, 2023

The spectroscopic_selection degrader can be used to model the
spectroscopic success rates in training sets based on real data. Given a
2-dimensional grid of spec-z success ratio as a function of two
variables (often magnitude, color, or redshift), the degrader will draw
the appropriate fraction of samples from the input data and return a
sample with incompleteness modeled.

The degrader takes the following arguments:

-  ``N_tot``: number of selected sources
-  ``nondetect_val``: non detected magnitude value to be excluded
   (usually 99.0, -99.0 or NaN).
-  ``downsample``: If true, downsample the selected sources into a total
   number of N_tot.
-  ``success_rate_dir``: The path to the directory containing success
   rate files.
-  ``colnames``: a dictionary that includes necessary columns
   (magnitudes, colors and redshift) for selection. For magnitudes, the
   keys are ugrizy; for colors, the keys are, for example, gr standing
   for g-r; for redshift, the key is ‘redshift’. In this demo, zCOSMOS
   takes {‘i’:‘i’, ‘redshift’:‘redshift’} as minimum necessary input

In this quick notebook we’ll select galaxies based on zCOSMOS selection
function.

**Note:** If you’re planning to run this in a notebook, you may want to
use interactive mode instead. See
`Spectroscopic_Selection_for_zCOSMOS.ipynb <https://github.com/LSSTDESC/rail/blob/main/interactive_examples/creation_examples/Spectroscopic_Selection_for_zCOSMOS.ipynb>`__
in the ``interactive_examples/creation_examples/`` folder for a version
of this notebook in interactive mode.

.. code:: ipython3

    import rail
    import os
    import matplotlib.pyplot as plt
    import numpy as np
    import tables_io
    import pandas as pd
    #from rail.core.data import TableHandle
    from rail.utils.path_utils import find_rail_file
    from rail.core.stage import RailStage
    %matplotlib inline 

Let’s make fake data for zCOSMOS selection.

.. code:: ipython3

    i = np.random.uniform(low=18, high=25.9675, size=(2000000,))
    gz = np.random.uniform(low=-1.98, high=5.98, size=(2000000,))
    u = np.full_like(i, 20.0, dtype=np.double)
    g = np.full_like(i, 20.0, dtype=np.double)
    r = np.full_like(i, 20.0, dtype=np.double)
    y = np.full_like(i, 20.0, dtype=np.double)
    z = g - gz
    redshift = np.random.uniform(size=len(i)) * 2

Standardize the column names:

.. code:: ipython3

    mockdict = {}
    for label, item in zip(['u', 'g','r','i', 'z','y', 'redshift'], [u,g,r,i,z,y, redshift]):
        mockdict[f'{label}'] = item

np.repeat(item, 100).flatten()

.. code:: ipython3

    df = pd.DataFrame(mockdict)

.. code:: ipython3

    df.head()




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
          <th>u</th>
          <th>g</th>
          <th>r</th>
          <th>i</th>
          <th>z</th>
          <th>y</th>
          <th>redshift</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th>0</th>
          <td>20.0</td>
          <td>20.0</td>
          <td>20.0</td>
          <td>19.414804</td>
          <td>19.321381</td>
          <td>20.0</td>
          <td>1.656370</td>
        </tr>
        <tr>
          <th>1</th>
          <td>20.0</td>
          <td>20.0</td>
          <td>20.0</td>
          <td>22.521362</td>
          <td>17.944005</td>
          <td>20.0</td>
          <td>0.229236</td>
        </tr>
        <tr>
          <th>2</th>
          <td>20.0</td>
          <td>20.0</td>
          <td>20.0</td>
          <td>23.703410</td>
          <td>16.175474</td>
          <td>20.0</td>
          <td>1.299532</td>
        </tr>
        <tr>
          <th>3</th>
          <td>20.0</td>
          <td>20.0</td>
          <td>20.0</td>
          <td>21.625153</td>
          <td>20.746382</td>
          <td>20.0</td>
          <td>1.176174</td>
        </tr>
        <tr>
          <th>4</th>
          <td>20.0</td>
          <td>20.0</td>
          <td>20.0</td>
          <td>23.491566</td>
          <td>18.071972</td>
          <td>20.0</td>
          <td>0.283192</td>
        </tr>
      </tbody>
    </table>
    </div>



Now, let’s import the spectroscopic_selections degrader for zCOSMOS.

The ratio file for zCOSMOS is located in the
``RAIL/src/rail/examples/creation/data/success_rate_data/`` directory,
as we are in ``RAIL/examples/creation`` folder named
``zCOSMOS_success.txt``; the binning in i band and redshift are given in
``zCOSMOS_I_sampling.txt`` and ``zCOSMOS_z_sampling.txt``.

We will set a random seed for reproducibility, and set the output file
to write our incomplete catalog to “test_hsc.pq”.

.. code:: ipython3

    import sys
    from rail.creation.degraders import spectroscopic_selections
    from importlib import reload
    from rail.creation.degraders.spectroscopic_selections import SpecSelection_zCOSMOS

.. code:: ipython3

    zcosmos_selecter = SpecSelection_zCOSMOS.make_stage(downsample=False, 
                                                        colnames={'i':'i','redshift':'redshift'})

Let’s run the code and see how long it takes:

.. code:: ipython3

    %%time
    trim_data = zcosmos_selecter(df)


.. parsed-literal::

    [2m2026-12-09 19:18:08[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, SpecSelection_zCOSMOS[0m


.. parsed-literal::

    [2m2026-12-09 19:18:09[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, SpecSelection_zCOSMOS[0m


.. parsed-literal::

    CPU times: user 951 ms, sys: 30.7 ms, total: 982 ms
    Wall time: 970 ms


.. code:: ipython3

    trim_data.data.info()


.. parsed-literal::

    <class 'pandas.DataFrame'>
    Index: 503549 entries, 3 to 1999989
    Data columns (total 7 columns):
     #   Column    Non-Null Count   Dtype  
    ---  ------    --------------   -----  
     0   u         503549 non-null  float64
     1   g         503549 non-null  float64
     2   r         503549 non-null  float64
     3   i         503549 non-null  float64
     4   z         503549 non-null  float64
     5   y         503549 non-null  float64
     6   redshift  503549 non-null  float64
    dtypes: float64(7)
    memory usage: 30.7 MB


And we see that we’ve kept 503967 out of the 2,000,000 galaxies in the
initial sample, so about 25% of the initial sample. To visualize our
cuts, let’s read in the success ratios file and plot our sample overlaid
with an alpha of 0.05, that way the strength of the black dot will give
a visual indication of how many galaxies in each cell we’ve kept.

.. code:: ipython3

    # compare to sum of ratios * 100
    ratio_file=find_rail_file('examples_data/creation_data/data/success_rate_data/zCOSMOS_success.txt')

.. code:: ipython3

    ratios = np.loadtxt(ratio_file)

.. code:: ipython3

    ibin_ = np.arange(18, 22.4, 0.01464226, dtype=np.float64)
    zbin_ = np.arange(0, 1.4, 0.00587002, dtype=np.float64)
    
    ibin, zbin = np.meshgrid(ibin_, zbin_)

.. code:: ipython3

    trim_data.data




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
          <th>u</th>
          <th>g</th>
          <th>r</th>
          <th>i</th>
          <th>z</th>
          <th>y</th>
          <th>redshift</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th>3</th>
          <td>20.0</td>
          <td>20.0</td>
          <td>20.0</td>
          <td>21.625153</td>
          <td>20.746382</td>
          <td>20.0</td>
          <td>1.176174</td>
        </tr>
        <tr>
          <th>8</th>
          <td>20.0</td>
          <td>20.0</td>
          <td>20.0</td>
          <td>20.067370</td>
          <td>21.964484</td>
          <td>20.0</td>
          <td>0.122397</td>
        </tr>
        <tr>
          <th>17</th>
          <td>20.0</td>
          <td>20.0</td>
          <td>20.0</td>
          <td>18.564407</td>
          <td>18.963785</td>
          <td>20.0</td>
          <td>0.523241</td>
        </tr>
        <tr>
          <th>29</th>
          <td>20.0</td>
          <td>20.0</td>
          <td>20.0</td>
          <td>20.978048</td>
          <td>20.905642</td>
          <td>20.0</td>
          <td>0.549830</td>
        </tr>
        <tr>
          <th>33</th>
          <td>20.0</td>
          <td>20.0</td>
          <td>20.0</td>
          <td>19.264316</td>
          <td>17.118382</td>
          <td>20.0</td>
          <td>0.428124</td>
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
          <th>1999979</th>
          <td>20.0</td>
          <td>20.0</td>
          <td>20.0</td>
          <td>21.187979</td>
          <td>18.703694</td>
          <td>20.0</td>
          <td>0.878393</td>
        </tr>
        <tr>
          <th>1999982</th>
          <td>20.0</td>
          <td>20.0</td>
          <td>20.0</td>
          <td>21.763661</td>
          <td>16.621203</td>
          <td>20.0</td>
          <td>0.090282</td>
        </tr>
        <tr>
          <th>1999984</th>
          <td>20.0</td>
          <td>20.0</td>
          <td>20.0</td>
          <td>21.305546</td>
          <td>17.658229</td>
          <td>20.0</td>
          <td>0.713116</td>
        </tr>
        <tr>
          <th>1999988</th>
          <td>20.0</td>
          <td>20.0</td>
          <td>20.0</td>
          <td>19.964911</td>
          <td>19.288227</td>
          <td>20.0</td>
          <td>0.500159</td>
        </tr>
        <tr>
          <th>1999989</th>
          <td>20.0</td>
          <td>20.0</td>
          <td>20.0</td>
          <td>20.120671</td>
          <td>19.706067</td>
          <td>20.0</td>
          <td>0.713322</td>
        </tr>
      </tbody>
    </table>
    <p>503549 rows × 7 columns</p>
    </div>



.. code:: ipython3

    plt.figure(figsize=(12,12))
    plt.title('zCOSMOS', fontsize=20)
    
    c = plt.pcolormesh(zbin, ibin, ratios.T, cmap='turbo',vmin=0, vmax=1, alpha=0.8)
    plt.scatter(trim_data.data['redshift'], trim_data.data['i'], s=2, c='k',alpha =.05)
    plt.xlabel("redshift", fontsize=15)
    plt.ylabel("i band Magnitude", fontsize=18)
    cb = plt.colorbar(c, label='success rate',orientation='horizontal', pad=0.1)
    cb.set_label(label='success rate', size=15)



.. image:: 11_Spectroscopic_Selection_for_zCOSMOS_files/11_Spectroscopic_Selection_for_zCOSMOS_21_0.png


The colormap shows the zCOSMOS success ratios and the strenth of the
black dots shows how many galaxies were actually kept. We see perfect
agreement between our predicted ratios and the actual number of galaxies
kept, the degrader is functioning properly, and we see a nice visual
representation of the resulting spectroscopic sample incompleteness.
