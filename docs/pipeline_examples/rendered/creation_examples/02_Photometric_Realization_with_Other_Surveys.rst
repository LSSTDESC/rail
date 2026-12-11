Photometric error stage demo
----------------------------

author: Tianqing Zhang, John-Franklin Crenshaw

This notebook demonstrate the use of
``rail.creation.degraders.photometric_errors``, which adds column for
the photometric noise to the catalog based on the package PhotErr
developed by John-Franklin Crenshaw. The RAIL stage PhotoErrorModel
inherit from the Noisifier base classes, and the LSST, Roman, Euclid
child classes inherit from the PhotoErrorModel

**Note:** If you’re planning to run this in a notebook, you may want to
use interactive mode instead. See
`Photometric_Realization_with_Other_Surveys.ipynb <https://github.com/LSSTDESC/rail/blob/main/interactive_examples/creation_examples/Photometric_Realization_with_Other_Surveys.ipynb>`__
in the ``interactive_examples/creation_examples/`` folder for a version
of this notebook in interactive mode.

.. code:: ipython3

    
    from rail.creation.degraders.photometric_errors import LSSTErrorModel
    from rail.creation.degraders.photometric_errors import RomanErrorModel
    from rail.creation.degraders.photometric_errors import EuclidErrorModel
    
    from rail.core.data import PqHandle
    from rail.core.stage import RailStage
    
    import matplotlib.pyplot as plt
    import pandas as pd
    import numpy as np
    


Create a random catalog with ugrizy+YJHF bands as the the true input
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: ipython3

    data = np.random.normal(23, 3, size = (1000,9))
    
    data_df = pd.DataFrame(data=data,    # values
                columns=['u', 'g', 'r', 'i', 'z', 'y', 'Y', 'J', 'H'])
    data_truth = PqHandle('input')
    data_truth.set_data(data_df)

.. code:: ipython3

    data_df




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
          <th>Y</th>
          <th>J</th>
          <th>H</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th>0</th>
          <td>27.126778</td>
          <td>23.661495</td>
          <td>19.295145</td>
          <td>24.735305</td>
          <td>22.793435</td>
          <td>26.647536</td>
          <td>22.360192</td>
          <td>22.263216</td>
          <td>18.615558</td>
        </tr>
        <tr>
          <th>1</th>
          <td>20.309165</td>
          <td>19.926341</td>
          <td>20.669142</td>
          <td>26.790823</td>
          <td>22.171543</td>
          <td>24.225110</td>
          <td>20.672027</td>
          <td>20.033663</td>
          <td>26.555901</td>
        </tr>
        <tr>
          <th>2</th>
          <td>23.808544</td>
          <td>23.497179</td>
          <td>24.699645</td>
          <td>20.822604</td>
          <td>15.083250</td>
          <td>21.648837</td>
          <td>21.279994</td>
          <td>23.351615</td>
          <td>22.863230</td>
        </tr>
        <tr>
          <th>3</th>
          <td>23.588994</td>
          <td>22.141295</td>
          <td>22.164703</td>
          <td>23.967341</td>
          <td>21.446565</td>
          <td>23.226704</td>
          <td>15.754192</td>
          <td>22.846977</td>
          <td>18.235848</td>
        </tr>
        <tr>
          <th>4</th>
          <td>17.323873</td>
          <td>24.608278</td>
          <td>20.337199</td>
          <td>18.733235</td>
          <td>23.541524</td>
          <td>24.804597</td>
          <td>20.524508</td>
          <td>24.020916</td>
          <td>27.323815</td>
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
        </tr>
        <tr>
          <th>995</th>
          <td>23.698325</td>
          <td>25.220295</td>
          <td>28.391000</td>
          <td>22.752757</td>
          <td>21.770685</td>
          <td>21.193067</td>
          <td>18.209554</td>
          <td>20.499604</td>
          <td>19.651665</td>
        </tr>
        <tr>
          <th>996</th>
          <td>26.229438</td>
          <td>19.613934</td>
          <td>24.590441</td>
          <td>24.824244</td>
          <td>25.359309</td>
          <td>21.809084</td>
          <td>21.376985</td>
          <td>26.498327</td>
          <td>20.966454</td>
        </tr>
        <tr>
          <th>997</th>
          <td>26.956790</td>
          <td>23.950152</td>
          <td>22.046988</td>
          <td>18.482647</td>
          <td>24.781377</td>
          <td>23.516434</td>
          <td>21.673508</td>
          <td>26.238921</td>
          <td>28.200037</td>
        </tr>
        <tr>
          <th>998</th>
          <td>24.774194</td>
          <td>23.262990</td>
          <td>22.694303</td>
          <td>25.657325</td>
          <td>21.221605</td>
          <td>23.228528</td>
          <td>21.071457</td>
          <td>27.798173</td>
          <td>23.709337</td>
        </tr>
        <tr>
          <th>999</th>
          <td>19.507149</td>
          <td>18.805814</td>
          <td>27.361888</td>
          <td>21.038813</td>
          <td>26.458900</td>
          <td>19.614289</td>
          <td>16.756218</td>
          <td>19.039102</td>
          <td>19.378048</td>
        </tr>
      </tbody>
    </table>
    <p>1000 rows × 9 columns</p>
    </div>



The LSST error model adds noise to the optical bands
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: ipython3

    errorModel_lsst = LSSTErrorModel.make_stage(name="error_model")
    
    samples_w_errs = errorModel_lsst(data_truth)
    samples_w_errs()



.. parsed-literal::

    [2m2026-12-09 19:17:47[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, error_model[0m


.. parsed-literal::

    [2m2026-12-09 19:17:48[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_error_model: inprogress_output_error_model.pq, error_model[0m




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
          <th>u_err</th>
          <th>g</th>
          <th>g_err</th>
          <th>r</th>
          <th>r_err</th>
          <th>i</th>
          <th>i_err</th>
          <th>z</th>
          <th>z_err</th>
          <th>y</th>
          <th>y_err</th>
          <th>Y</th>
          <th>J</th>
          <th>H</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th>0</th>
          <td>26.511842</td>
          <td>0.380509</td>
          <td>23.634222</td>
          <td>0.011882</td>
          <td>19.296660</td>
          <td>0.005010</td>
          <td>24.818929</td>
          <td>0.045202</td>
          <td>22.789002</td>
          <td>0.014811</td>
          <td>25.623237</td>
          <td>0.368741</td>
          <td>22.360192</td>
          <td>22.263216</td>
          <td>18.615558</td>
        </tr>
        <tr>
          <th>1</th>
          <td>20.310772</td>
          <td>0.005417</td>
          <td>19.925315</td>
          <td>0.005035</td>
          <td>20.668861</td>
          <td>0.005060</td>
          <td>26.484843</td>
          <td>0.193785</td>
          <td>22.169088</td>
          <td>0.009421</td>
          <td>24.162702</td>
          <td>0.108982</td>
          <td>20.672027</td>
          <td>20.033663</td>
          <td>26.555901</td>
        </tr>
        <tr>
          <th>2</th>
          <td>23.812396</td>
          <td>0.038203</td>
          <td>23.493238</td>
          <td>0.010744</td>
          <td>24.709204</td>
          <td>0.025204</td>
          <td>20.828668</td>
          <td>0.005176</td>
          <td>15.083428</td>
          <td>0.005000</td>
          <td>21.648717</td>
          <td>0.012471</td>
          <td>21.279994</td>
          <td>23.351615</td>
          <td>22.863230</td>
        </tr>
        <tr>
          <th>3</th>
          <td>23.584180</td>
          <td>0.031321</td>
          <td>22.142509</td>
          <td>0.005813</td>
          <td>22.169129</td>
          <td>0.005625</td>
          <td>23.967775</td>
          <td>0.021434</td>
          <td>21.451574</td>
          <td>0.006547</td>
          <td>23.209854</td>
          <td>0.046975</td>
          <td>15.754192</td>
          <td>22.846977</td>
          <td>18.235848</td>
        </tr>
        <tr>
          <th>4</th>
          <td>17.321410</td>
          <td>0.005014</td>
          <td>24.648753</td>
          <td>0.027219</td>
          <td>20.327143</td>
          <td>0.005037</td>
          <td>18.729978</td>
          <td>0.005009</td>
          <td>23.532169</td>
          <td>0.027734</td>
          <td>25.037138</td>
          <td>0.229897</td>
          <td>20.524508</td>
          <td>24.020916</td>
          <td>27.323815</td>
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
          <td>...</td>
        </tr>
        <tr>
          <th>995</th>
          <td>23.659877</td>
          <td>0.033446</td>
          <td>25.235796</td>
          <td>0.045604</td>
          <td>28.228521</td>
          <td>0.499543</td>
          <td>22.742630</td>
          <td>0.008532</td>
          <td>21.776906</td>
          <td>0.007530</td>
          <td>21.193476</td>
          <td>0.009092</td>
          <td>18.209554</td>
          <td>20.499604</td>
          <td>19.651665</td>
        </tr>
        <tr>
          <th>996</th>
          <td>26.247956</td>
          <td>0.309068</td>
          <td>19.617167</td>
          <td>0.005024</td>
          <td>24.601544</td>
          <td>0.022964</td>
          <td>24.776946</td>
          <td>0.043549</td>
          <td>25.455008</td>
          <td>0.150540</td>
          <td>21.803700</td>
          <td>0.014056</td>
          <td>21.376985</td>
          <td>26.498327</td>
          <td>20.966454</td>
        </tr>
        <tr>
          <th>997</th>
          <td>27.716251</td>
          <td>0.890697</td>
          <td>23.944852</td>
          <td>0.015075</td>
          <td>22.045151</td>
          <td>0.005512</td>
          <td>18.484505</td>
          <td>0.005007</td>
          <td>24.752436</td>
          <td>0.081607</td>
          <td>23.524015</td>
          <td>0.062081</td>
          <td>21.673508</td>
          <td>26.238921</td>
          <td>28.200037</td>
        </tr>
        <tr>
          <th>998</th>
          <td>24.741513</td>
          <td>0.086404</td>
          <td>23.268613</td>
          <td>0.009262</td>
          <td>22.693334</td>
          <td>0.006438</td>
          <td>25.679922</td>
          <td>0.096836</td>
          <td>21.212841</td>
          <td>0.006065</td>
          <td>23.196956</td>
          <td>0.046441</td>
          <td>21.071457</td>
          <td>27.798173</td>
          <td>23.709337</td>
        </tr>
        <tr>
          <th>999</th>
          <td>19.507279</td>
          <td>0.005149</td>
          <td>18.797846</td>
          <td>0.005010</td>
          <td>27.314415</td>
          <td>0.243901</td>
          <td>21.052086</td>
          <td>0.005251</td>
          <td>26.122589</td>
          <td>0.263599</td>
          <td>19.620137</td>
          <td>0.005363</td>
          <td>16.756218</td>
          <td>19.039102</td>
          <td>19.378048</td>
        </tr>
      </tbody>
    </table>
    <p>1000 rows × 15 columns</p>
    </div>



.. code:: ipython3

    fig, ax = plt.subplots(figsize=(5, 4), dpi=100)
    
    for band in "ugrizy":
        # pull out the magnitudes and errors
        mags = samples_w_errs.data[band].to_numpy()
        errs = samples_w_errs.data[band + "_err"].to_numpy()
    
        # sort them by magnitude
        mags, errs = mags[mags.argsort()], errs[mags.argsort()]
    
        # plot errs vs mags
        ax.plot(mags, errs, label=band)
    
    ax.legend()
    ax.set(xlabel="Magnitude (AB)", ylabel="Error (mags)")
    plt.show()




.. image:: 02_Photometric_Realization_with_Other_Surveys_files/02_Photometric_Realization_with_Other_Surveys_7_0.png


The Roman error model adds noise to the infrared bands
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: ipython3

    errorModel_Roman = RomanErrorModel.make_stage(name="error_model", )
    


.. code:: ipython3

    errorModel_Roman.config['m5']['Y'] = 27.0

.. code:: ipython3

    errorModel_Roman.config['theta']['Y'] = 27.0

.. code:: ipython3

    samples_w_errs_roman = errorModel_Roman(data_truth)
    samples_w_errs_roman()


.. parsed-literal::

    [2m2026-12-09 19:17:48[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, error_model[0m


.. parsed-literal::

    [2m2026-12-09 19:17:48[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_error_model: inprogress_output_error_model.pq, error_model[0m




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
          <th>Y</th>
          <th>Y_err</th>
          <th>J</th>
          <th>J_err</th>
          <th>H</th>
          <th>H_err</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th>0</th>
          <td>27.126778</td>
          <td>23.661495</td>
          <td>19.295145</td>
          <td>24.735305</td>
          <td>22.793435</td>
          <td>26.647536</td>
          <td>22.367055</td>
          <td>0.005848</td>
          <td>22.268476</td>
          <td>0.006939</td>
          <td>18.612053</td>
          <td>0.005003</td>
        </tr>
        <tr>
          <th>1</th>
          <td>20.309165</td>
          <td>19.926341</td>
          <td>20.669142</td>
          <td>26.790823</td>
          <td>22.171543</td>
          <td>24.225110</td>
          <td>20.669151</td>
          <td>0.005040</td>
          <td>20.026187</td>
          <td>0.005037</td>
          <td>26.527325</td>
          <td>0.220280</td>
        </tr>
        <tr>
          <th>2</th>
          <td>23.808544</td>
          <td>23.497179</td>
          <td>24.699645</td>
          <td>20.822604</td>
          <td>15.083250</td>
          <td>21.648837</td>
          <td>21.272010</td>
          <td>0.005121</td>
          <td>23.357776</td>
          <td>0.014008</td>
          <td>22.843531</td>
          <td>0.009574</td>
        </tr>
        <tr>
          <th>3</th>
          <td>23.588994</td>
          <td>22.141295</td>
          <td>22.164703</td>
          <td>23.967341</td>
          <td>21.446565</td>
          <td>23.226704</td>
          <td>15.755605</td>
          <td>0.005000</td>
          <td>22.832045</td>
          <td>0.009501</td>
          <td>18.241537</td>
          <td>0.005001</td>
        </tr>
        <tr>
          <th>4</th>
          <td>17.323873</td>
          <td>24.608278</td>
          <td>20.337199</td>
          <td>18.733235</td>
          <td>23.541524</td>
          <td>24.804597</td>
          <td>20.533018</td>
          <td>0.005031</td>
          <td>23.991005</td>
          <td>0.023875</td>
          <td>27.970931</td>
          <td>0.667917</td>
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
        </tr>
        <tr>
          <th>995</th>
          <td>23.698325</td>
          <td>25.220295</td>
          <td>28.391000</td>
          <td>22.752757</td>
          <td>21.770685</td>
          <td>21.193067</td>
          <td>18.204385</td>
          <td>0.005000</td>
          <td>20.500410</td>
          <td>0.005089</td>
          <td>19.660843</td>
          <td>0.005019</td>
        </tr>
        <tr>
          <th>996</th>
          <td>26.229438</td>
          <td>19.613934</td>
          <td>24.590441</td>
          <td>24.824244</td>
          <td>25.359309</td>
          <td>21.809084</td>
          <td>21.377790</td>
          <td>0.005147</td>
          <td>26.408987</td>
          <td>0.199504</td>
          <td>20.965553</td>
          <td>0.005206</td>
        </tr>
        <tr>
          <th>997</th>
          <td>26.956790</td>
          <td>23.950152</td>
          <td>22.046988</td>
          <td>18.482647</td>
          <td>24.781377</td>
          <td>23.516434</td>
          <td>21.671370</td>
          <td>0.005249</td>
          <td>25.885111</td>
          <td>0.127455</td>
          <td>27.343187</td>
          <td>0.423295</td>
        </tr>
        <tr>
          <th>998</th>
          <td>24.774194</td>
          <td>23.262990</td>
          <td>22.694303</td>
          <td>25.657325</td>
          <td>21.221605</td>
          <td>23.228528</td>
          <td>21.078922</td>
          <td>0.005085</td>
          <td>27.852063</td>
          <td>0.614916</td>
          <td>23.703384</td>
          <td>0.018637</td>
        </tr>
        <tr>
          <th>999</th>
          <td>19.507149</td>
          <td>18.805814</td>
          <td>27.361888</td>
          <td>21.038813</td>
          <td>26.458900</td>
          <td>19.614289</td>
          <td>16.754600</td>
          <td>0.005000</td>
          <td>19.037498</td>
          <td>0.005006</td>
          <td>19.377489</td>
          <td>0.005011</td>
        </tr>
      </tbody>
    </table>
    <p>1000 rows × 12 columns</p>
    </div>



.. code:: ipython3

    fig, ax = plt.subplots(figsize=(5, 4), dpi=100)
    
    for band in "YJH":
        # pull out the magnitudes and errors
        mags = samples_w_errs_roman.data[band].to_numpy()
        errs = samples_w_errs_roman.data[band + "_err"].to_numpy()
    
        # sort them by magnitude
        mags, errs = mags[mags.argsort()], errs[mags.argsort()]
    
        # plot errs vs mags
        ax.plot(mags, errs, label=band)
    
    ax.legend()
    ax.set(xlabel="Magnitude (AB)", ylabel="Error (mags)")
    plt.show()




.. image:: 02_Photometric_Realization_with_Other_Surveys_files/02_Photometric_Realization_with_Other_Surveys_13_0.png


The Euclid error model adds noise to YJH bands
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: ipython3

    errorModel_Euclid = EuclidErrorModel.make_stage(name="error_model")
    
    samples_w_errs_Euclid = errorModel_Euclid(data_truth)
    samples_w_errs_Euclid()


.. parsed-literal::

    [2m2026-12-09 19:17:48[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, error_model[0m


.. parsed-literal::

    [2m2026-12-09 19:17:48[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_error_model: inprogress_output_error_model.pq, error_model[0m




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
          <th>Y</th>
          <th>Y_err</th>
          <th>J</th>
          <th>J_err</th>
          <th>H</th>
          <th>H_err</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th>0</th>
          <td>27.126778</td>
          <td>23.661495</td>
          <td>19.295145</td>
          <td>24.735305</td>
          <td>22.793435</td>
          <td>26.647536</td>
          <td>22.389612</td>
          <td>0.037071</td>
          <td>22.262881</td>
          <td>0.027756</td>
          <td>18.621617</td>
          <td>0.005110</td>
        </tr>
        <tr>
          <th>1</th>
          <td>20.309165</td>
          <td>19.926341</td>
          <td>20.669142</td>
          <td>26.790823</td>
          <td>22.171543</td>
          <td>24.225110</td>
          <td>20.660473</td>
          <td>0.009068</td>
          <td>20.043868</td>
          <td>0.006143</td>
          <td>25.155448</td>
          <td>0.366162</td>
        </tr>
        <tr>
          <th>2</th>
          <td>23.808544</td>
          <td>23.497179</td>
          <td>24.699645</td>
          <td>20.822604</td>
          <td>15.083250</td>
          <td>21.648837</td>
          <td>21.286234</td>
          <td>0.014332</td>
          <td>23.408795</td>
          <td>0.076855</td>
          <td>22.882055</td>
          <td>0.052590</td>
        </tr>
        <tr>
          <th>3</th>
          <td>23.588994</td>
          <td>22.141295</td>
          <td>22.164703</td>
          <td>23.967341</td>
          <td>21.446565</td>
          <td>23.226704</td>
          <td>15.753035</td>
          <td>0.005001</td>
          <td>22.887415</td>
          <td>0.048335</td>
          <td>18.230997</td>
          <td>0.005054</td>
        </tr>
        <tr>
          <th>4</th>
          <td>17.323873</td>
          <td>24.608278</td>
          <td>20.337199</td>
          <td>18.733235</td>
          <td>23.541524</td>
          <td>24.804597</td>
          <td>20.526661</td>
          <td>0.008351</td>
          <td>23.964495</td>
          <td>0.125194</td>
          <td>26.585298</td>
          <td>0.993441</td>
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
        </tr>
        <tr>
          <th>995</th>
          <td>23.698325</td>
          <td>25.220295</td>
          <td>28.391000</td>
          <td>22.752757</td>
          <td>21.770685</td>
          <td>21.193067</td>
          <td>18.206190</td>
          <td>0.005062</td>
          <td>20.512505</td>
          <td>0.007428</td>
          <td>19.643711</td>
          <td>0.005686</td>
        </tr>
        <tr>
          <th>996</th>
          <td>26.229438</td>
          <td>19.613934</td>
          <td>24.590441</td>
          <td>24.824244</td>
          <td>25.359309</td>
          <td>21.809084</td>
          <td>21.366134</td>
          <td>0.015292</td>
          <td>inf</td>
          <td>inf</td>
          <td>20.961566</td>
          <td>0.010382</td>
        </tr>
        <tr>
          <th>997</th>
          <td>26.956790</td>
          <td>23.950152</td>
          <td>22.046988</td>
          <td>18.482647</td>
          <td>24.781377</td>
          <td>23.516434</td>
          <td>21.674883</td>
          <td>0.019808</td>
          <td>27.209492</td>
          <td>1.336857</td>
          <td>inf</td>
          <td>inf</td>
        </tr>
        <tr>
          <th>998</th>
          <td>24.774194</td>
          <td>23.262990</td>
          <td>22.694303</td>
          <td>25.657325</td>
          <td>21.221605</td>
          <td>23.228528</td>
          <td>21.081275</td>
          <td>0.012202</td>
          <td>inf</td>
          <td>inf</td>
          <td>23.707530</td>
          <td>0.109184</td>
        </tr>
        <tr>
          <th>999</th>
          <td>19.507149</td>
          <td>18.805814</td>
          <td>27.361888</td>
          <td>21.038813</td>
          <td>26.458900</td>
          <td>19.614289</td>
          <td>16.767325</td>
          <td>0.005004</td>
          <td>19.042478</td>
          <td>0.005198</td>
          <td>19.373773</td>
          <td>0.005428</td>
        </tr>
      </tbody>
    </table>
    <p>1000 rows × 12 columns</p>
    </div>



.. code:: ipython3

    fig, ax = plt.subplots(figsize=(5, 4), dpi=100)
    
    for band in "YJH":
        # pull out the magnitudes and errors
        mags = samples_w_errs_Euclid.data[band].to_numpy()
        errs = samples_w_errs_Euclid.data[band + "_err"].to_numpy()
    
        # sort them by magnitude
        mags, errs = mags[mags.argsort()], errs[mags.argsort()]
    
        # plot errs vs mags
        ax.plot(mags, errs, label=band)
    
    ax.legend()
    ax.set(xlabel="Magnitude (AB)", ylabel="Error (mags)")
    plt.show()




.. image:: 02_Photometric_Realization_with_Other_Surveys_files/02_Photometric_Realization_with_Other_Surveys_16_0.png


