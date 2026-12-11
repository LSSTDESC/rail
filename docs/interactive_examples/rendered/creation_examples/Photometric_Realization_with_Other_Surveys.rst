Photometric error stage demo
============================

author: Tianqing Zhang, John-Franklin Crenshaw

This notebook demonstrate the use of
``rail.creation.degraders.photometric_errors``, which adds column for
the photometric noise to the catalog based on the package PhotErr
developed by John-Franklin Crenshaw. The RAIL stage PhotoErrorModel
inherit from the Noisifier base classes, and the LSST, Roman, Euclid
child classes inherit from the PhotoErrorModel.

If you’re interested in running this in pipeline mode, see
`02_Photometric_Realization_with_Other_Surveys.ipynb <https://github.com/LSSTDESC/rail/blob/main/pipeline_examples/creation_examples/02_Photometric_Realization_with_Other_Surveys.ipynb>`__
in the ``pipeline_examples/core_examples/`` folder.

.. code:: ipython3

    import numpy as np
    import pandas as pd
    from matplotlib import pyplot as plt
    from rail.core.data import PqHandle
    from rail.interactive.creation.degraders import photometric_errors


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


Create a random catalog with ugrizy+YJHF bands as the the true input
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: ipython3

    data = np.random.normal(23, 3, size=(1000, 9))
    
    data_df = pd.DataFrame(
        data=data, columns=["u", "g", "r", "i", "z", "y", "Y", "J", "H"]  # values
    )
    data_truth = PqHandle("input")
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
          <td>20.933562</td>
          <td>22.275264</td>
          <td>27.225688</td>
          <td>23.199104</td>
          <td>24.536392</td>
          <td>24.219255</td>
          <td>23.641456</td>
          <td>24.324045</td>
          <td>19.573204</td>
        </tr>
        <tr>
          <th>1</th>
          <td>23.877288</td>
          <td>20.752027</td>
          <td>22.712387</td>
          <td>26.349141</td>
          <td>19.401563</td>
          <td>24.733366</td>
          <td>18.314692</td>
          <td>21.010971</td>
          <td>19.950873</td>
        </tr>
        <tr>
          <th>2</th>
          <td>20.175695</td>
          <td>26.503861</td>
          <td>25.714783</td>
          <td>20.274468</td>
          <td>26.834728</td>
          <td>27.389871</td>
          <td>28.981674</td>
          <td>22.652802</td>
          <td>23.714295</td>
        </tr>
        <tr>
          <th>3</th>
          <td>14.718521</td>
          <td>19.603398</td>
          <td>19.847061</td>
          <td>20.901880</td>
          <td>27.238605</td>
          <td>26.048903</td>
          <td>20.091978</td>
          <td>24.020438</td>
          <td>22.185408</td>
        </tr>
        <tr>
          <th>4</th>
          <td>24.859214</td>
          <td>18.836738</td>
          <td>21.466599</td>
          <td>20.916478</td>
          <td>26.180194</td>
          <td>27.044963</td>
          <td>23.073214</td>
          <td>18.716108</td>
          <td>25.198972</td>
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
          <td>24.590143</td>
          <td>21.006476</td>
          <td>24.469906</td>
          <td>21.610416</td>
          <td>22.633032</td>
          <td>19.188847</td>
          <td>17.856010</td>
          <td>22.466545</td>
          <td>20.580421</td>
        </tr>
        <tr>
          <th>996</th>
          <td>26.266774</td>
          <td>26.013531</td>
          <td>23.782010</td>
          <td>19.242397</td>
          <td>18.389440</td>
          <td>20.214619</td>
          <td>29.105680</td>
          <td>22.775170</td>
          <td>16.174879</td>
        </tr>
        <tr>
          <th>997</th>
          <td>18.270048</td>
          <td>21.719099</td>
          <td>18.366097</td>
          <td>25.002220</td>
          <td>18.439061</td>
          <td>20.832629</td>
          <td>19.858833</td>
          <td>20.931030</td>
          <td>21.869372</td>
        </tr>
        <tr>
          <th>998</th>
          <td>24.777814</td>
          <td>24.591947</td>
          <td>18.594187</td>
          <td>26.949339</td>
          <td>24.847499</td>
          <td>22.641698</td>
          <td>21.482598</td>
          <td>25.853611</td>
          <td>23.536860</td>
        </tr>
        <tr>
          <th>999</th>
          <td>24.261784</td>
          <td>23.758199</td>
          <td>27.098540</td>
          <td>29.648226</td>
          <td>23.227450</td>
          <td>22.059730</td>
          <td>24.114075</td>
          <td>24.915007</td>
          <td>16.974427</td>
        </tr>
      </tbody>
    </table>
    <p>1000 rows × 9 columns</p>
    </div>



The LSST error model adds noise to the optical bands
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: ipython3

    samples_w_errs = photometric_errors.lsst_error_model(sample=data_truth)
    
    samples_w_errs["output"]


.. parsed-literal::

    [2m2026-12-09 18:32:26[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, LSSTErrorModel[0m


.. parsed-literal::

    [2m2026-12-09 18:32:26[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, LSSTErrorModel[0m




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
          <td>20.945858</td>
          <td>0.006000</td>
          <td>22.265626</td>
          <td>0.005983</td>
          <td>27.421461</td>
          <td>0.266280</td>
          <td>23.185747</td>
          <td>0.011438</td>
          <td>24.703513</td>
          <td>0.078159</td>
          <td>24.076155</td>
          <td>0.101039</td>
          <td>23.641456</td>
          <td>24.324045</td>
          <td>19.573204</td>
        </tr>
        <tr>
          <th>1</th>
          <td>23.928133</td>
          <td>0.042276</td>
          <td>20.753457</td>
          <td>0.005102</td>
          <td>22.710017</td>
          <td>0.006476</td>
          <td>26.356324</td>
          <td>0.173821</td>
          <td>19.407523</td>
          <td>0.005063</td>
          <td>24.788029</td>
          <td>0.186622</td>
          <td>18.314692</td>
          <td>21.010971</td>
          <td>19.950873</td>
        </tr>
        <tr>
          <th>2</th>
          <td>20.174240</td>
          <td>0.005348</td>
          <td>26.494952</td>
          <td>0.137890</td>
          <td>25.651285</td>
          <td>0.057899</td>
          <td>20.274086</td>
          <td>0.005075</td>
          <td>29.155442</td>
          <td>1.848006</td>
          <td>25.500382</td>
          <td>0.334788</td>
          <td>28.981674</td>
          <td>22.652802</td>
          <td>23.714295</td>
        </tr>
        <tr>
          <th>3</th>
          <td>14.725808</td>
          <td>0.005001</td>
          <td>19.601339</td>
          <td>0.005023</td>
          <td>19.849142</td>
          <td>0.005019</td>
          <td>20.909603</td>
          <td>0.005200</td>
          <td>28.596812</td>
          <td>1.415021</td>
          <td>29.092472</td>
          <td>2.590518</td>
          <td>20.091978</td>
          <td>24.020438</td>
          <td>22.185408</td>
        </tr>
        <tr>
          <th>4</th>
          <td>24.896063</td>
          <td>0.098902</td>
          <td>18.834479</td>
          <td>0.005010</td>
          <td>21.466193</td>
          <td>0.005202</td>
          <td>20.923727</td>
          <td>0.005205</td>
          <td>25.799201</td>
          <td>0.201642</td>
          <td>30.123541</td>
          <td>3.558535</td>
          <td>23.073214</td>
          <td>18.716108</td>
          <td>25.198972</td>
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
          <td>24.487605</td>
          <td>0.069143</td>
          <td>21.003431</td>
          <td>0.005146</td>
          <td>24.461786</td>
          <td>0.020376</td>
          <td>21.609114</td>
          <td>0.005617</td>
          <td>22.612505</td>
          <td>0.012899</td>
          <td>19.189628</td>
          <td>0.005183</td>
          <td>17.856010</td>
          <td>22.466545</td>
          <td>20.580421</td>
        </tr>
        <tr>
          <th>996</th>
          <td>26.496132</td>
          <td>0.375896</td>
          <td>26.000747</td>
          <td>0.089661</td>
          <td>23.781093</td>
          <td>0.011797</td>
          <td>19.230474</td>
          <td>0.005018</td>
          <td>18.394964</td>
          <td>0.005016</td>
          <td>20.210199</td>
          <td>0.005934</td>
          <td>29.105680</td>
          <td>22.775170</td>
          <td>16.174879</td>
        </tr>
        <tr>
          <th>997</th>
          <td>18.260880</td>
          <td>0.005037</td>
          <td>21.717716</td>
          <td>0.005423</td>
          <td>18.358811</td>
          <td>0.005003</td>
          <td>25.045215</td>
          <td>0.055261</td>
          <td>18.440299</td>
          <td>0.005017</td>
          <td>20.838930</td>
          <td>0.007463</td>
          <td>19.858833</td>
          <td>20.931030</td>
          <td>21.869372</td>
        </tr>
        <tr>
          <th>998</th>
          <td>24.752858</td>
          <td>0.087267</td>
          <td>24.558256</td>
          <td>0.025167</td>
          <td>18.598806</td>
          <td>0.005004</td>
          <td>26.670269</td>
          <td>0.226297</td>
          <td>24.881450</td>
          <td>0.091424</td>
          <td>22.642017</td>
          <td>0.028450</td>
          <td>21.482598</td>
          <td>25.853611</td>
          <td>23.536860</td>
        </tr>
        <tr>
          <th>999</th>
          <td>24.226841</td>
          <td>0.054967</td>
          <td>23.780146</td>
          <td>0.013254</td>
          <td>27.090705</td>
          <td>0.202491</td>
          <td>27.858054</td>
          <td>0.570696</td>
          <td>23.222260</td>
          <td>0.021215</td>
          <td>22.097829</td>
          <td>0.017845</td>
          <td>24.114075</td>
          <td>24.915007</td>
          <td>16.974427</td>
        </tr>
      </tbody>
    </table>
    <p>1000 rows × 15 columns</p>
    </div>



.. code:: ipython3

    fig, ax = plt.subplots(figsize=(5, 4), dpi=100)
    
    for band in "ugrizy":
        # pull out the magnitudes and errors
        mags = samples_w_errs["output"][band].to_numpy()
        errs = samples_w_errs["output"][band + "_err"].to_numpy()
    
        # sort them by magnitude
        mags, errs = mags[mags.argsort()], errs[mags.argsort()]
    
        # plot errs vs mags
        ax.plot(mags, errs, label=band)
    
    ax.legend()
    ax.set(xlabel="Magnitude (AB)", ylabel="Error (mags)")
    plt.show()



.. image:: Photometric_Realization_with_Other_Surveys_files/Photometric_Realization_with_Other_Surveys_7_0.png


The Roman error model adds noise to the infrared bands
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: ipython3

    samples_w_errs_roman = photometric_errors.roman_error_model(
        sample=data_truth,
        m5={"Y": 27.0, "J": 26.4, "H": 26.4},
        theta={"Y": 27.0, "J": 0.106, "H": 0.128},
    )
    
    samples_w_errs_roman["output"]


.. parsed-literal::

    [2m2026-12-09 18:32:26[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, RomanErrorModel[0m


.. parsed-literal::

    [2m2026-12-09 18:32:26[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, RomanErrorModel[0m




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
          <td>20.933562</td>
          <td>22.275264</td>
          <td>27.225688</td>
          <td>23.199104</td>
          <td>24.536392</td>
          <td>24.219255</td>
          <td>23.628226</td>
          <td>0.010889</td>
          <td>24.324893</td>
          <td>0.032027</td>
          <td>19.582186</td>
          <td>0.005016</td>
        </tr>
        <tr>
          <th>1</th>
          <td>23.877288</td>
          <td>20.752027</td>
          <td>22.712387</td>
          <td>26.349141</td>
          <td>19.401563</td>
          <td>24.733366</td>
          <td>18.321901</td>
          <td>0.005001</td>
          <td>21.009195</td>
          <td>0.005223</td>
          <td>19.954632</td>
          <td>0.005033</td>
        </tr>
        <tr>
          <th>2</th>
          <td>20.175695</td>
          <td>26.503861</td>
          <td>25.714783</td>
          <td>20.274468</td>
          <td>26.834728</td>
          <td>27.389871</td>
          <td>29.140942</td>
          <td>0.967068</td>
          <td>22.645789</td>
          <td>0.008447</td>
          <td>23.668144</td>
          <td>0.018090</td>
        </tr>
        <tr>
          <th>3</th>
          <td>14.718521</td>
          <td>19.603398</td>
          <td>19.847061</td>
          <td>20.901880</td>
          <td>27.238605</td>
          <td>26.048903</td>
          <td>20.093430</td>
          <td>0.005014</td>
          <td>24.054473</td>
          <td>0.025236</td>
          <td>22.178781</td>
          <td>0.006681</td>
        </tr>
        <tr>
          <th>4</th>
          <td>24.859214</td>
          <td>18.836738</td>
          <td>21.466599</td>
          <td>20.916478</td>
          <td>26.180194</td>
          <td>27.044963</td>
          <td>23.078203</td>
          <td>0.007685</td>
          <td>18.722158</td>
          <td>0.005003</td>
          <td>25.246396</td>
          <td>0.072720</td>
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
          <td>24.590143</td>
          <td>21.006476</td>
          <td>24.469906</td>
          <td>21.610416</td>
          <td>22.633032</td>
          <td>19.188847</td>
          <td>17.846690</td>
          <td>0.005000</td>
          <td>22.458439</td>
          <td>0.007605</td>
          <td>20.570640</td>
          <td>0.005101</td>
        </tr>
        <tr>
          <th>996</th>
          <td>26.266774</td>
          <td>26.013531</td>
          <td>23.782010</td>
          <td>19.242397</td>
          <td>18.389440</td>
          <td>20.214619</td>
          <td>29.486352</td>
          <td>1.183726</td>
          <td>22.765045</td>
          <td>0.009094</td>
          <td>16.180953</td>
          <td>0.005000</td>
        </tr>
        <tr>
          <th>997</th>
          <td>18.270048</td>
          <td>21.719099</td>
          <td>18.366097</td>
          <td>25.002220</td>
          <td>18.439061</td>
          <td>20.832629</td>
          <td>19.847802</td>
          <td>0.005009</td>
          <td>20.922879</td>
          <td>0.005191</td>
          <td>21.862159</td>
          <td>0.005997</td>
        </tr>
        <tr>
          <th>998</th>
          <td>24.777814</td>
          <td>24.591947</td>
          <td>18.594187</td>
          <td>26.949339</td>
          <td>24.847499</td>
          <td>22.641698</td>
          <td>21.485356</td>
          <td>0.005178</td>
          <td>25.858271</td>
          <td>0.124519</td>
          <td>23.550227</td>
          <td>0.016389</td>
        </tr>
        <tr>
          <th>999</th>
          <td>24.261784</td>
          <td>23.758199</td>
          <td>27.098540</td>
          <td>29.648226</td>
          <td>23.227450</td>
          <td>22.059730</td>
          <td>24.131526</td>
          <td>0.016137</td>
          <td>24.843954</td>
          <td>0.050834</td>
          <td>16.971128</td>
          <td>0.005000</td>
        </tr>
      </tbody>
    </table>
    <p>1000 rows × 12 columns</p>
    </div>



.. code:: ipython3

    fig, ax = plt.subplots(figsize=(5, 4), dpi=100)
    
    for band in "YJH":
        # pull out the magnitudes and errors
        mags = samples_w_errs_roman["output"][band].to_numpy()
        errs = samples_w_errs_roman["output"][band + "_err"].to_numpy()
    
        # sort them by magnitude
        mags, errs = mags[mags.argsort()], errs[mags.argsort()]
    
        # plot errs vs mags
        ax.plot(mags, errs, label=band)
    
    ax.legend()
    ax.set(xlabel="Magnitude (AB)", ylabel="Error (mags)")
    plt.show()



.. image:: Photometric_Realization_with_Other_Surveys_files/Photometric_Realization_with_Other_Surveys_10_0.png


The Euclid error model adds noise to YJH bands
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: ipython3

    samples_w_errs_Euclid = photometric_errors.euclid_error_model(sample=data_truth)
    
    samples_w_errs_Euclid["output"]


.. parsed-literal::

    [2m2026-12-09 18:32:26[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, EuclidErrorModel[0m


.. parsed-literal::

    [2m2026-12-09 18:32:26[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, EuclidErrorModel[0m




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
          <td>20.933562</td>
          <td>22.275264</td>
          <td>27.225688</td>
          <td>23.199104</td>
          <td>24.536392</td>
          <td>24.219255</td>
          <td>23.450865</td>
          <td>0.095166</td>
          <td>24.939875</td>
          <td>0.284807</td>
          <td>19.564745</td>
          <td>0.005598</td>
        </tr>
        <tr>
          <th>1</th>
          <td>23.877288</td>
          <td>20.752027</td>
          <td>22.712387</td>
          <td>26.349141</td>
          <td>19.401563</td>
          <td>24.733366</td>
          <td>18.307840</td>
          <td>0.005075</td>
          <td>21.016446</td>
          <td>0.010060</td>
          <td>19.949894</td>
          <td>0.006155</td>
        </tr>
        <tr>
          <th>2</th>
          <td>20.175695</td>
          <td>26.503861</td>
          <td>25.714783</td>
          <td>20.274468</td>
          <td>26.834728</td>
          <td>27.389871</td>
          <td>29.249384</td>
          <td>3.257397</td>
          <td>22.657019</td>
          <td>0.039363</td>
          <td>23.572749</td>
          <td>0.097015</td>
        </tr>
        <tr>
          <th>3</th>
          <td>14.718521</td>
          <td>19.603398</td>
          <td>19.847061</td>
          <td>20.901880</td>
          <td>27.238605</td>
          <td>26.048903</td>
          <td>20.097996</td>
          <td>0.006734</td>
          <td>24.103549</td>
          <td>0.141210</td>
          <td>22.168377</td>
          <td>0.027891</td>
        </tr>
        <tr>
          <th>4</th>
          <td>24.859214</td>
          <td>18.836738</td>
          <td>21.466599</td>
          <td>20.916478</td>
          <td>26.180194</td>
          <td>27.044963</td>
          <td>23.078395</td>
          <td>0.068461</td>
          <td>18.722506</td>
          <td>0.005111</td>
          <td>25.381240</td>
          <td>0.435726</td>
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
          <td>24.590143</td>
          <td>21.006476</td>
          <td>24.469906</td>
          <td>21.610416</td>
          <td>22.633032</td>
          <td>19.188847</td>
          <td>17.852541</td>
          <td>0.005032</td>
          <td>22.453278</td>
          <td>0.032843</td>
          <td>20.583341</td>
          <td>0.008144</td>
        </tr>
        <tr>
          <th>996</th>
          <td>26.266774</td>
          <td>26.013531</td>
          <td>23.782010</td>
          <td>19.242397</td>
          <td>18.389440</td>
          <td>20.214619</td>
          <td>inf</td>
          <td>inf</td>
          <td>22.836102</td>
          <td>0.046173</td>
          <td>16.176396</td>
          <td>0.005001</td>
        </tr>
        <tr>
          <th>997</th>
          <td>18.270048</td>
          <td>21.719099</td>
          <td>18.366097</td>
          <td>25.002220</td>
          <td>18.439061</td>
          <td>20.832629</td>
          <td>19.867122</td>
          <td>0.006189</td>
          <td>20.936235</td>
          <td>0.009527</td>
          <td>21.839390</td>
          <td>0.020935</td>
        </tr>
        <tr>
          <th>998</th>
          <td>24.777814</td>
          <td>24.591947</td>
          <td>18.594187</td>
          <td>26.949339</td>
          <td>24.847499</td>
          <td>22.641698</td>
          <td>21.446888</td>
          <td>0.016343</td>
          <td>27.750669</td>
          <td>1.745901</td>
          <td>23.581110</td>
          <td>0.097730</td>
        </tr>
        <tr>
          <th>999</th>
          <td>24.261784</td>
          <td>23.758199</td>
          <td>27.098540</td>
          <td>29.648226</td>
          <td>23.227450</td>
          <td>22.059730</td>
          <td>24.307685</td>
          <td>0.199285</td>
          <td>24.949865</td>
          <td>0.287119</td>
          <td>16.980973</td>
          <td>0.005005</td>
        </tr>
      </tbody>
    </table>
    <p>1000 rows × 12 columns</p>
    </div>



.. code:: ipython3

    fig, ax = plt.subplots(figsize=(5, 4), dpi=100)
    
    for band in "YJH":
        # pull out the magnitudes and errors
        mags = samples_w_errs_Euclid["output"][band].to_numpy()
        errs = samples_w_errs_Euclid["output"][band + "_err"].to_numpy()
    
        # sort them by magnitude
        mags, errs = mags[mags.argsort()], errs[mags.argsort()]
    
        # plot errs vs mags
        ax.plot(mags, errs, label=band)
    
    ax.legend()
    ax.set(xlabel="Magnitude (AB)", ylabel="Error (mags)")
    plt.show()



.. image:: Photometric_Realization_with_Other_Surveys_files/Photometric_Realization_with_Other_Surveys_13_0.png

