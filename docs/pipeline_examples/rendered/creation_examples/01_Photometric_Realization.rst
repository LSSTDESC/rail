Photometric Realization from Different Magnitude Error Models
=============================================================

author: John Franklin Crenshaw, Sam Schmidt, Eric Charles, Ziang Yan

last run successfully: August 2, 2023

This notebook demonstrates how to do photometric realization from
different magnitude error models. For more completed degrader demo, see
``00_Quick_Start_in_Creation.ipynb``

**Note:** If you’re planning to run this in a notebook, you may want to
use interactive mode instead. See
`Photometric_Realization.ipynb <https://github.com/LSSTDESC/rail/blob/main/interactive_examples/creation_examples/Photometric_Realization.ipynb>`__
in the ``interactive_examples/creation_examples/`` folder for a version
of this notebook in interactive mode.

.. code:: ipython3

    import matplotlib.pyplot as plt
    from pzflow.examples import get_example_flow
    from rail.creation.engines.flowEngine import FlowCreator
    from rail.creation.degraders.photometric_errors import LSSTErrorModel
    from rail.core.stage import RailStage


Specify the path to the pretrained ‘pzflow’ used to generate samples

.. code:: ipython3

    import pzflow
    import os
    
    flow_file = os.path.join(
        os.path.dirname(pzflow.__file__), "example_files", "example-flow.pzflow.pkl"
    )


“True” Engine
~~~~~~~~~~~~~

First, let’s make an Engine that has no degradation. We can use it to
generate a “true” sample, to which we can compare all the degraded
samples below.

Note: in this example, we will use a normalizing flow engine from the
`pzflow <https://github.com/jfcrenshaw/pzflow>`__ package. However,
everything in this notebook is totally agnostic to what the underlying
engine is.

The Engine is a type of RailStage object, so we can make one using the
``RailStage.make_stage`` function for the class of Engine that we want.
We then pass in the configuration parameters as arguments to
``make_stage``.

.. code:: ipython3

    n_samples = int(1e5)
    flowEngine_truth = FlowCreator.make_stage(
        name="truth", model=flow_file, n_samples=n_samples
    )



.. parsed-literal::

    [2m2026-12-09 19:18:31[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: /Users/echarles/miniconda3/envs/rail/lib/python3.14/site-packages/pzflow/example_files/example-flow.pzflow.pkl, truth[0m


Let’s check that the Engine correctly read the underlying PZ Flow
object:

.. code:: ipython3

    flowEngine_truth.get_data("model")





.. parsed-literal::

    <pzflow.flow.Flow at 0x31c417770>



Now we invoke the ``sample`` method to generate some samples
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Note that this will return a ``DataHandle`` object, which can keep both
the data itself, and also the path to where the data is written. When
talking to rail stages we can use this as though it were the underlying
data and pass it as an argument. This allows the rail stages to keep
track of where their inputs are coming from.

To calculate magnitude error for extended sources, we need the
information about major and minor axes of each galaxy. Here we simply
generate random values

.. code:: ipython3

    samples_truth = flowEngine_truth.sample(n_samples, seed=0)
    
    import numpy as np
    
    samples_truth.data["major"] = np.abs(
        np.random.normal(loc=0.01, scale=0.1, size=n_samples)
    )  # add major and minor axes
    b_to_a = 1 - 0.5 * np.random.rand(n_samples)
    samples_truth.data["minor"] = samples_truth.data["major"] * b_to_a
    
    print(samples_truth())
    print("Data was written to ", samples_truth.path)



.. parsed-literal::

    [2m2026-12-09 19:18:33[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_truth: inprogress_output_truth.pq, truth[0m


.. parsed-literal::

           redshift          u          g          r          i          z  \
    0      1.398944  27.667538  26.723339  26.032639  25.178591  24.695959   
    1      2.285624  28.786999  27.476589  26.640175  26.259747  25.865673   
    2      1.495130  30.011345  29.789328  28.200378  26.014816  25.030161   
    3      0.842592  29.306244  28.721794  27.353014  26.256905  25.529823   
    4      1.588960  26.273874  26.115389  25.950445  25.687407  25.466608   
    ...         ...        ...        ...        ...        ...        ...   
    99995  0.389450  27.270805  26.371510  25.436857  25.077415  24.852781   
    99996  1.481047  27.478109  26.735252  26.042772  25.204935  24.825090   
    99997  2.023548  26.990149  26.714739  26.377953  26.250347  25.917372   
    99998  1.548204  26.367434  26.206886  26.087984  25.876934  25.715893   
    99999  1.739491  26.881985  26.773067  26.553125  26.319622  25.955982   
    
                   y     major     minor  
    0      23.994417  0.048385  0.041138  
    1      25.391064  0.058515  0.047630  
    2      24.304695  0.066929  0.052391  
    3      25.291105  0.008193  0.006551  
    4      25.096745  0.020406  0.013653  
    ...          ...       ...       ...  
    99995  24.737949  0.025367  0.017945  
    99996  24.224169  0.023240  0.020468  
    99997  25.613836  0.038434  0.029470  
    99998  25.274900  0.144329  0.074078  
    99999  25.699640  0.040512  0.021147  
    
    [100000 rows x 9 columns]
    Data was written to  output_truth.pq


LSSTErrorModel
~~~~~~~~~~~~~~

Now, we will demonstrate the ``LSSTErrorModel``, which adds photometric
errors using a model similar to the model from `Ivezic et
al. 2019 <https://arxiv.org/abs/0805.2366>`__ (specifically, it uses the
model from this paper, without making the high SNR assumption. To
restore this assumption and therefore use the exact model from the
paper, set ``highSNR=True``.)

Let’s create an error model with the default settings for point sources:

.. code:: ipython3

    errorModel = LSSTErrorModel.make_stage(name="error_model")


For extended sources:

.. code:: ipython3

    errorModel_auto = LSSTErrorModel.make_stage(
        name="error_model_auto", extendedType="auto"
    )


.. code:: ipython3

    errorModel_gaap = LSSTErrorModel.make_stage(
        name="error_model_gaap", extendedType="gaap"
    )


Now let’s add this error model as a degrader and draw some samples with
photometric errors.

.. code:: ipython3

    samples_w_errs = errorModel(samples_truth)
    samples_w_errs()



.. parsed-literal::

    [2m2026-12-09 19:18:33[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_truth: None, error_model[0m


.. parsed-literal::

    [2m2026-12-09 19:18:33[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_error_model: inprogress_output_error_model.pq, error_model[0m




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
          <th>major</th>
          <th>minor</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th>0</th>
          <td>1.398944</td>
          <td>27.414000</td>
          <td>0.732058</td>
          <td>26.841884</td>
          <td>0.185428</td>
          <td>26.036568</td>
          <td>0.081433</td>
          <td>25.119300</td>
          <td>0.059017</td>
          <td>24.689450</td>
          <td>0.077194</td>
          <td>24.055975</td>
          <td>0.099268</td>
          <td>0.048385</td>
          <td>0.041138</td>
        </tr>
        <tr>
          <th>1</th>
          <td>2.285624</td>
          <td>28.189430</td>
          <td>1.180202</td>
          <td>27.527891</td>
          <td>0.325814</td>
          <td>26.499608</td>
          <td>0.122163</td>
          <td>26.470334</td>
          <td>0.191430</td>
          <td>25.837112</td>
          <td>0.208152</td>
          <td>25.614849</td>
          <td>0.366334</td>
          <td>0.058515</td>
          <td>0.047630</td>
        </tr>
        <tr>
          <th>2</th>
          <td>1.495130</td>
          <td>27.936668</td>
          <td>1.019467</td>
          <td>29.614887</td>
          <td>1.325630</td>
          <td>28.843829</td>
          <td>0.768483</td>
          <td>25.893994</td>
          <td>0.116758</td>
          <td>25.219757</td>
          <td>0.122872</td>
          <td>24.223040</td>
          <td>0.114869</td>
          <td>0.066929</td>
          <td>0.052391</td>
        </tr>
        <tr>
          <th>3</th>
          <td>0.842592</td>
          <td>27.593412</td>
          <td>0.823696</td>
          <td>28.785140</td>
          <td>0.812440</td>
          <td>27.497757</td>
          <td>0.283320</td>
          <td>26.278451</td>
          <td>0.162667</td>
          <td>25.514553</td>
          <td>0.158418</td>
          <td>24.965105</td>
          <td>0.216531</td>
          <td>0.008193</td>
          <td>0.006551</td>
        </tr>
        <tr>
          <th>4</th>
          <td>1.588960</td>
          <td>26.063382</td>
          <td>0.266278</td>
          <td>26.003929</td>
          <td>0.089912</td>
          <td>25.928240</td>
          <td>0.074003</td>
          <td>25.727860</td>
          <td>0.100992</td>
          <td>25.304076</td>
          <td>0.132185</td>
          <td>25.286596</td>
          <td>0.282075</td>
          <td>0.020406</td>
          <td>0.013653</td>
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
          <th>99995</th>
          <td>0.389450</td>
          <td>27.622564</td>
          <td>0.839284</td>
          <td>26.493534</td>
          <td>0.137722</td>
          <td>25.532736</td>
          <td>0.052115</td>
          <td>25.067059</td>
          <td>0.056343</td>
          <td>24.844088</td>
          <td>0.088469</td>
          <td>24.752395</td>
          <td>0.181081</td>
          <td>0.025367</td>
          <td>0.017945</td>
        </tr>
        <tr>
          <th>99996</th>
          <td>1.481047</td>
          <td>28.082197</td>
          <td>1.110351</td>
          <td>26.536462</td>
          <td>0.142908</td>
          <td>26.042678</td>
          <td>0.081873</td>
          <td>25.231068</td>
          <td>0.065167</td>
          <td>24.808680</td>
          <td>0.085754</td>
          <td>24.302845</td>
          <td>0.123123</td>
          <td>0.023240</td>
          <td>0.020468</td>
        </tr>
        <tr>
          <th>99997</th>
          <td>2.023548</td>
          <td>26.078270</td>
          <td>0.269525</td>
          <td>27.152824</td>
          <td>0.240413</td>
          <td>26.308403</td>
          <td>0.103405</td>
          <td>26.268800</td>
          <td>0.161332</td>
          <td>25.559639</td>
          <td>0.164637</td>
          <td>25.297356</td>
          <td>0.284544</td>
          <td>0.038434</td>
          <td>0.029470</td>
        </tr>
        <tr>
          <th>99998</th>
          <td>1.548204</td>
          <td>26.589396</td>
          <td>0.403981</td>
          <td>26.315545</td>
          <td>0.118057</td>
          <td>26.077313</td>
          <td>0.084411</td>
          <td>25.902139</td>
          <td>0.117589</td>
          <td>25.653571</td>
          <td>0.178328</td>
          <td>24.972120</td>
          <td>0.217801</td>
          <td>0.144329</td>
          <td>0.074078</td>
        </tr>
        <tr>
          <th>99999</th>
          <td>1.739491</td>
          <td>27.251932</td>
          <td>0.655642</td>
          <td>26.737868</td>
          <td>0.169779</td>
          <td>26.775543</td>
          <td>0.154997</td>
          <td>26.362935</td>
          <td>0.174800</td>
          <td>25.544879</td>
          <td>0.162577</td>
          <td>25.784304</td>
          <td>0.417593</td>
          <td>0.040512</td>
          <td>0.021147</td>
        </tr>
      </tbody>
    </table>
    <p>100000 rows × 15 columns</p>
    </div>



.. code:: ipython3

    samples_w_errs_gaap = errorModel_gaap(samples_truth)
    samples_w_errs_gaap.data



.. parsed-literal::

    [2m2026-12-09 19:18:33[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_truth: None, error_model_gaap[0m


.. parsed-literal::

    [2m2026-12-09 19:18:33[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_error_model_gaap: inprogress_output_error_model_gaap.pq, error_model_gaap[0m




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
          <th>major</th>
          <th>minor</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th>0</th>
          <td>1.398944</td>
          <td>26.851889</td>
          <td>0.545250</td>
          <td>26.908462</td>
          <td>0.226000</td>
          <td>26.084295</td>
          <td>0.100519</td>
          <td>25.049668</td>
          <td>0.066255</td>
          <td>24.705629</td>
          <td>0.092704</td>
          <td>24.094762</td>
          <td>0.122058</td>
          <td>0.048385</td>
          <td>0.041138</td>
        </tr>
        <tr>
          <th>1</th>
          <td>2.285624</td>
          <td>inf</td>
          <td>inf</td>
          <td>27.423506</td>
          <td>0.343843</td>
          <td>26.680450</td>
          <td>0.168767</td>
          <td>26.173725</td>
          <td>0.176849</td>
          <td>26.356024</td>
          <td>0.371042</td>
          <td>25.921054</td>
          <td>0.537201</td>
          <td>0.058515</td>
          <td>0.047630</td>
        </tr>
        <tr>
          <th>2</th>
          <td>1.495130</td>
          <td>27.084638</td>
          <td>0.645135</td>
          <td>inf</td>
          <td>inf</td>
          <td>27.716981</td>
          <td>0.394057</td>
          <td>25.847567</td>
          <td>0.134093</td>
          <td>25.152970</td>
          <td>0.137595</td>
          <td>24.337756</td>
          <td>0.151348</td>
          <td>0.066929</td>
          <td>0.052391</td>
        </tr>
        <tr>
          <th>3</th>
          <td>0.842592</td>
          <td>inf</td>
          <td>inf</td>
          <td>28.214737</td>
          <td>0.616803</td>
          <td>27.621762</td>
          <td>0.362094</td>
          <td>26.180843</td>
          <td>0.176254</td>
          <td>25.709353</td>
          <td>0.218128</td>
          <td>26.135156</td>
          <td>0.621013</td>
          <td>0.008193</td>
          <td>0.006551</td>
        </tr>
        <tr>
          <th>4</th>
          <td>1.588960</td>
          <td>26.434785</td>
          <td>0.397757</td>
          <td>25.954269</td>
          <td>0.099396</td>
          <td>25.928003</td>
          <td>0.087124</td>
          <td>25.928472</td>
          <td>0.142167</td>
          <td>25.470809</td>
          <td>0.178639</td>
          <td>25.196550</td>
          <td>0.306010</td>
          <td>0.020406</td>
          <td>0.013653</td>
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
          <th>99995</th>
          <td>0.389450</td>
          <td>27.245305</td>
          <td>0.715597</td>
          <td>26.278291</td>
          <td>0.131822</td>
          <td>25.391998</td>
          <td>0.054263</td>
          <td>25.113213</td>
          <td>0.069710</td>
          <td>24.871545</td>
          <td>0.106652</td>
          <td>24.837180</td>
          <td>0.228354</td>
          <td>0.025367</td>
          <td>0.017945</td>
        </tr>
        <tr>
          <th>99996</th>
          <td>1.481047</td>
          <td>26.424960</td>
          <td>0.394917</td>
          <td>26.570657</td>
          <td>0.169374</td>
          <td>26.022221</td>
          <td>0.094703</td>
          <td>25.243314</td>
          <td>0.078203</td>
          <td>24.838961</td>
          <td>0.103656</td>
          <td>24.197164</td>
          <td>0.132679</td>
          <td>0.023240</td>
          <td>0.020468</td>
        </tr>
        <tr>
          <th>99997</th>
          <td>2.023548</td>
          <td>26.888255</td>
          <td>0.558746</td>
          <td>26.540787</td>
          <td>0.165462</td>
          <td>26.306045</td>
          <td>0.121622</td>
          <td>26.193689</td>
          <td>0.178862</td>
          <td>25.909850</td>
          <td>0.258340</td>
          <td>25.383026</td>
          <td>0.355783</td>
          <td>0.038434</td>
          <td>0.029470</td>
        </tr>
        <tr>
          <th>99998</th>
          <td>1.548204</td>
          <td>26.940066</td>
          <td>0.593864</td>
          <td>25.997136</td>
          <td>0.107105</td>
          <td>26.087164</td>
          <td>0.104397</td>
          <td>25.766696</td>
          <td>0.128926</td>
          <td>25.502590</td>
          <td>0.190927</td>
          <td>25.089940</td>
          <td>0.291957</td>
          <td>0.144329</td>
          <td>0.074078</td>
        </tr>
        <tr>
          <th>99999</th>
          <td>1.739491</td>
          <td>27.592319</td>
          <td>0.897722</td>
          <td>26.580941</td>
          <td>0.171147</td>
          <td>26.607768</td>
          <td>0.157687</td>
          <td>26.436671</td>
          <td>0.219287</td>
          <td>25.883757</td>
          <td>0.252770</td>
          <td>25.662733</td>
          <td>0.441224</td>
          <td>0.040512</td>
          <td>0.021147</td>
        </tr>
      </tbody>
    </table>
    <p>100000 rows × 15 columns</p>
    </div>



.. code:: ipython3

    samples_w_errs_auto = errorModel_auto(samples_truth)
    samples_w_errs_auto.data



.. parsed-literal::

    [2m2026-12-09 19:18:33[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_truth: None, error_model_auto[0m


.. parsed-literal::

    [2m2026-12-09 19:18:33[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_error_model_auto: inprogress_output_error_model_auto.pq, error_model_auto[0m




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
          <th>major</th>
          <th>minor</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th>0</th>
          <td>1.398944</td>
          <td>28.896732</td>
          <td>1.712945</td>
          <td>26.693199</td>
          <td>0.167158</td>
          <td>26.086243</td>
          <td>0.087382</td>
          <td>25.377180</td>
          <td>0.076283</td>
          <td>24.658654</td>
          <td>0.077163</td>
          <td>24.002415</td>
          <td>0.097368</td>
          <td>0.048385</td>
          <td>0.041138</td>
        </tr>
        <tr>
          <th>1</th>
          <td>2.285624</td>
          <td>28.196050</td>
          <td>1.204321</td>
          <td>27.441216</td>
          <td>0.313121</td>
          <td>26.658114</td>
          <td>0.145316</td>
          <td>26.258552</td>
          <td>0.166092</td>
          <td>25.838558</td>
          <td>0.215886</td>
          <td>25.338988</td>
          <td>0.304842</td>
          <td>0.058515</td>
          <td>0.047630</td>
        </tr>
        <tr>
          <th>2</th>
          <td>1.495130</td>
          <td>28.365638</td>
          <td>1.326209</td>
          <td>inf</td>
          <td>inf</td>
          <td>28.651875</td>
          <td>0.700235</td>
          <td>25.879935</td>
          <td>0.121055</td>
          <td>25.068773</td>
          <td>0.112836</td>
          <td>24.341677</td>
          <td>0.133556</td>
          <td>0.066929</td>
          <td>0.052391</td>
        </tr>
        <tr>
          <th>3</th>
          <td>0.842592</td>
          <td>inf</td>
          <td>inf</td>
          <td>33.756073</td>
          <td>5.097930</td>
          <td>27.124939</td>
          <td>0.208533</td>
          <td>26.102347</td>
          <td>0.139964</td>
          <td>25.520931</td>
          <td>0.159400</td>
          <td>25.088528</td>
          <td>0.240056</td>
          <td>0.008193</td>
          <td>0.006551</td>
        </tr>
        <tr>
          <th>4</th>
          <td>1.588960</td>
          <td>26.270941</td>
          <td>0.315604</td>
          <td>26.175661</td>
          <td>0.104878</td>
          <td>26.023016</td>
          <td>0.080795</td>
          <td>25.825106</td>
          <td>0.110423</td>
          <td>25.576893</td>
          <td>0.167738</td>
          <td>25.024468</td>
          <td>0.228405</td>
          <td>0.020406</td>
          <td>0.013653</td>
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
          <th>99995</th>
          <td>0.389450</td>
          <td>26.277804</td>
          <td>0.317823</td>
          <td>26.330070</td>
          <td>0.120226</td>
          <td>25.417970</td>
          <td>0.047378</td>
          <td>25.085856</td>
          <td>0.057689</td>
          <td>24.917353</td>
          <td>0.094970</td>
          <td>24.775759</td>
          <td>0.185903</td>
          <td>0.025367</td>
          <td>0.017945</td>
        </tr>
        <tr>
          <th>99996</th>
          <td>1.481047</td>
          <td>26.947076</td>
          <td>0.530007</td>
          <td>26.827262</td>
          <td>0.184143</td>
          <td>25.958435</td>
          <td>0.076502</td>
          <td>25.198143</td>
          <td>0.063729</td>
          <td>25.103088</td>
          <td>0.111725</td>
          <td>24.070883</td>
          <td>0.101251</td>
          <td>0.023240</td>
          <td>0.020468</td>
        </tr>
        <tr>
          <th>99997</th>
          <td>2.023548</td>
          <td>28.360822</td>
          <td>1.305378</td>
          <td>26.799846</td>
          <td>0.181313</td>
          <td>26.521932</td>
          <td>0.126494</td>
          <td>26.296190</td>
          <td>0.167803</td>
          <td>26.221199</td>
          <td>0.289744</td>
          <td>26.627086</td>
          <td>0.772274</td>
          <td>0.038434</td>
          <td>0.029470</td>
        </tr>
        <tr>
          <th>99998</th>
          <td>1.548204</td>
          <td>26.639033</td>
          <td>0.459944</td>
          <td>26.065953</td>
          <td>0.108012</td>
          <td>26.032406</td>
          <td>0.093912</td>
          <td>25.758063</td>
          <td>0.120580</td>
          <td>25.300965</td>
          <td>0.152072</td>
          <td>25.319683</td>
          <td>0.332302</td>
          <td>0.144329</td>
          <td>0.074078</td>
        </tr>
        <tr>
          <th>99999</th>
          <td>1.739491</td>
          <td>27.434691</td>
          <td>0.747715</td>
          <td>26.302405</td>
          <td>0.118123</td>
          <td>26.498903</td>
          <td>0.123780</td>
          <td>26.198033</td>
          <td>0.154030</td>
          <td>26.000326</td>
          <td>0.241543</td>
          <td>24.834250</td>
          <td>0.196748</td>
          <td>0.040512</td>
          <td>0.021147</td>
        </tr>
      </tbody>
    </table>
    <p>100000 rows × 15 columns</p>
    </div>



Notice some of the magnitudes are inf’s. These are non-detections
(i.e. the noisy flux was negative). You can change the nSigma limit for
non-detections by setting ``sigLim=...``. For example, if ``sigLim=5``,
then all fluxes with ``SNR<5`` are flagged as non-detections.

Let’s plot the error as a function of magnitude

.. code:: ipython3

    %matplotlib inline
    
    fig, axes_ = plt.subplots(ncols=3, nrows=2, figsize=(15, 9), dpi=100)
    axes = axes_.reshape(-1)
    for i, band in enumerate("ugrizy"):
        ax = axes[i]
        # pull out the magnitudes and errors
        mags = samples_w_errs.data[band].to_numpy()
        errs = samples_w_errs.data[band + "_err"].to_numpy()
        
        # sort them by magnitude
        mags, errs = mags[mags.argsort()], errs[mags.argsort()]
        
        # plot errs vs mags
        #ax.plot(mags, errs, label=band) 
        
        #plt.plot(mags, errs, c='C'+str(i))
        ax.scatter(samples_w_errs_gaap.data[band].to_numpy(),
                samples_w_errs_gaap.data[band + "_err"].to_numpy(),
                    s=5, marker='.', color='C0', alpha=0.8, label='GAAP')
        
        ax.plot(mags, errs, color='C3', label='Point source')
        
        
        ax.legend()
        ax.set_xlim(18, 31)
        ax.set_ylim(-0.1, 3.5)
        ax.set(xlabel=band+" Band Magnitude (AB)", ylabel="Error (mags)")




.. image:: 01_Photometric_Realization_files/01_Photometric_Realization_22_0.png


.. code:: ipython3

    %matplotlib inline
    
    fig, axes_ = plt.subplots(ncols=3, nrows=2, figsize=(15, 9), dpi=100)
    axes = axes_.reshape(-1)
    for i, band in enumerate("ugrizy"):
        ax = axes[i]
        # pull out the magnitudes and errors
        mags = samples_w_errs.data[band].to_numpy()
        errs = samples_w_errs.data[band + "_err"].to_numpy()
        
        # sort them by magnitude
        mags, errs = mags[mags.argsort()], errs[mags.argsort()]
        
        # plot errs vs mags
        #ax.plot(mags, errs, label=band) 
        
        #plt.plot(mags, errs, c='C'+str(i))
        ax.scatter(samples_w_errs_auto.data[band].to_numpy(),
                samples_w_errs_auto.data[band + "_err"].to_numpy(),
                    s=5, marker='.', color='C0', alpha=0.8, label='AUTO')
        
        ax.plot(mags, errs, color='C3', label='Point source')
        
        
        ax.legend()
        ax.set_xlim(18, 31)
        ax.set_ylim(-0.1, 3.5)
        ax.set(xlabel=band+" Band Magnitude (AB)", ylabel="Error (mags)")




.. image:: 01_Photometric_Realization_files/01_Photometric_Realization_23_0.png


You can see that the photometric error increases as magnitude gets
dimmer, just like you would expect, and that the extended source errors
are greater than the point source errors. The extended source errors are
also scattered, because the galaxies have random sizes.

Also, you can find the GAaP and AUTO magnitude error are scattered due
to variable galaxy sizes. Also, you can find that there are gaps between
GAAP magnitude error and point souce magnitude error, this is because
the additional factors due to aperture sizes have a minimum value of
:math:`\sqrt{(\sigma^2+A_{\mathrm{min}})/\sigma^2}`, where
:math:`\sigma` is the width of the beam, :math:`A_{\min}` is an offset
of the aperture sizes (taken to be 0.7 arcmin here).

You can also see that there are *very* faint galaxies in this sample.
That’s because, by default, the error model returns magnitudes for all
positive fluxes. If you want these galaxies flagged as non-detections
instead, you can set e.g. ``sigLim=5``, and everything with ``SNR<5``
will be flagged as a non-detection.
