Photometric Realization from Different Magnitude Error Models
=============================================================

author: John Franklin Crenshaw, Sam Schmidt, Eric Charles, Ziang Yan

last run successfully: Feb 9, 2026

This notebook demonstrates how to do photometric realization from
different magnitude error models. For more completed degrader demo, see
``Quick_Start_in_Creation.ipynb``

If you’re interested in running this in pipeline mode, see
`01_Photometric_Realization.ipynb <https://github.com/LSSTDESC/rail/blob/main/pipeline_examples/creation_examples/01_Photometric_Realization.ipynb>`__
in the ``pipeline_examples/creation_examples/`` folder.

.. code:: ipython3

    import os
    
    import matplotlib.pyplot as plt
    import numpy as np
    import pzflow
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


Specify the path to the pretrained ‘pzflow’ used to generate samples

.. code:: ipython3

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

.. code:: ipython3

    n_samples = int(1e5)
    
    samples_truth = ri.creation.engines.flowEngine.flow_creator(
        n_samples=n_samples, model=flow_file, seed=0
    )


.. parsed-literal::

    [2m2026-12-09 18:32:45[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: /Users/echarles/miniconda3/envs/rail/lib/python3.14/site-packages/pzflow/example_files/example-flow.pzflow.pkl, FlowCreator[0m


.. parsed-literal::

    [2m2026-12-09 18:32:47[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, FlowCreator[0m


.. code:: ipython3

    samples_truth["output"]["major"] = np.abs(
        np.random.normal(loc=0.01, scale=0.1, size=n_samples)
    )  # add major and minor axes
    b_to_a = 1 - 0.5 * np.random.rand(n_samples)
    samples_truth["output"]["minor"] = samples_truth["output"]["major"] * b_to_a
    
    samples_truth["output"]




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
          <th>g</th>
          <th>r</th>
          <th>i</th>
          <th>z</th>
          <th>y</th>
          <th>major</th>
          <th>minor</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th>0</th>
          <td>0.400313</td>
          <td>27.358033</td>
          <td>26.623911</td>
          <td>25.686214</td>
          <td>25.423050</td>
          <td>25.204436</td>
          <td>25.080073</td>
          <td>0.206539</td>
          <td>0.160570</td>
        </tr>
        <tr>
          <th>1</th>
          <td>1.983561</td>
          <td>27.248891</td>
          <td>26.808618</td>
          <td>26.391002</td>
          <td>26.103835</td>
          <td>25.704334</td>
          <td>25.487085</td>
          <td>0.006163</td>
          <td>0.004156</td>
        </tr>
        <tr>
          <th>2</th>
          <td>1.633238</td>
          <td>27.760765</td>
          <td>27.373345</td>
          <td>26.985904</td>
          <td>26.473378</td>
          <td>26.110453</td>
          <td>25.726033</td>
          <td>0.154445</td>
          <td>0.124442</td>
        </tr>
        <tr>
          <th>3</th>
          <td>0.593216</td>
          <td>27.390467</td>
          <td>26.602495</td>
          <td>25.782788</td>
          <td>25.323484</td>
          <td>25.215736</td>
          <td>25.061188</td>
          <td>0.149047</td>
          <td>0.086735</td>
        </tr>
        <tr>
          <th>4</th>
          <td>1.418184</td>
          <td>27.345716</td>
          <td>26.187644</td>
          <td>25.745173</td>
          <td>24.973738</td>
          <td>24.482849</td>
          <td>23.700091</td>
          <td>0.063397</td>
          <td>0.055914</td>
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
          <th>99995</th>
          <td>1.151420</td>
          <td>28.721063</td>
          <td>27.912678</td>
          <td>26.896495</td>
          <td>26.079070</td>
          <td>25.199434</td>
          <td>24.758864</td>
          <td>0.003702</td>
          <td>0.002674</td>
        </tr>
        <tr>
          <th>99996</th>
          <td>1.359546</td>
          <td>26.043028</td>
          <td>25.756442</td>
          <td>25.520627</td>
          <td>25.080964</td>
          <td>24.695030</td>
          <td>24.119693</td>
          <td>0.008102</td>
          <td>0.005785</td>
        </tr>
        <tr>
          <th>99997</th>
          <td>1.595311</td>
          <td>27.925256</td>
          <td>27.009046</td>
          <td>26.353701</td>
          <td>25.574312</td>
          <td>25.125290</td>
          <td>24.684619</td>
          <td>0.001542</td>
          <td>0.000950</td>
        </tr>
        <tr>
          <th>99998</th>
          <td>0.849984</td>
          <td>27.391571</td>
          <td>27.111400</td>
          <td>26.471609</td>
          <td>25.585453</td>
          <td>25.270681</td>
          <td>25.192526</td>
          <td>0.153221</td>
          <td>0.129564</td>
        </tr>
        <tr>
          <th>99999</th>
          <td>0.693812</td>
          <td>27.993451</td>
          <td>26.319147</td>
          <td>24.834481</td>
          <td>23.619452</td>
          <td>23.163058</td>
          <td>22.814961</td>
          <td>0.144891</td>
          <td>0.096604</td>
        </tr>
      </tbody>
    </table>
    <p>100000 rows × 9 columns</p>
    </div>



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

    samples_w_errs = ri.creation.degraders.photometric_errors.lsst_error_model(
        sample=samples_truth["output"]
    )


.. parsed-literal::

    [2m2026-12-09 18:32:47[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, LSSTErrorModel[0m


.. parsed-literal::

    [2m2026-12-09 18:32:47[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, LSSTErrorModel[0m


For extended sources:

.. code:: ipython3

    samples_w_errs_auto = ri.creation.degraders.photometric_errors.lsst_error_model(
        sample=samples_truth["output"], extendedType="auto"
    )


.. parsed-literal::

    [2m2026-12-09 18:32:47[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, LSSTErrorModel[0m


.. parsed-literal::

    [2m2026-12-09 18:32:47[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, LSSTErrorModel[0m


.. code:: ipython3

    samples_w_errs_gaap = ri.creation.degraders.photometric_errors.lsst_error_model(
        sample=samples_truth["output"], extendedType="gaap"
    )


.. parsed-literal::

    [2m2026-12-09 18:32:47[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, LSSTErrorModel[0m


.. parsed-literal::

    [2m2026-12-09 18:32:47[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, LSSTErrorModel[0m


Notice some of the magnitudes are inf’s. These are non-detections
(i.e. the noisy flux was negative). You can change the nSigma limit for
non-detections by setting ``sigLim=...``. For example, if ``sigLim=5``,
then all fluxes with ``SNR<5`` are flagged as non-detections.

Let’s plot the error as a function of magnitude

.. code:: ipython3

    fig, axes_ = plt.subplots(ncols=3, nrows=2, figsize=(15, 9), dpi=100)
    axes = axes_.reshape(-1)
    for i, band in enumerate("ugrizy"):
        ax = axes[i]
        # pull out the magnitudes and errors
        mags = samples_w_errs["output"][band].to_numpy()
        errs = samples_w_errs["output"][band + "_err"].to_numpy()
    
        # sort them by magnitude
        mags, errs = mags[mags.argsort()], errs[mags.argsort()]
    
        # plot errs vs mags
        # ax.plot(mags, errs, label=band)
    
        # plt.plot(mags, errs, c='C'+str(i))
        ax.scatter(
            samples_w_errs_gaap["output"][band].to_numpy(),
            samples_w_errs_gaap["output"][band + "_err"].to_numpy(),
            s=5,
            marker=".",
            color="C0",
            alpha=0.8,
            label="GAAP",
        )
    
        ax.plot(mags, errs, color="C3", label="Point source")
    
        ax.legend()
        ax.set_xlim(18, 31)
        ax.set_ylim(-0.1, 3.5)
        ax.set(xlabel=band + " Band Magnitude (AB)", ylabel="Error (mags)")



.. image:: Photometric_Realization_files/Photometric_Realization_14_0.png


.. code:: ipython3

    fig, axes_ = plt.subplots(ncols=3, nrows=2, figsize=(15, 9), dpi=100)
    axes = axes_.reshape(-1)
    for i, band in enumerate("ugrizy"):
        ax = axes[i]
        # pull out the magnitudes and errors
        mags = samples_w_errs["output"][band].to_numpy()
        errs = samples_w_errs["output"][band + "_err"].to_numpy()
    
        # sort them by magnitude
        mags, errs = mags[mags.argsort()], errs[mags.argsort()]
    
        # plot errs vs mags
        # ax.plot(mags, errs, label=band)
    
        # plt.plot(mags, errs, c='C'+str(i))
        ax.scatter(
            samples_w_errs_auto["output"][band].to_numpy(),
            samples_w_errs_auto["output"][band + "_err"].to_numpy(),
            s=5,
            marker=".",
            color="C0",
            alpha=0.8,
            label="AUTO",
        )
    
        ax.plot(mags, errs, color="C3", label="Point source")
    
        ax.legend()
        ax.set_xlim(18, 31)
        ax.set_ylim(-0.1, 3.5)
        ax.set(xlabel=band + " Band Magnitude (AB)", ylabel="Error (mags)")



.. image:: Photometric_Realization_files/Photometric_Realization_15_0.png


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
