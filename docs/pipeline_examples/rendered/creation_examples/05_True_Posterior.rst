Using a Creator to Calculate True Posteriors for a Galaxy Sample
================================================================

author: John Franklin Crenshaw, Sam Schmidt, Eric Charles, others…

last run successfully: March 7, 2024

This notebook demonstrates how to use a RAIL Engine to calculate true
posteriors for galaxy samples drawn from the same Engine. Note that this
notebook assumes you have already read through
``00_Quick_start_in_Creation.ipynb``.

Calculating posteriors is more complicated than drawing samples, because
it requires more knowledge of the engine that underlies the Engine. In
this example, we will use the same engine we used in Degradation demo:
``FlowEngine`` which wraps a normalizing flow from the
`pzflow <https://github.com/jfcrenshaw/pzflow>`__ package.

This notebook will cover three scenarios of increasing complexity:

1. Calculating posteriors without errors

2. Calculating posteriors while convolving errors

3. Calculating posteriors with missing bands

**Note:** If you’re planning to run this in a notebook, you may want to
use interactive mode instead. See
`True_Posterior.ipynb <https://github.com/LSSTDESC/rail/blob/main/interactive_examples/creation_examples/True_Posterior.ipynb>`__
in the ``interactive_examples/creation_examples/`` folder for a version
of this notebook in interactive mode.

.. code:: ipython3

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from pzflow.examples import get_example_flow
    from rail.creation.engines.flowEngine import FlowCreator, FlowPosterior
    from rail.creation.degraders.photometric_errors import LSSTErrorModel
    from rail.creation.degraders.quantityCut import QuantityCut
    from rail.creation.degraders.spectroscopic_degraders import (
        InvRedshiftIncompleteness,
        LineConfusion,
    )
    from rail.core.data import TableHandle
    from rail.core.stage import RailStage
    from rail.tools.table_tools import ColumnMapper
    from rail.tools.flow_handle import FlowHandle

.. code:: ipython3

    import pzflow
    import os
    
    flow_file = os.path.join(
        os.path.dirname(pzflow.__file__), "example_files", "example-flow.pzflow.pkl"
    )


1. Calculating posteriors without errors
----------------------------------------

For a basic first example, let’s make a Creator with no degradation and
draw a sample.

Note that the ``FlowEngine.sample`` method is handing back a
``DataHandle``. When talking to rail stages we can use this as though it
were the underlying data and pass it as an argument. This allows the
rail stages to keep track of where their inputs are coming from.

.. code:: ipython3

    n_samples = 6
    # create the FlowCreator
    flowCreator = FlowCreator.make_stage(name="truth", model=flow_file, n_samples=n_samples)
    # draw a few samples
    samples_truth = flowCreator.sample(6, seed=0)



.. parsed-literal::

    [2m2026-12-09 19:18:47[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: /Users/echarles/miniconda3/envs/rail/lib/python3.14/site-packages/pzflow/example_files/example-flow.pzflow.pkl, truth[0m


.. parsed-literal::

    [2m2026-12-09 19:18:49[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_truth: inprogress_output_truth.pq, truth[0m


Now, let’s calculate true posteriors for this sample. Note the important
fact here: these are literally the true posteriors for the sample
because pzflow gives us direct access to the probability distribution
from which the sample was drawn!

When calculating posteriors, the Engine will always require ``data``,
which is a pandas DataFrame of the galaxies for which we are calculating
posteriors (in out case the ``samples_truth``). Because we are using a
``FlowEngine``, we also must provide ``grid``, because ``FlowEngine``
calculates posteriors over a grid of redshift values.

Let’s calculate posteriors for every galaxy in our sample:

.. code:: ipython3

    flow_post = FlowPosterior.make_stage(
        name="truth_post",
        column="redshift",
        grid=np.linspace(0, 2.5, 100),
        marg_rules=dict(flag=np.nan, u=lambda row: np.linspace(25, 31, 10)),
        model=flow_file
    )



.. parsed-literal::

    [2m2026-12-09 19:18:49[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: /Users/echarles/miniconda3/envs/rail/lib/python3.14/site-packages/pzflow/example_files/example-flow.pzflow.pkl, truth_post[0m


.. code:: ipython3

    pdfs = flow_post.get_posterior(samples_truth, column="redshift")



.. parsed-literal::

    [2m2026-12-09 19:18:49[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_truth: None, truth_post[0m


.. parsed-literal::

    [2m2026-12-09 19:18:50[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_truth_post: inprogress_output_truth_post.hdf5, truth_post[0m


Note that Creator returns the pdfs as a
`qp <https://github.com/LSSTDESC/qp>`__ Ensemble:

.. code:: ipython3

    pdfs.data





.. parsed-literal::

    Ensemble(the_class=interp,shape=(6, 100))



Let’s plot these pdfs:

.. code:: ipython3

    fig, axes = plt.subplots(2, 3, constrained_layout=True, dpi=120)
    
    for i, ax in enumerate(axes.flatten()):
        # plot the pdf
        pdfs.data[i].plot_native(axes=ax)
    
        # plot the true redshift
        ax.axvline(samples_truth.data["redshift"][i], c="k", ls="--")
    
        # remove x-ticks on top row
        if i < 3:
            ax.set(xticks=[])
        # set x-label on bottom row
        else:
            ax.set(xlabel="redshift")
        # set y-label on far left column
        if i % 3 == 0:
            ax.set(ylabel="p(z)")




.. image:: 05_True_Posterior_files/05_True_Posterior_12_0.png


The true posteriors are in blue, and the true redshifts are marked by
the vertical black lines.

## 2. Calculating posteriors while convolving errors Now, let’s get a
little more sophisticated.

Let’s recreate the Engine/Degredation we were using at the end of the
Degradation demo.

I will make one change however: the LSST Error Model sometimes results
in non-detections for faint galaxies. These non-detections are flagged
with inf. Calculating posteriors for galaxies with non-detections is
more complicated, so for now, I will add one additional QuantityCut to
remove any galaxies with missing magnitudes. To see how to calculate
posteriors for galaxies with missing magnitudes, see `Section
3 <#MissingBands>`__.

Now let’s draw a degraded sample:

.. code:: ipython3

    # set up the error model
    
    n_samples = 50
    # create the FlowEngine
    flowEngine_degr = FlowCreator.make_stage(
        name="degraded", model=flow_file, n_samples=n_samples
    )
    # draw a few samples
    samples_degr = flowEngine_degr.sample(n_samples, seed=0)
    errorModel = LSSTErrorModel.make_stage(name="lsst_errors", input="xx", sigLim=5)
    quantityCut = QuantityCut.make_stage(
        name="gold_cut", input="xx", cuts={band: np.inf for band in "ugrizy"}
    )
    inv_incomplete = InvRedshiftIncompleteness.make_stage(
        name="incompleteness", pivot_redshift=0.8
    )
    
    OII = 3727
    OIII = 5007
    
    lc_2p_0II_0III = LineConfusion.make_stage(
        name="lc_2p_0II_0III", true_wavelen=OII, wrong_wavelen=OIII, frac_wrong=0.02
    )
    lc_1p_0III_0II = LineConfusion.make_stage(
        name="lc_1p_0III_0II", true_wavelen=OIII, wrong_wavelen=OII, frac_wrong=0.01
    )
    detection = QuantityCut.make_stage(name="detection", cuts={"i": 25.3})
    
    data = samples_degr
    for degr in [
        errorModel,
        quantityCut,
        inv_incomplete,
        lc_2p_0II_0III,
        lc_1p_0III_0II,
        detection,
    ]:
        data = degr(data)



.. parsed-literal::

    [2m2026-12-09 19:18:51[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: /Users/echarles/miniconda3/envs/rail/lib/python3.14/site-packages/pzflow/example_files/example-flow.pzflow.pkl, degraded[0m


.. parsed-literal::

    [2m2026-12-09 19:18:52[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_degraded: inprogress_output_degraded.pq, degraded[0m


.. parsed-literal::

    [2m2026-12-09 19:18:52[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_degraded: xx, lsst_errors[0m


.. parsed-literal::

    [2m2026-12-09 19:18:52[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_lsst_errors: inprogress_output_lsst_errors.pq, lsst_errors[0m


.. parsed-literal::

    [2m2026-12-09 19:18:52[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_lsst_errors: xx, gold_cut[0m


.. parsed-literal::

    [2m2026-12-09 19:18:52[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_gold_cut: inprogress_output_gold_cut.pq, gold_cut[0m


.. parsed-literal::

    [2m2026-12-09 19:18:52[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_gold_cut: None, incompleteness[0m


.. parsed-literal::

    [2m2026-12-09 19:18:52[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_incompleteness: inprogress_output_incompleteness.pq, incompleteness[0m


.. parsed-literal::

    [2m2026-12-09 19:18:52[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_incompleteness: None, lc_2p_0II_0III[0m


.. parsed-literal::

    [2m2026-12-09 19:18:52[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_lc_2p_0II_0III: inprogress_output_lc_2p_0II_0III.pq, lc_2p_0II_0III[0m


.. parsed-literal::

    [2m2026-12-09 19:18:52[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_lc_2p_0II_0III: None, lc_1p_0III_0II[0m


.. parsed-literal::

    [2m2026-12-09 19:18:52[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_lc_1p_0III_0II: inprogress_output_lc_1p_0III_0II.pq, lc_1p_0III_0II[0m


.. parsed-literal::

    [2m2026-12-09 19:18:52[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_lc_1p_0III_0II: None, detection[0m


.. parsed-literal::

    [2m2026-12-09 19:18:52[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_detection: inprogress_output_detection.pq, detection[0m


.. code:: ipython3

    samples_degraded_wo_nondetects = data.data
    samples_degraded_wo_nondetects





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
        </tr>
      </thead>
      <tbody>
        <tr>
          <th>0</th>
          <td>0.857864</td>
          <td>24.985173</td>
          <td>0.106886</td>
          <td>24.314128</td>
          <td>0.020427</td>
          <td>23.314523</td>
          <td>0.008628</td>
          <td>22.356027</td>
          <td>0.007003</td>
          <td>21.867502</td>
          <td>0.007889</td>
          <td>21.711306</td>
          <td>0.013081</td>
        </tr>
        <tr>
          <th>1</th>
          <td>0.456452</td>
          <td>25.370150</td>
          <td>0.149036</td>
          <td>23.623548</td>
          <td>0.011789</td>
          <td>22.141009</td>
          <td>0.005597</td>
          <td>21.479865</td>
          <td>0.005501</td>
          <td>21.122342</td>
          <td>0.005923</td>
          <td>20.863465</td>
          <td>0.007553</td>
        </tr>
        <tr>
          <th>2</th>
          <td>0.214385</td>
          <td>24.923103</td>
          <td>0.101262</td>
          <td>24.413413</td>
          <td>0.022223</td>
          <td>24.008358</td>
          <td>0.014035</td>
          <td>23.852477</td>
          <td>0.019433</td>
          <td>23.788619</td>
          <td>0.034744</td>
          <td>23.646549</td>
          <td>0.069200</td>
        </tr>
        <tr>
          <th>3</th>
          <td>1.239338</td>
          <td>24.854046</td>
          <td>0.095341</td>
          <td>24.625776</td>
          <td>0.026681</td>
          <td>24.372497</td>
          <td>0.018895</td>
          <td>23.951991</td>
          <td>0.021147</td>
          <td>23.336631</td>
          <td>0.023403</td>
          <td>22.870351</td>
          <td>0.034775</td>
        </tr>
        <tr>
          <th>4</th>
          <td>0.314718</td>
          <td>24.435423</td>
          <td>0.066041</td>
          <td>23.205241</td>
          <td>0.008909</td>
          <td>22.217148</td>
          <td>0.005675</td>
          <td>21.878280</td>
          <td>0.005951</td>
          <td>21.589939</td>
          <td>0.006913</td>
          <td>21.511640</td>
          <td>0.011270</td>
        </tr>
        <tr>
          <th>5</th>
          <td>2.148732</td>
          <td>24.866113</td>
          <td>0.096351</td>
          <td>24.664280</td>
          <td>0.027589</td>
          <td>24.499132</td>
          <td>0.021034</td>
          <td>24.482794</td>
          <td>0.033566</td>
          <td>24.362859</td>
          <td>0.057806</td>
          <td>24.172179</td>
          <td>0.109887</td>
        </tr>
        <tr>
          <th>6</th>
          <td>0.707498</td>
          <td>24.283513</td>
          <td>0.057778</td>
          <td>23.571145</td>
          <td>0.011351</td>
          <td>22.781041</td>
          <td>0.006648</td>
          <td>21.990415</td>
          <td>0.006136</td>
          <td>21.702336</td>
          <td>0.007265</td>
          <td>21.478949</td>
          <td>0.011009</td>
        </tr>
        <tr>
          <th>7</th>
          <td>0.419468</td>
          <td>25.678915</td>
          <td>0.193674</td>
          <td>24.767739</td>
          <td>0.030194</td>
          <td>23.681715</td>
          <td>0.010976</td>
          <td>23.389717</td>
          <td>0.013336</td>
          <td>23.205876</td>
          <td>0.020921</td>
          <td>23.012306</td>
          <td>0.039427</td>
        </tr>
        <tr>
          <th>8</th>
          <td>0.370970</td>
          <td>23.238653</td>
          <td>0.023300</td>
          <td>23.170851</td>
          <td>0.008728</td>
          <td>22.924177</td>
          <td>0.007050</td>
          <td>23.027946</td>
          <td>0.010232</td>
          <td>22.881517</td>
          <td>0.015959</td>
          <td>23.000283</td>
          <td>0.039009</td>
        </tr>
        <tr>
          <th>9</th>
          <td>0.351819</td>
          <td>25.434824</td>
          <td>0.157504</td>
          <td>25.122007</td>
          <td>0.041238</td>
          <td>24.542406</td>
          <td>0.021827</td>
          <td>24.380887</td>
          <td>0.030685</td>
          <td>24.236408</td>
          <td>0.051669</td>
          <td>24.324566</td>
          <td>0.125465</td>
        </tr>
        <tr>
          <th>10</th>
          <td>0.601109</td>
          <td>24.759855</td>
          <td>0.087803</td>
          <td>24.659026</td>
          <td>0.027463</td>
          <td>24.033556</td>
          <td>0.014317</td>
          <td>23.601984</td>
          <td>0.015787</td>
          <td>23.498509</td>
          <td>0.026931</td>
          <td>23.378845</td>
          <td>0.054578</td>
        </tr>
      </tbody>
    </table>
    </div>



This sample has photometric errors that we would like to convolve in the
redshift posteriors, so that the posteriors are fully consistent with
the errors. We can perform this convolution by sampling from the error
distributions, calculating posteriors, and averaging.

``FlowEngine`` has this functionality already built in - we just have to
provide ``err_samples`` to the ``get_posterior`` method.

Let’s calculate posteriors with a variable number of error samples.

.. code:: ipython3

    grid = np.linspace(0, 2.5, 100)
    
    
    def get_degr_post(key, data, **kwargs):
        flow_degr_post = FlowPosterior.make_stage(name=f"degr_post_{key}", **kwargs)
        return flow_degr_post.get_posterior(data, column="redshift")


.. code:: ipython3

    degr_kwargs = dict(
        column="redshift",
        model=flow_file,
        marg_rules=dict(flag=np.nan, u=lambda row: np.linspace(25, 31, 10)),
        grid=grid,
        seed=0,
        batch_size=2,
    )
    pdfs_errs_convolved = {
        err_samples: get_degr_post(
            f"{str(err_samples)}", data, err_samples=err_samples, **degr_kwargs
        )
        for err_samples in [1, 10, 100, 1000]
    }



.. parsed-literal::

    [2m2026-12-09 19:18:52[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: /Users/echarles/miniconda3/envs/rail/lib/python3.14/site-packages/pzflow/example_files/example-flow.pzflow.pkl, degr_post_1[0m


.. parsed-literal::

    [2m2026-12-09 19:18:52[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_detection: None, degr_post_1[0m


.. parsed-literal::

    [2m2026-12-09 19:18:54[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_degr_post_1: inprogress_output_degr_post_1.hdf5, degr_post_1[0m


.. parsed-literal::

    [2m2026-12-09 19:18:54[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: /Users/echarles/miniconda3/envs/rail/lib/python3.14/site-packages/pzflow/example_files/example-flow.pzflow.pkl, degr_post_10[0m


.. parsed-literal::

    [2m2026-12-09 19:18:54[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_detection: None, degr_post_10[0m


.. parsed-literal::

    [2m2026-12-09 19:18:56[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_degr_post_10: inprogress_output_degr_post_10.hdf5, degr_post_10[0m


.. parsed-literal::

    [2m2026-12-09 19:18:56[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: /Users/echarles/miniconda3/envs/rail/lib/python3.14/site-packages/pzflow/example_files/example-flow.pzflow.pkl, degr_post_100[0m


.. parsed-literal::

    [2m2026-12-09 19:18:56[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_detection: None, degr_post_100[0m


.. parsed-literal::

    [2m2026-12-09 19:18:59[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_degr_post_100: inprogress_output_degr_post_100.hdf5, degr_post_100[0m


.. parsed-literal::

    [2m2026-12-09 19:18:59[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: /Users/echarles/miniconda3/envs/rail/lib/python3.14/site-packages/pzflow/example_files/example-flow.pzflow.pkl, degr_post_1000[0m


.. parsed-literal::

    [2m2026-12-09 19:18:59[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_detection: None, degr_post_1000[0m


.. parsed-literal::

    [2m2026-12-09 19:19:06[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_degr_post_1000: inprogress_output_degr_post_1000.hdf5, degr_post_1000[0m


.. code:: ipython3

    fig, axes = plt.subplots(2, 3, dpi=120)
    
    for i, ax in enumerate(axes.flatten()):
        # set dummy values for xlim
        xlim = [np.inf, -np.inf]
    
        for pdfs_ in pdfs_errs_convolved.values():
            # plot the pdf
            pdfs_.data[i].plot_native(axes=ax)
    
            # get the x value where the pdf first rises above 2
            xmin = grid[np.argmax(pdfs_.data[i].pdf(grid)[0] > 2)]
            if xmin < xlim[0]:
                xlim[0] = xmin
    
            # get the x value where the pdf finally falls below 2
            xmax = grid[-np.argmax(pdfs_.data[i].pdf(grid)[::-1] > 2)]
            if xmax > xlim[1]:
                xlim[1] = xmax
    
        # plot the true redshift
        z_true = samples_degraded_wo_nondetects["redshift"].iloc[i]
        ax.axvline(z_true, c="k", ls="--")
    
        # set x-label on bottom row
        if i >= 3:
            ax.set(xlabel="redshift")
        # set y-label on far left column
        if i % 3 == 0:
            ax.set(ylabel="p(z)")
    
        # set the x-limits so we can see more detail
        xlim[0] -= 0.2
        xlim[1] += 0.2
        ax.set(xlim=xlim, yticks=[])
    
    # create the legend
    axes[0, 1].plot([], [], c="C0", label=f"1 sample")
    for i, n in enumerate([10, 100, 1000]):
        axes[0, 1].plot([], [], c=f"C{i+1}", label=f"{n} samples")
    axes[0, 1].legend(
        bbox_to_anchor=(0.5, 1.3),
        loc="upper center",
        ncol=4,
    )
    
    plt.show()




.. image:: 05_True_Posterior_files/05_True_Posterior_21_0.png


You can see the effect of convolving the errors. In particular, notice
that without error convolution (1 sample), the redshift posterior is
often totally inconsistent with the true redshift (marked by the
vertical black line). As you convolve more samples, the posterior
generally broadens and becomes consistent with the true redshift.

Also notice how the posterior continues to change as you convolve more
and more samples. This suggests that you need to do a little testing to
ensure that you have convolved enough samples.

3. Calculating posteriors with missing bands
--------------------------------------------

Now let’s finally tackle posterior calculation with missing bands.

First, lets make a sample that has missing bands. Let’s use the same
degrader as we used above, except without the final QuantityCut that
removed non-detections:

.. code:: ipython3

    samples_degraded = lc_1p_0III_0II.get_handle('output')


You can see that galaxy 3 has a non-detection in the u band.
``FlowEngine`` can handle missing values by marginalizing over that
value. By default, ``FlowEngine`` will marginalize over NaNs in the u
band, using the grid ``u = np.linspace(25, 31, 10)``. This default grid
should work in most cases, but you may want to change the flag for
non-detections, use a different grid for the u band, or marginalize over
non-detections in other bands. In order to do these things, you must
supply ``FlowEngine`` with marginalization rules in the form of the
``marg_rules`` dictionary.

Let’s imagine we want to use a different grid for u band
marginalization. In order to determine what grid to use, we will create
a histogram of non-detections in u band vs true u band magnitude
(assuming year 10 LSST errors). This will tell me what are reasonable
values of u to marginalize over.

.. code:: ipython3

    # get true u band magnitudes
    true_u = flowEngine_degr.get_handle('output').data["u"].to_numpy()
    # get the observed u band magnitudes
    obs_u = errorModel.get_handle('output').data["u"].to_numpy()
    
    # create the figure
    fig, ax = plt.subplots(constrained_layout=True, dpi=100)
    # plot the u band detections
    ax.hist(true_u[np.isfinite(obs_u)], bins=10, range=(23, 31), label="detected")
    # plot the u band non-detections
    ax.hist(true_u[~np.isfinite(obs_u)], bins=10, range=(23, 31), label="non-detected")
    
    ax.legend()
    ax.set(xlabel="true u magnitude")
    
    plt.show()




.. image:: 05_True_Posterior_files/05_True_Posterior_26_0.png


Based on this histogram, I will marginalize over u band values from 25
to 31. Like how I tested different numbers of error samples above, here
I will test different resolutions for the u band grid.

I will provide our new u band grid in the ``marg_rules`` dictionary,
which will also include ``"flag"`` which tells ``FlowEngine`` what my
flag for non-detections is. In this simple example, we are using a fixed
grid for the u band, but notice that the u band rule takes the form of a
function - this is because the grid over which to marginalize can be a
function of any of the other variables in the row. If I wanted to
marginalize over any other bands, I would need to include corresponding
rules in ``marg_rules`` too.

For this example, I will only calculate pdfs for galaxy 3, which is the
galaxy with a non-detection in the u band. Also, similarly to how I
tested the error convolution with a variable number of samples, I will
test the marginalization with varying resolutions for the marginalized
grid.

.. code:: ipython3

    from rail.tools.table_tools import RowSelector
    
    # dict to save the marginalized posteriors
    pdfs_u_marginalized = {}
    
    row3_selector = RowSelector.make_stage(name="select_row3", start_row=3, stop_row=4)
    row3_degraded = row3_selector(samples_degraded)
    
    degr_post_kwargs = dict(
        grid=grid, err_samples=10000, seed=0, model=flow_file, column="redshift"
    )
    
    # iterate over variable grid resolution
    for nbins in [10, 20, 50, 100]:
        # set up the marginalization rules for this grid resolution
        marg_rules = {
            "flag": errorModel.config["ndFlag"],
            "u": lambda row: np.linspace(25, 31, nbins),
        }
    
        # calculate the posterior by marginalizing over u and sampling
        # from the error distributions of the other galaxies
        pdfs_u_marginalized[nbins] = get_degr_post(
            f"degr_post_nbins_{nbins}",
            row3_degraded,
            marg_rules=marg_rules,
            **degr_post_kwargs,
        )



.. parsed-literal::

    [2m2026-12-09 19:19:06[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_lc_1p_0III_0II: None, select_row3[0m


.. parsed-literal::

    [2m2026-12-09 19:19:06[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_select_row3: inprogress_output_select_row3.pq, select_row3[0m


.. parsed-literal::

    [2m2026-12-09 19:19:06[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: /Users/echarles/miniconda3/envs/rail/lib/python3.14/site-packages/pzflow/example_files/example-flow.pzflow.pkl, degr_post_degr_post_nbins_10[0m


.. parsed-literal::

    [2m2026-12-09 19:19:06[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_select_row3: None, degr_post_degr_post_nbins_10[0m


.. parsed-literal::

    [2m2026-12-09 19:19:11[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_degr_post_degr_post_nbins_10: inprogress_output_degr_post_degr_post_nbins_10.hdf5, degr_post_degr_post_nbins_10[0m


.. parsed-literal::

    [2m2026-12-09 19:19:11[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: /Users/echarles/miniconda3/envs/rail/lib/python3.14/site-packages/pzflow/example_files/example-flow.pzflow.pkl, degr_post_degr_post_nbins_20[0m


.. parsed-literal::

    [2m2026-12-09 19:19:11[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_select_row3: None, degr_post_degr_post_nbins_20[0m


.. parsed-literal::

    [2m2026-12-09 19:19:15[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_degr_post_degr_post_nbins_20: inprogress_output_degr_post_degr_post_nbins_20.hdf5, degr_post_degr_post_nbins_20[0m


.. parsed-literal::

    [2m2026-12-09 19:19:15[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: /Users/echarles/miniconda3/envs/rail/lib/python3.14/site-packages/pzflow/example_files/example-flow.pzflow.pkl, degr_post_degr_post_nbins_50[0m


.. parsed-literal::

    [2m2026-12-09 19:19:15[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_select_row3: None, degr_post_degr_post_nbins_50[0m


.. parsed-literal::

    [2m2026-12-09 19:19:19[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_degr_post_degr_post_nbins_50: inprogress_output_degr_post_degr_post_nbins_50.hdf5, degr_post_degr_post_nbins_50[0m


.. parsed-literal::

    [2m2026-12-09 19:19:19[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: /Users/echarles/miniconda3/envs/rail/lib/python3.14/site-packages/pzflow/example_files/example-flow.pzflow.pkl, degr_post_degr_post_nbins_100[0m


.. parsed-literal::

    [2m2026-12-09 19:19:19[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_select_row3: None, degr_post_degr_post_nbins_100[0m


.. parsed-literal::

    [2m2026-12-09 19:19:24[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_degr_post_degr_post_nbins_100: inprogress_output_degr_post_degr_post_nbins_100.hdf5, degr_post_degr_post_nbins_100[0m


.. code:: ipython3

    fig, ax = plt.subplots(dpi=100)
    for i in [10, 20, 50, 100]:
        pdfs_u_marginalized[i]()[0].plot_native(axes=ax, label=f"{i} bins")
    ax.axvline(samples_degraded().iloc[3]["redshift"], label="True redshift", c="k")
    ax.legend()
    ax.set(xlabel="Redshift")
    plt.show()




.. image:: 05_True_Posterior_files/05_True_Posterior_29_0.png


Notice that the resolution with only 10 bins is sufficient for this
marginalization.

In this example, only one of the bands featured a non-detection, but you
can easily marginalize over more bands by including corresponding rules
in the ``marg_rules`` dict. Note that marginalizing over multiple bands
quickly gets expensive.


