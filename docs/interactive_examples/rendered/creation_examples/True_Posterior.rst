Using a Creator to Calculate True Posteriors for a Galaxy Sample
================================================================

author: John Franklin Crenshaw, Sam Schmidt, Eric Charles, others…

last run successfully: Feb 9, 2026

This notebook demonstrates how to use a RAIL Engine to calculate true
posteriors for galaxy samples drawn from the same Engine. Note that this
notebook assumes you have already read through
``00_Quick_Start_in_Creation.ipynb``.

Calculating posteriors is more complicated than drawing samples, because
it requires more knowledge of the engine that underlies the Engine. In
this example, we will use the same engine we used in Degradation demo:
``FlowEngine`` which wraps a normalizing flow from the
`pzflow <https://github.com/jfcrenshaw/pzflow>`__ package.

This notebook will cover three scenarios of increasing complexity:

1. Calculating posteriors without errors

2. Calculating posteriors while convolving errors

3. Calculating posteriors with missing bands

**Note:** If you’re interested in running this in pipeline mode, see
`05_True_Posterior.ipynb <https://github.com/LSSTDESC/rail/blob/main/pipeline_examples/creation_examples/05_True_Posterior.ipynb>`__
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


.. code:: ipython3

    flow_file = os.path.join(
        os.path.dirname(pzflow.__file__), "example_files", "example-flow.pzflow.pkl"
    )

1. Calculating posteriors without errors
----------------------------------------

For a basic first example, let’s make a Creator with no degradation and
draw a sample.

.. code:: ipython3

    samples_truth = ri.creation.engines.flowEngine.flow_creator(
        n_samples=6, model=flow_file, seed=0
    )


.. parsed-literal::

    [2m2026-12-09 18:31:37[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: /Users/echarles/miniconda3/envs/rail/lib/python3.14/site-packages/pzflow/example_files/example-flow.pzflow.pkl, FlowCreator[0m


.. parsed-literal::

    [2m2026-12-09 18:31:39[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, FlowCreator[0m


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

    pdfs = ri.creation.engines.flowEngine.flow_posterior(
        input_data=samples_truth["output"],
        name="truth_post",
        column="redshift",
        grid=np.linspace(0, 2.5, 100),
        marg_rules=dict(flag=np.nan, u=lambda _: np.linspace(25, 31, 10)),
        model=flow_file,
    )


.. parsed-literal::

    [2m2026-12-09 18:31:39[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: /Users/echarles/miniconda3/envs/rail/lib/python3.14/site-packages/pzflow/example_files/example-flow.pzflow.pkl, truth_post[0m


.. parsed-literal::

    [2m2026-12-09 18:31:39[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, truth_post[0m


.. parsed-literal::

    [2m2026-12-09 18:31:40[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_truth_post: inprogress_output_truth_post.hdf5, truth_post[0m


Note that Creator returns the pdfs as a
`qp <https://github.com/LSSTDESC/qp>`__ Ensemble:

.. code:: ipython3

    pdfs["output"]




.. parsed-literal::

    Ensemble(the_class=interp,shape=(6, 100))



Let’s plot these pdfs:

.. code:: ipython3

    fig, axes = plt.subplots(2, 3, constrained_layout=True, dpi=120)
    
    for i, ax in enumerate(axes.flatten()):
        # plot the pdf
        pdfs["output"][i].plot_native(axes=ax)
    
        # plot the true redshift
        ax.axvline(samples_truth["output"]["redshift"][i], c="k", ls="--")
    
        # remove x-ticks on top row
        if i < 3:
            ax.set(xticks=[])
        # set x-label on bottom row
        else:
            ax.set(xlabel="redshift")
        # set y-label on far left column
        if i % 3 == 0:
            ax.set(ylabel="p(z)")



.. image:: True_Posterior_files/True_Posterior_11_0.png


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
    samples_degr = ri.creation.engines.flowEngine.flow_creator(
        n_samples=n_samples, seed=0, model=flow_file
    )
    
    OII = 3727
    OIII = 5007
    
    data = ri.creation.degraders.photometric_errors.lsst_error_model(
        sample=samples_degr["output"], sigLim=5
    )
    data = ri.creation.degraders.quantityCut.quantity_cut(
        sample=data["output"], cuts={band: np.inf for band in "ugrizy"}
    )
    data = ri.creation.degraders.spectroscopic_degraders.inv_redshift_incompleteness(
        sample=data["output"], pivot_redshift=0.8
    )
    data = ri.creation.degraders.spectroscopic_degraders.line_confusion(
        sample=data["output"], true_wavelen=OII, wrong_wavelen=OIII, frac_wrong=0.02
    )
    data = ri.creation.degraders.spectroscopic_degraders.line_confusion(
        sample=data["output"], true_wavelen=OII, wrong_wavelen=OIII, frac_wrong=0.01
    )
    samples_degraded_with_nondetects = data  # saving this for later
    data = ri.creation.degraders.quantityCut.quantity_cut(
        sample=data["output"], cuts={"i": 25.3}
    )


.. parsed-literal::

    [2m2026-12-09 18:31:40[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: /Users/echarles/miniconda3/envs/rail/lib/python3.14/site-packages/pzflow/example_files/example-flow.pzflow.pkl, FlowCreator[0m


.. parsed-literal::

    [2m2026-12-09 18:31:42[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, FlowCreator[0m


.. parsed-literal::

    [2m2026-12-09 18:31:42[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, LSSTErrorModel[0m


.. parsed-literal::

    [2m2026-12-09 18:31:42[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, LSSTErrorModel[0m


.. parsed-literal::

    [2m2026-12-09 18:31:42[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, QuantityCut[0m


.. parsed-literal::

    [2m2026-12-09 18:31:42[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, QuantityCut[0m


.. parsed-literal::

    [2m2026-12-09 18:31:42[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, InvRedshiftIncompleteness[0m


.. parsed-literal::

    [2m2026-12-09 18:31:42[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, InvRedshiftIncompleteness[0m


.. parsed-literal::

    [2m2026-12-09 18:31:42[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, LineConfusion[0m


.. parsed-literal::

    [2m2026-12-09 18:31:42[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, LineConfusion[0m


.. parsed-literal::

    [2m2026-12-09 18:31:42[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, LineConfusion[0m


.. parsed-literal::

    [2m2026-12-09 18:31:42[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, LineConfusion[0m


.. parsed-literal::

    [2m2026-12-09 18:31:42[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, QuantityCut[0m


.. parsed-literal::

    [2m2026-12-09 18:31:42[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, QuantityCut[0m


.. code:: ipython3

    samples_degraded_wo_nondetects = data["output"]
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
          <td>0.416238</td>
          <td>25.037795</td>
          <td>0.111888</td>
          <td>24.376045</td>
          <td>0.021527</td>
          <td>23.547478</td>
          <td>0.010001</td>
          <td>23.325576</td>
          <td>0.012694</td>
          <td>23.186115</td>
          <td>0.020572</td>
          <td>23.004781</td>
          <td>0.039165</td>
        </tr>
        <tr>
          <th>1</th>
          <td>0.212397</td>
          <td>25.286668</td>
          <td>0.138736</td>
          <td>24.715749</td>
          <td>0.028854</td>
          <td>24.381680</td>
          <td>0.019041</td>
          <td>24.239987</td>
          <td>0.027122</td>
          <td>24.311579</td>
          <td>0.055234</td>
          <td>24.347579</td>
          <td>0.127993</td>
        </tr>
        <tr>
          <th>2</th>
          <td>0.669989</td>
          <td>24.756647</td>
          <td>0.087557</td>
          <td>24.487343</td>
          <td>0.023675</td>
          <td>24.033310</td>
          <td>0.014314</td>
          <td>23.627721</td>
          <td>0.016122</td>
          <td>23.467314</td>
          <td>0.026209</td>
          <td>23.396656</td>
          <td>0.055448</td>
        </tr>
        <tr>
          <th>3</th>
          <td>0.487258</td>
          <td>24.513801</td>
          <td>0.070754</td>
          <td>24.247007</td>
          <td>0.019306</td>
          <td>23.585725</td>
          <td>0.010264</td>
          <td>23.380585</td>
          <td>0.013242</td>
          <td>23.328866</td>
          <td>0.023246</td>
          <td>23.088779</td>
          <td>0.042191</td>
        </tr>
        <tr>
          <th>4</th>
          <td>0.705574</td>
          <td>24.611875</td>
          <td>0.077120</td>
          <td>23.359622</td>
          <td>0.009817</td>
          <td>21.986710</td>
          <td>0.005466</td>
          <td>20.818122</td>
          <td>0.005173</td>
          <td>20.387142</td>
          <td>0.005284</td>
          <td>20.041835</td>
          <td>0.005714</td>
        </tr>
        <tr>
          <th>5</th>
          <td>0.296443</td>
          <td>22.130524</td>
          <td>0.010009</td>
          <td>20.163552</td>
          <td>0.005047</td>
          <td>18.865718</td>
          <td>0.005006</td>
          <td>18.338572</td>
          <td>0.005006</td>
          <td>18.073941</td>
          <td>0.005011</td>
          <td>17.878527</td>
          <td>0.005027</td>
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
    degr_kwargs = dict(
        column="redshift",
        model=flow_file,
        marg_rules=dict(flag=np.nan, u=lambda _: np.linspace(25, 31, 10)),
        grid=grid,
        seed=0,
        batch_size=2,
    )
    pdfs_errs_convolved = {
        err_samples: ri.creation.engines.flowEngine.flow_posterior(
            input_data=data["output"], err_samples=err_samples, **degr_kwargs
        )
        for err_samples in [1, 10, 100, 1000]
    }


.. parsed-literal::

    [2m2026-12-09 18:31:42[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: /Users/echarles/miniconda3/envs/rail/lib/python3.14/site-packages/pzflow/example_files/example-flow.pzflow.pkl, FlowPosterior[0m


.. parsed-literal::

    [2m2026-12-09 18:31:42[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, FlowPosterior[0m


.. parsed-literal::

    [2m2026-12-09 18:31:43[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, FlowPosterior[0m


.. parsed-literal::

    [2m2026-12-09 18:31:43[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: /Users/echarles/miniconda3/envs/rail/lib/python3.14/site-packages/pzflow/example_files/example-flow.pzflow.pkl, FlowPosterior[0m


.. parsed-literal::

    [2m2026-12-09 18:31:43[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, FlowPosterior[0m


.. parsed-literal::

    [2m2026-12-09 18:31:44[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, FlowPosterior[0m


.. parsed-literal::

    [2m2026-12-09 18:31:44[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: /Users/echarles/miniconda3/envs/rail/lib/python3.14/site-packages/pzflow/example_files/example-flow.pzflow.pkl, FlowPosterior[0m


.. parsed-literal::

    [2m2026-12-09 18:31:44[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, FlowPosterior[0m


.. parsed-literal::

    [2m2026-12-09 18:31:46[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, FlowPosterior[0m


.. parsed-literal::

    [2m2026-12-09 18:31:46[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: /Users/echarles/miniconda3/envs/rail/lib/python3.14/site-packages/pzflow/example_files/example-flow.pzflow.pkl, FlowPosterior[0m


.. parsed-literal::

    [2m2026-12-09 18:31:46[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, FlowPosterior[0m


.. parsed-literal::

    [2m2026-12-09 18:31:50[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, FlowPosterior[0m


.. code:: ipython3

    fig, axes = plt.subplots(2, 3, dpi=120)
    
    for i, ax in enumerate(axes.flatten()):
        # set dummy values for xlim
        xlim = [np.inf, -np.inf]
    
        for pdfs_ in pdfs_errs_convolved.values():
            # plot the pdf
            pdfs_["output"][i].plot_native(axes=ax)
    
            # get the x value where the pdf first rises above 2
            xmin = grid[np.argmax(pdfs_["output"][i].pdf(grid)[0] > 2)]
            if xmin < xlim[0]:
                xlim[0] = xmin
    
            # get the x value where the pdf finally falls below 2
            xmax = grid[-np.argmax(pdfs_["output"][i].pdf(grid)[::-1] > 2)]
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



.. image:: True_Posterior_files/True_Posterior_19_0.png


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

    samples_degraded = samples_degraded_with_nondetects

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
    true_u = ri.creation.engines.flowEngine.flow_creator(
        n_samples=n_samples, seed=0, model=flow_file
    )["output"]["u"].to_numpy()
    # get the observed u band magnitudes
    obs_u = ri.creation.degraders.photometric_errors.lsst_error_model(
        sample=samples_degr["output"], sigLim=5
    )["output"]["u"].to_numpy()
    # create the figure
    fig, ax = plt.subplots(constrained_layout=True, dpi=100)
    # plot the u band detections
    ax.hist(true_u[np.isfinite(obs_u)], bins=10, range=(23, 31), label="detected")
    # plot the u band non-detections
    ax.hist(true_u[~np.isfinite(obs_u)], bins=10, range=(23, 31), label="non-detected")
    
    ax.legend()
    ax.set(xlabel="true u magnitude")
    
    plt.show()


.. parsed-literal::

    [2m2026-12-09 18:31:51[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: /Users/echarles/miniconda3/envs/rail/lib/python3.14/site-packages/pzflow/example_files/example-flow.pzflow.pkl, FlowCreator[0m


.. parsed-literal::

    [2m2026-12-09 18:31:52[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, FlowCreator[0m


.. parsed-literal::

    [2m2026-12-09 18:31:52[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, LSSTErrorModel[0m


.. parsed-literal::

    [2m2026-12-09 18:31:52[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, LSSTErrorModel[0m



.. image:: True_Posterior_files/True_Posterior_24_4.png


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

    # dict to save the marginalized posteriors
    pdfs_u_marginalized = {}
    
    row3_degraded = ri.tools.table_tools.row_selector(
        data=samples_degraded["output"], start_row=3, stop_row=4
    )
    
    degr_post_kwargs = dict(
        grid=grid, err_samples=10000, seed=0, model=flow_file, column="redshift"
    )
    
    # iterate over variable grid resolution
    for nbins in [10, 20, 50, 100]:
        # set up the marginalization rules for this grid resolution
        marg_rules = {
            "flag": np.nan,
            "u": lambda _: np.linspace(25, 31, nbins),
        }
    
        # calculate the posterior by marginalizing over u and sampling
        # from the error distributions of the other galaxies
        pdfs_u_marginalized[nbins] = ri.creation.engines.flowEngine.flow_posterior(
            input_data=row3_degraded["output"],
            marg_rules=marg_rules,
            **degr_post_kwargs,
        )["output"]


.. parsed-literal::

    [2m2026-12-09 18:31:52[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, RowSelector[0m


.. parsed-literal::

    [2m2026-12-09 18:31:52[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, RowSelector[0m


.. parsed-literal::

    [2m2026-12-09 18:31:52[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: /Users/echarles/miniconda3/envs/rail/lib/python3.14/site-packages/pzflow/example_files/example-flow.pzflow.pkl, FlowPosterior[0m


.. parsed-literal::

    [2m2026-12-09 18:31:52[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, FlowPosterior[0m


.. parsed-literal::

    [2m2026-12-09 18:31:59[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, FlowPosterior[0m


.. parsed-literal::

    [2m2026-12-09 18:31:59[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: /Users/echarles/miniconda3/envs/rail/lib/python3.14/site-packages/pzflow/example_files/example-flow.pzflow.pkl, FlowPosterior[0m


.. parsed-literal::

    [2m2026-12-09 18:31:59[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, FlowPosterior[0m


.. parsed-literal::

    [2m2026-12-09 18:32:04[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, FlowPosterior[0m


.. parsed-literal::

    [2m2026-12-09 18:32:04[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: /Users/echarles/miniconda3/envs/rail/lib/python3.14/site-packages/pzflow/example_files/example-flow.pzflow.pkl, FlowPosterior[0m


.. parsed-literal::

    [2m2026-12-09 18:32:04[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, FlowPosterior[0m


.. parsed-literal::

    [2m2026-12-09 18:32:10[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, FlowPosterior[0m


.. parsed-literal::

    [2m2026-12-09 18:32:10[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: /Users/echarles/miniconda3/envs/rail/lib/python3.14/site-packages/pzflow/example_files/example-flow.pzflow.pkl, FlowPosterior[0m


.. parsed-literal::

    [2m2026-12-09 18:32:10[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, FlowPosterior[0m


.. parsed-literal::

    [2m2026-12-09 18:32:16[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, FlowPosterior[0m


.. code:: ipython3

    fig, ax = plt.subplots(dpi=100)
    for i in [10, 20, 50, 100]:
        pdfs_u_marginalized[i][0].plot_native(axes=ax, label=f"{i} bins")
    ax.axvline(samples_degraded["output"].iloc[3]["redshift"], label="True redshift", c="k")
    ax.legend()
    ax.set(xlabel="Redshift")
    plt.show()



.. image:: True_Posterior_files/True_Posterior_27_0.png


Notice that the resolution with only 10 bins is sufficient for this
marginalization.

In this example, only one of the bands featured a non-detection, but you
can easily marginalize over more bands by including corresponding rules
in the ``marg_rules`` dict. Note that marginalizing over multiple bands
quickly gets expensive.
