Blending Degrader demo
----------------------

Author: Shuang Liang

Last run successfully: Feb 9, 2026

This notebook demonstrate the use of
``rail.creation.degradation.unrec_bl_model``, which uses Friends of
Friends to finds sources close to each other and merge them into
unrecognized blends

**Note:** If you’re interested in running this in pipeline mode, see
`06_Blending_Degrader.ipynb <https://github.com/LSSTDESC/rail/blob/main/pipeline_examples/creation_examples/06_Blending_Degrader.ipynb>`__
in the ``pipeline_examples/creation_examples/`` folder.

.. code:: ipython3

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from rail.interactive.creation.degraders import unrec_bl_model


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

    data = np.random.normal(24, 3, size=(1000, 13))
    data[:, 0] = np.random.uniform(low=0, high=0.03, size=1000)
    data[:, 1] = np.random.uniform(low=0, high=0.03, size=1000)
    data[:, 2] = np.random.uniform(low=0, high=2, size=1000)
    
    data_truth = pd.DataFrame(
        data=data,  # values
        columns=["ra", "dec", "z_true", "u", "g", "r", "i", "z", "y", "Y", "J", "H", "F"],
    )

.. code:: ipython3

    plt.scatter(data_truth["ra"], data_truth["dec"], s=5)
    plt.xlabel("Ra [Deg]", fontsize=14)
    plt.ylabel("Dec [Deg]", fontsize=14)
    plt.show()



.. image:: Blending_Degrader_files/Blending_Degrader_4_0.png


The blending model
~~~~~~~~~~~~~~~~~~

.. code:: ipython3

    ## model configuration; linking length is in arcsecs
    lsst_zp_dict = {"u": 12.65, "g": 14.69, "r": 14.56, "i": 14.38, "z": 13.99, "y": 13.02}
    
    outputs = unrec_bl_model.unrec_bl_model(
        sample=data_truth,
        ra_label="ra",
        dec_label="dec",
        linking_lengths=1.0,
        bands="ugrizy",
        zp_dict=lsst_zp_dict,
        ref_band="i",
        redshift_col="z_true",
    )


.. parsed-literal::

    [2m2026-12-09 18:31:28[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, UnrecBlModel[0m


.. parsed-literal::

    [2m2026-12-09 18:31:28[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.pq, UnrecBlModel[0m


.. parsed-literal::

    [2m2026-12-09 18:31:28[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  compInd: inprogress_compInd.pq, UnrecBlModel[0m


.. code:: ipython3

    samples_w_bl = outputs["output"]
    component_ind = outputs["compInd"]

.. code:: ipython3

    fig, ax = plt.subplots(figsize=(6, 5), dpi=100)
    
    ax.scatter(
        data_truth["ra"],
        data_truth["dec"],
        s=10,
        facecolors="none",
        edgecolors="b",
        label="Original",
    )
    ax.scatter(samples_w_bl["ra"], samples_w_bl["dec"], s=5, c="r", label="w. Unrec-BL")
    
    ax.legend(loc=2, fontsize=12)
    ax.set_xlabel("Ra [Deg]", fontsize=14)
    ax.set_ylabel("Dec [Deg]", fontsize=14)
    
    plt.show()



.. image:: Blending_Degrader_files/Blending_Degrader_8_0.png


.. code:: ipython3

    b = "i"
    plt.hist(data_truth[b], bins=np.linspace(10, 30, 20), label="Original")
    plt.hist(samples_w_bl[b], bins=np.linspace(10, 30, 20), fill=False, label="w. Unrec-BL")
    
    plt.xlabel(rf"Magnitude ${b}$", fontsize=14)
    plt.legend(fontsize=12)
    plt.show()



.. image:: Blending_Degrader_files/Blending_Degrader_9_0.png


.. code:: ipython3

    plt.hist(data_truth["z_true"], bins=20, label="True Redshift")
    plt.hist(samples_w_bl["z_weighted"], bins=20, fill=False, label="Weighted Mean")
    
    plt.xlabel(rf"Rdshift", fontsize=14)
    plt.legend(fontsize=12)
    plt.show()



.. image:: Blending_Degrader_files/Blending_Degrader_10_0.png


Study one BL case
~~~~~~~~~~~~~~~~~

.. code:: ipython3

    ## find a source with more than 1 truth component
    
    group_size = 1
    while group_size == 1:
    
        rand_ind = np.random.randint(len(samples_w_bl))
        this_bl = samples_w_bl.iloc[rand_ind]
        group_id = this_bl["group_id"]
    
        mask = component_ind["group_id"] == group_id
        FoF_group = component_ind[mask]
        group_size = len(FoF_group)
    
    truth_comp = data_truth.iloc[FoF_group.index]
    
    print("Truth RA / Blended RA:")
    print(truth_comp["ra"].to_numpy(), "/", this_bl["ra"])
    print("")
    
    print("Truth DEC / Blended DEC:")
    print(truth_comp["dec"].to_numpy(), "/", this_bl["dec"])
    print("")
    
    for b in "ugrizy":
        print(f"Truth mag {b} / Blended mag {b}:")
        print(truth_comp[b].to_numpy(), "/", this_bl[b])
        print("")


.. parsed-literal::

    Truth RA / Blended RA:
    [1.62762059e-04 7.86733639e-05] / 0.00012071771166106748
    
    Truth DEC / Blended DEC:
    [0.00080256 0.00070654] / 0.0007545521510238728
    
    Truth mag u / Blended mag u:
    [26.77383721 27.22907823] / 26.225195600662204
    
    Truth mag g / Blended mag g:
    [24.91298582 20.66034736] / 20.638948916260524
    
    Truth mag r / Blended mag r:
    [28.58148195 33.76551103] / 28.572355834101174
    
    Truth mag i / Blended mag i:
    [26.9526118  28.07202349] / 26.621446785475282
    
    Truth mag z / Blended mag z:
    [23.07184888 24.82327255] / 22.874561186908167
    
    Truth mag y / Blended mag y:
    [26.9119094  23.52197851] / 23.475166641751578
    


.. code:: ipython3

    fig, ax = plt.subplots(figsize=(6, 5), dpi=100)
    
    ax.scatter(this_bl["ra"] * 3600, this_bl["dec"] * 3600, s=1e4, c="r")
    ax.scatter(
        truth_comp["ra"] * 3600,
        truth_comp["dec"] * 3600,
        s=1e4,
        facecolors="none",
        edgecolors="b",
    )
    
    ax.scatter([], [], s=1e2, facecolors="none", edgecolors="b", label="Truth Components")
    ax.scatter([], [], s=1e2, c="r", label="Merged Source")
    
    fig_size = 1  ## in arcsecs
    ax.set_xlim(this_bl["ra"] * 3600 - fig_size, this_bl["ra"] * 3600 + fig_size)
    ax.set_ylim(this_bl["dec"] * 3600 - fig_size, this_bl["dec"] * 3600 + fig_size)
    
    ax.legend(fontsize=12)
    ax.set_xlabel("Ra [arcsecs]", fontsize=14)
    ax.set_ylabel("Dec [arcsecs]", fontsize=14)
    
    plt.show()



.. image:: Blending_Degrader_files/Blending_Degrader_13_0.png

