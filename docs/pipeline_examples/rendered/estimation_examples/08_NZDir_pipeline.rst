NZDir as a Pipeline
===================

**Author:** Sam Schmidt

**Last successfully run:** April 26, 2023

.. code:: ipython3

    import os
    import rail
    import qp
    import tables_io
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    %matplotlib inline
    from rail.estimation.algos.nz_dir import NZDirInformer, NZDirSummarizer
    from rail.core.data import TableHandle, QPHandle
    from rail.core.stage import RailStage

For interactive pipeline creation to work, your data must be input as
DataHandles, so that it will pass along the appropriate tags to the
stages.

.. code:: ipython3

    # Load up the example healpix 9816 data and read in as DataHandles
    from rail.utils.path_utils import find_rail_file
    trainFile = find_rail_file('examples_data/testdata/test_dc2_training_9816.hdf5')
    testFile = find_rail_file('examples_data/testdata/test_dc2_validation_9816.hdf5')
    training_data = TableHandle("training_data", path=trainFile)
    test_data = TableHandle("test_data", path=testFile)

.. code:: ipython3

    inf_nz = NZDirInformer.make_stage(n_neigh=8, hdf5_groupname="photometry", model="nzdir_model.pkl")
    inf_nz.inform(training_data)
    nzd = NZDirSummarizer.make_stage(leafsize=20, zmin=0.0, zmax=3.0, nzbins=31, model="NZDir_model.pkl", hdf5_groupname='photometry',
                           output='NZDir_samples.hdf5', single_NZ='NZDir_NZ.hdf5')


.. parsed-literal::

    [2m2026-12-09 19:31:44[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  training_data: None, NZDirInformer[0m


.. parsed-literal::

    [2m2026-12-09 19:31:45[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: inprogress_nzdir_model.pkl, NZDirInformer[0m


.. code:: ipython3

    # I don't know why it is necessary to execute this estimate once before saving everything to a pipeline
    nzd_res = nzd.estimate(test_data)


.. parsed-literal::

    [2m2026-12-09 19:31:45[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  test_data: None, NZDirSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 19:31:45[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: NZDir_model.pkl, NZDirSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 19:31:45[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 10000[0m


.. parsed-literal::

    [2m2026-12-09 19:31:45[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  single_NZ: inprogress_NZDir_NZ.hdf5, NZDirSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 19:31:45[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_NZDir_samples.hdf5, NZDirSummarizer[0m


.. parsed-literal::

    [2m2026-12-09 19:31:45[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 10000 - 20000[0m


.. parsed-literal::

    [2m2026-12-09 19:31:45[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 20000 - 20449[0m


Creating a pipeline with 2 process

.. code:: ipython3

    import ceci
    pipe = ceci.Pipeline.interactive()
    stages = [inf_nz,nzd]
    for stage in stages:
        pipe.add_stage(stage)
    # pipe.stage_execution_config['NZDirSummarizer'].nprocess=2

.. code:: ipython3

    pipe.initialize(dict(training_data=trainFile, test_data=testFile) , dict(output_dir='.', log_dir='.', resume=False), None)




.. parsed-literal::

    (({'NZDirInformer': <Job NZDirInformer>,
       'NZDirSummarizer': <Job NZDirSummarizer>},
      [<rail.estimation.algos.nz_dir.NZDirInformer at 0x10467f8c0>,
       <rail.estimation.algos.nz_dir.NZDirSummarizer at 0x3099c8050>]),
     {'output_dir': '.', 'log_dir': '.', 'resume': False})



.. code:: ipython3

    pipe.save('nzdir.yml')

Once the pipeline is saved, we execute it

.. code:: ipython3

    pr = ceci.Pipeline.read('nzdir.yml')

.. code:: ipython3

    pr.run()


.. parsed-literal::

    
    Executing NZDirInformer
    Command is:
    OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1   python3 -m ceci rail.estimation.algos.nz_dir.NZDirInformer   --input=/Users/echarles/software/DESC/rail_base/src/rail/examples_data/testdata/test_dc2_training_9816.hdf5   --config=nzdir_config.yml   --model=./nzdir_model.pkl 
    Output writing to ./NZDirInformer.out
    


.. parsed-literal::

    Job NZDirInformer has completed successfully in 3.0 seconds


.. parsed-literal::

    
    Executing NZDirSummarizer
    Command is:
    OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1   python3 -m ceci rail.estimation.algos.nz_dir.NZDirSummarizer   --model=./nzdir_model.pkl   --input=/Users/echarles/software/DESC/rail_base/src/rail/examples_data/testdata/test_dc2_validation_9816.hdf5   --config=nzdir_config.yml   --output=./NZDir_samples.hdf5   --single_NZ=./NZDir_NZ.hdf5 
    Output writing to ./NZDirSummarizer.out
    


.. parsed-literal::

    Job NZDirSummarizer has completed successfully in 3.0 seconds




.. parsed-literal::

    0



Reading the output

.. code:: ipython3

    nzd_ens = qp.read('NZDir_samples.hdf5')
    nzdir_nz = qp.read("NZDir_NZ.hdf5")

.. code:: ipython3

    fig, axs = plt.subplots(figsize=(10,8))
    nzdir_nz[0].plot_native(axes=axs, fc = [0, 0, 1, 0.01])
    nzd_ens[1].plot_native(axes=axs, fc = [0, 1, 0, 0.01])
    nzd_ens[4].plot_native(axes=axs, fc = [1, 0, 0, 0.01])
    axs.set_xlim(0,3)
    axs.legend()




.. parsed-literal::

    <matplotlib.legend.Legend at 0x309a5acf0>




.. image:: 08_NZDir_pipeline_files/08_NZDir_pipeline_15_1.png


