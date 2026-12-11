PZFlow Informer and Estimator Demo
===================================

Author: Tianqing Zhang

**Note:** If you’re interested in running this in pipeline mode, see
`09_PZFlow.ipynb <https://github.com/LSSTDESC/rail/blob/main/pipeline_examples/estimation_examples/09_PZFlow.ipynb>`__
in the ``pipeline_examples/estimation_examples/`` folder.

.. code:: ipython3

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import qp
    import rail.interactive as ri
    import tables_io
    from rail.utils.path_utils import find_rail_file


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

    trainFile = find_rail_file("examples_data/testdata/test_dc2_training_9816.hdf5")
    testFile = find_rail_file("examples_data/testdata/test_dc2_validation_9816.hdf5")
    training_data = tables_io.read(trainFile)
    test_data = tables_io.read(testFile)

.. code:: ipython3

    pzflow_dict = dict(hdf5_groupname="photometry")

.. code:: ipython3

    # epoch = 200 gives a reasonable converged loss
    pzflow_model = ri.estimation.algos.pzflow_nf.pz_flow_informer(
        training_data=training_data, num_training_epochs=30, **pzflow_dict
    )


.. parsed-literal::

    [2m2026-12-09 18:44:30[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, PZFlowInformer[0m


.. parsed-literal::

    Training 50 epochs 
    Loss:


.. parsed-literal::

    (0) 27.9962


.. parsed-literal::

    (1) 8.6836


.. parsed-literal::

    (3) 4.1114


.. parsed-literal::

    (5) 2.4598


.. parsed-literal::

    (7) 1.7856


.. parsed-literal::

    (9) 1.1348


.. parsed-literal::

    (11) 0.6818


.. parsed-literal::

    (13) 0.2608


.. parsed-literal::

    (15) 0.0058


.. parsed-literal::

    (17) 0.1071


.. parsed-literal::

    (19) -0.2599


.. parsed-literal::

    (21) -0.4267


.. parsed-literal::

    (23) -0.1526


.. parsed-literal::

    (25) -0.5887


.. parsed-literal::

    (27) -0.2831


.. parsed-literal::

    (29) -0.6126


.. parsed-literal::

    (31) -0.7584


.. parsed-literal::

    (33) -0.4143


.. parsed-literal::

    (35) -0.3518


.. parsed-literal::

    (37) -0.5246


.. parsed-literal::

    (39) -0.7507


.. parsed-literal::

    (41) -0.9009


.. parsed-literal::

    (43) -0.7285


.. parsed-literal::

    (45) -0.8269


.. parsed-literal::

    (47) -0.7774


.. parsed-literal::

    (49) -0.6709


.. parsed-literal::

    (50) -0.9906
    [2m2026-12-09 18:44:52[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: inprogress_model.pkl, PZFlowInformer[0m


.. code:: ipython3

    pzflow_dict = dict(hdf5_groupname="photometry")
    
    pzflow_estimator = ri.estimation.algos.pzflow_nf.pz_flow_estimator(
        input_data=test_data, model=pzflow_model["model"], **pzflow_dict, chunk_size=20000
    )


.. parsed-literal::

    [2m2026-12-09 18:44:52[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, PZFlowEstimator[0m


.. parsed-literal::

    [2m2026-12-09 18:44:52[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: <pzflow.flow.Flow object at 0x38ead4ad0>, PZFlowEstimator[0m


.. parsed-literal::

    [2m2026-12-09 18:44:52[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 20,449[0m


.. parsed-literal::

    [2m2026-12-09 19:06:04[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, PZFlowEstimator[0m


.. parsed-literal::

    /Users/echarles/miniconda3/envs/rail/lib/python3.14/site-packages/qp/parameterizations/interp/interp.py:187: UserWarning: The distributions at indices = [ 6919 17601] have an integral of 0.
      warnings.warn(
    /Users/echarles/miniconda3/envs/rail/lib/python3.14/site-packages/qp/parameterizations/interp/interp.py:207: RuntimeWarning: invalid value encountered in divide
      new_yvals = (self._yvals.T / self._ycumul[:, -1]).T
    /Users/echarles/miniconda3/envs/rail/lib/python3.14/site-packages/qp/parameterizations/interp/interp.py:208: RuntimeWarning: invalid value encountered in divide
      self._ycumul = (self._ycumul.T / self._ycumul[:, -1]).T
    /Users/echarles/miniconda3/envs/rail/lib/python3.14/site-packages/qp/parameterizations/interp/interp.py:140: RuntimeWarning: There are non-finite values in the yvals for the following distributions: (array([ 6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,  6919,
            6919,  6919,  6919,  6919, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601,
           17601, 17601, 17601, 17601, 17601, 17601, 17601, 17601]), array([  0,   1,   2,   3,   4,   5,   6,   7,   8,   9,  10,  11,  12,
            13,  14,  15,  16,  17,  18,  19,  20,  21,  22,  23,  24,  25,
            26,  27,  28,  29,  30,  31,  32,  33,  34,  35,  36,  37,  38,
            39,  40,  41,  42,  43,  44,  45,  46,  47,  48,  49,  50,  51,
            52,  53,  54,  55,  56,  57,  58,  59,  60,  61,  62,  63,  64,
            65,  66,  67,  68,  69,  70,  71,  72,  73,  74,  75,  76,  77,
            78,  79,  80,  81,  82,  83,  84,  85,  86,  87,  88,  89,  90,
            91,  92,  93,  94,  95,  96,  97,  98,  99, 100, 101, 102, 103,
           104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116,
           117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129,
           130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142,
           143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155,
           156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168,
           169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181,
           182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194,
           195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207,
           208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220,
           221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233,
           234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246,
           247, 248, 249, 250, 251, 252, 253, 254, 255, 256, 257, 258, 259,
           260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 272,
           273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285,
           286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297, 298,
           299, 300,   0,   1,   2,   3,   4,   5,   6,   7,   8,   9,  10,
            11,  12,  13,  14,  15,  16,  17,  18,  19,  20,  21,  22,  23,
            24,  25,  26,  27,  28,  29,  30,  31,  32,  33,  34,  35,  36,
            37,  38,  39,  40,  41,  42,  43,  44,  45,  46,  47,  48,  49,
            50,  51,  52,  53,  54,  55,  56,  57,  58,  59,  60,  61,  62,
            63,  64,  65,  66,  67,  68,  69,  70,  71,  72,  73,  74,  75,
            76,  77,  78,  79,  80,  81,  82,  83,  84,  85,  86,  87,  88,
            89,  90,  91,  92,  93,  94,  95,  96,  97,  98,  99, 100, 101,
           102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114,
           115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127,
           128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140,
           141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153,
           154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166,
           167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179,
           180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192,
           193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205,
           206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218,
           219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231,
           232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244,
           245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255, 256, 257,
           258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270,
           271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283,
           284, 285, 286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296,
           297, 298, 299, 300]))
      warnings.warn(


.. code:: ipython3

    mode = pzflow_estimator["output"].ancil["zmode"]
    truth = np.array(test_data["photometry"]["redshift"])

.. code:: ipython3

    # visualize the prediction.
    plt.figure(figsize=(8, 8))
    plt.scatter(truth, mode, s=0.5)
    plt.xlabel("True Redshift")
    plt.ylabel("Mode of Estimated Redshift")




.. parsed-literal::

    Text(0, 0.5, 'Mode of Estimated Redshift')




.. image:: PZFlow_files/PZFlow_7_1.png


