GPz Estimation Example
======================

**Author:** Sam Schmidt

**Last Run Successfully:** Feb 9, 2026

**Note:** If you’re interested in running this in pipeline mode, see
`06_GPz.ipynb <https://github.com/LSSTDESC/rail/blob/main/pipeline_examples/estimation_examples/06_GPz.ipynb>`__
in the ``pipeline_examples/estimation_examples/`` folder.

A quick demo of running GPz on the typical test data. You should have
installed rail_gpz_v1 (we highly recommend that you do this from within
a custom conda environment so that all dependencies for package versions
are met), either by cloning and installing from github, or with:

::

   pip install pz-rail-gpz-v1

As RAIL is a namespace package, installing rail_gpz_v1 will make
``GPzInformer`` and ``GPzEstimator`` available, and they can be imported
via:

::

   from rail.estimation.algos.gpz import GPzInformer, GPzEstimator

Let’s start with all of our necessary imports:

.. code:: ipython3

    import matplotlib.pyplot as plt
    import rail.interactive as ri
    import tables_io
    
    # find_rail_file is a convenience function that finds a file in the RAIL ecosystem   We have several example data files that are copied with RAIL that we can use for our example run, let's grab those files, one for training/validation, and the other for testing:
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

Now, we need to set up the stage that will run GPz. We begin by defining
a dictionary with the config options for the algorithm. There are
sensible defaults set, we will override several of these as an example
of how to do this. Config parameters not set in the dictionary will
automatically be set to their default values.

.. code:: ipython3

    gpz_train_dict = dict(
        n_basis=60,
        trainfrac=0.8,
        csl_method="normal",
        max_iter=150,
        hdf5_groupname="photometry",
    )

We are now ready to run the stage to create the model. We will use the
training data from ``test_dc2_training_9816.hdf5``, which contains
10,225 galaxies drawn from healpix 9816 from the cosmoDC2_v1.1.4
dataset, to train the model. Note that we read this data in called
``train_data`` in the DataStore. Note that we set ``trainfrac`` to 0.8,
so 80% of the data will be used in the “main” training, but 20% will be
reserved by ``GPzInformer`` to determine a SIGMA parameter. We set
``max_iter`` to 150, so we will see 150 steps where the stage tries to
maximize the likelihood. We run the stage as follows:

.. code:: ipython3

    model = ri.estimation.algos.gpz.gpz_informer(
        training_data=training_data, **gpz_train_dict
    )["model"]


.. parsed-literal::

    [2m2026-12-09 18:43:56[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, GPzInformer[0m


.. parsed-literal::

    [2m2026-12-09 18:43:56[0m [[32m[1minfo     [0m] [1mngal: 10225                   [0m


.. parsed-literal::

    [2m2026-12-09 18:43:56[0m [[32m[1minfo     [0m] [1mtraining model...             [0m


.. parsed-literal::

    /Users/echarles/software/DESC/rail_gpz_v1/src/rail/estimation/algos/_gpz_util.py:247: OptimizeWarning: Unknown solver options: disp
      result = minimize(


.. parsed-literal::

    Iter	 logML/n 		 Train RMSE		 Train RMSE/n		 Valid RMSE		 Valid MLL		 Time    
       1	-3.4762960e-01	 3.2142879e-01	-3.3742658e-01	 3.1836219e-01	[-3.3181406e-01]	 3.2679987e-01
       2	-2.7711905e-01	 3.1133612e-01	-2.5298594e-01	 3.0828463e-01	[-2.4389035e-01]	 1.7166305e-01


.. parsed-literal::

       3	-2.2999257e-01	 2.8851104e-01	-1.8498950e-01	 2.8657298e-01	[-1.7823222e-01]	 1.6990209e-01
       4	-1.8803358e-01	 2.6451704e-01	-1.4486648e-01	 2.6636314e-01	[-1.5720496e-01]	 8.5731745e-02
       5	-9.4422868e-02	 2.5526775e-01	-6.1800529e-02	 2.5891664e-01	[-7.9710492e-02]	 8.5064888e-02


.. parsed-literal::

       6	-6.5584822e-02	 2.5066084e-01	-3.6157067e-02	 2.5493000e-01	[-5.1591868e-02]	 8.8632822e-02
       7	-4.8604497e-02	 2.4792826e-01	-2.4587786e-02	 2.5167032e-01	[-3.9078014e-02]	 8.9242935e-02
       8	-3.5679371e-02	 2.4574899e-01	-1.5388755e-02	 2.4942679e-01	[-3.0237453e-02]	 8.9791059e-02


.. parsed-literal::

       9	-2.3168613e-02	 2.4341596e-01	-5.3105575e-03	 2.4756724e-01	[-2.2090002e-02]	 8.7071896e-02
      10	-1.5944618e-02	 2.4193443e-01	-2.2769240e-04	 2.4597309e-01	[-1.9037539e-02]	 9.3118191e-02
      11	-8.5631402e-03	 2.4075818e-01	 6.6343678e-03	 2.4466356e-01	[-9.4953159e-03]	 8.6752892e-02


.. parsed-literal::

      12	-6.2397234e-03	 2.4033134e-01	 8.7814756e-03	 2.4404645e-01	[-6.8165076e-03]	 9.2627048e-02
      13	-4.8525907e-04	 2.3917370e-01	 1.4649189e-02	 2.4243115e-01	[ 8.7883550e-04]	 9.7495079e-02


.. parsed-literal::

      14	 9.7170155e-02	 2.2626314e-01	 1.1739773e-01	 2.3020827e-01	[ 9.9768262e-02]	 1.8737888e-01
      15	 1.2511878e-01	 2.2462553e-01	 1.5143475e-01	 2.3130736e-01	[ 1.3636338e-01]	 9.1581106e-02
      16	 2.4248914e-01	 2.1636404e-01	 2.7252260e-01	 2.2036629e-01	[ 2.5354561e-01]	 9.4563961e-02


.. parsed-literal::

      17	 2.9990482e-01	 2.1139331e-01	 3.3553172e-01	 2.1840249e-01	[ 2.7754230e-01]	 9.4749928e-02
      18	 3.6331247e-01	 2.0659000e-01	 3.9803619e-01	 2.1366943e-01	[ 3.5350443e-01]	 9.5702171e-02
      19	 3.9681444e-01	 2.0364823e-01	 4.3156146e-01	 2.1070177e-01	[ 3.9082004e-01]	 8.9923143e-02


.. parsed-literal::

      20	 4.6936816e-01	 1.9820585e-01	 5.0468978e-01	 2.0496491e-01	[ 4.6490363e-01]	 9.3173027e-02
      21	 6.1090038e-01	 1.9354864e-01	 6.5094143e-01	 1.9891733e-01	[ 5.9581595e-01]	 9.1888905e-02
      22	 6.4667006e-01	 1.9410896e-01	 6.8923147e-01	 1.9874419e-01	[ 6.3981535e-01]	 8.5150242e-02


.. parsed-literal::

      23	 6.8279413e-01	 1.8846744e-01	 7.2210001e-01	 1.9358920e-01	[ 6.7770480e-01]	 9.2822075e-02
      24	 7.0783396e-01	 1.8936568e-01	 7.4742303e-01	 1.9507215e-01	[ 6.9398014e-01]	 9.4427109e-02
      25	 7.4587320e-01	 1.8863195e-01	 7.8596218e-01	 1.9517122e-01	[ 7.2971602e-01]	 9.9477053e-02


.. parsed-literal::

      26	 7.8467329e-01	 1.8647489e-01	 8.2595431e-01	 1.9419099e-01	[ 7.6748700e-01]	 9.1609716e-02
      27	 8.1954960e-01	 1.8495116e-01	 8.6107769e-01	 1.9184103e-01	[ 8.0641342e-01]	 9.6481085e-02
      28	 8.4345667e-01	 1.8161809e-01	 8.8476897e-01	 1.8868246e-01	[ 8.2946552e-01]	 9.0480804e-02


.. parsed-literal::

      29	 8.7225711e-01	 1.8048482e-01	 9.1388731e-01	 1.8751479e-01	[ 8.5777912e-01]	 9.7926140e-02
      30	 9.0907742e-01	 1.7695101e-01	 9.5253077e-01	 1.8400414e-01	[ 8.8175786e-01]	 9.0933084e-02
      31	 9.3024614e-01	 1.7436755e-01	 9.7505761e-01	 1.8063599e-01	[ 9.0549090e-01]	 9.2880726e-02


.. parsed-literal::

      32	 9.5099619e-01	 1.7065565e-01	 9.9564478e-01	 1.7766715e-01	[ 9.2125809e-01]	 9.5103979e-02
      33	 9.7143681e-01	 1.6595813e-01	 1.0167411e+00	 1.7320691e-01	[ 9.3175048e-01]	 9.3909025e-02
      34	 9.9218029e-01	 1.6442213e-01	 1.0376432e+00	 1.7181605e-01	[ 9.5374279e-01]	 9.3798876e-02


.. parsed-literal::

      35	 1.0140172e+00	 1.6200198e-01	 1.0606142e+00	 1.6856788e-01	[ 9.8383436e-01]	 9.3844175e-02
      36	 1.0300938e+00	 1.6020342e-01	 1.0770637e+00	 1.6564256e-01	[ 1.0039950e+00]	 9.0574980e-02
      37	 1.0444660e+00	 1.5837382e-01	 1.0918805e+00	 1.6348844e-01	[ 1.0184419e+00]	 8.6788177e-02


.. parsed-literal::

      38	 1.0627297e+00	 1.5540051e-01	 1.1111838e+00	 1.6079332e-01	[ 1.0323853e+00]	 9.5110178e-02
      39	 1.0778844e+00	 1.5300929e-01	 1.1269130e+00	 1.5914129e-01	[ 1.0428850e+00]	 9.2031240e-02
      40	 1.0893630e+00	 1.5147301e-01	 1.1386111e+00	 1.5793791e-01	[ 1.0505418e+00]	 8.9325905e-02


.. parsed-literal::

      41	 1.1028763e+00	 1.5022877e-01	 1.1527338e+00	 1.5723101e-01	[ 1.0534819e+00]	 9.4047070e-02
      42	 1.1094747e+00	 1.4992304e-01	 1.1595070e+00	 1.5608835e-01	[ 1.0582889e+00]	 9.7102165e-02
      43	 1.1158252e+00	 1.4918027e-01	 1.1655637e+00	 1.5565721e-01	[ 1.0640966e+00]	 9.2809916e-02


.. parsed-literal::

      44	 1.1242008e+00	 1.4815113e-01	 1.1739076e+00	 1.5491097e-01	[ 1.0673145e+00]	 9.7579002e-02
      45	 1.1307367e+00	 1.4716355e-01	 1.1804635e+00	 1.5406315e-01	[ 1.0722883e+00]	 9.7278833e-02
      46	 1.1471479e+00	 1.4433288e-01	 1.1974531e+00	 1.5169496e-01	[ 1.0843882e+00]	 9.1782808e-02


.. parsed-literal::

      47	 1.1528193e+00	 1.4322338e-01	 1.2035088e+00	 1.5125069e-01	[ 1.0869512e+00]	 9.8794937e-02
      48	 1.1630153e+00	 1.4275717e-01	 1.2132744e+00	 1.5058644e-01	[ 1.1004364e+00]	 9.8184824e-02
      49	 1.1706993e+00	 1.4224766e-01	 1.2210376e+00	 1.5004082e-01	[ 1.1066135e+00]	 9.4806910e-02


.. parsed-literal::

      50	 1.1805333e+00	 1.4143200e-01	 1.2310835e+00	 1.4934651e-01	[ 1.1130354e+00]	 9.9747896e-02
      51	 1.1921035e+00	 1.4052186e-01	 1.2430682e+00	 1.4851870e-01	[ 1.1197810e+00]	 9.4700098e-02
      52	 1.2028820e+00	 1.4002408e-01	 1.2542861e+00	 1.4852728e-01	[ 1.1213671e+00]	 9.4444752e-02


.. parsed-literal::

      53	 1.2110480e+00	 1.3931020e-01	 1.2624877e+00	 1.4821566e-01	[ 1.1266103e+00]	 9.8353148e-02
      54	 1.2189668e+00	 1.3888048e-01	 1.2705900e+00	 1.4830928e-01	[ 1.1303594e+00]	 9.9795103e-02
      55	 1.2297243e+00	 1.3842687e-01	 1.2815852e+00	 1.4826710e-01	[ 1.1383104e+00]	 9.8406076e-02


.. parsed-literal::

      56	 1.2349694e+00	 1.3809874e-01	 1.2872047e+00	 1.4857382e-01	[ 1.1391875e+00]	 9.4959974e-02
      57	 1.2439878e+00	 1.3760386e-01	 1.2960762e+00	 1.4780604e-01	[ 1.1509661e+00]	 9.2931986e-02
      58	 1.2488798e+00	 1.3711564e-01	 1.3009044e+00	 1.4700392e-01	[ 1.1584115e+00]	 9.0985060e-02


.. parsed-literal::

      59	 1.2562008e+00	 1.3629039e-01	 1.3083931e+00	 1.4588686e-01	[ 1.1660989e+00]	 9.4427109e-02
      60	 1.2658712e+00	 1.3565196e-01	 1.3181602e+00	 1.4469469e-01	[ 1.1811036e+00]	 9.5360041e-02
      61	 1.2759562e+00	 1.3431896e-01	 1.3285362e+00	 1.4365851e-01	[ 1.1876496e+00]	 9.9153280e-02


.. parsed-literal::

      62	 1.2835572e+00	 1.3389762e-01	 1.3361760e+00	 1.4337990e-01	[ 1.1904200e+00]	 9.3039751e-02
      63	 1.2936146e+00	 1.3343439e-01	 1.3468331e+00	 1.4333026e-01	  1.1885052e+00 	 9.8922253e-02
      64	 1.3001290e+00	 1.3364564e-01	 1.3534505e+00	 1.4310629e-01	[ 1.1919976e+00]	 9.7239733e-02


.. parsed-literal::

      65	 1.3076857e+00	 1.3318127e-01	 1.3610222e+00	 1.4274452e-01	[ 1.2015790e+00]	 9.8592997e-02
      66	 1.3154921e+00	 1.3285267e-01	 1.3689254e+00	 1.4225333e-01	[ 1.2124609e+00]	 1.0166717e-01
      67	 1.3204668e+00	 1.3251551e-01	 1.3740290e+00	 1.4182944e-01	[ 1.2166912e+00]	 8.9583874e-02


.. parsed-literal::

      68	 1.3294440e+00	 1.3211489e-01	 1.3834501e+00	 1.4104575e-01	[ 1.2246651e+00]	 9.8334074e-02
      69	 1.3335093e+00	 1.3192626e-01	 1.3877002e+00	 1.4079553e-01	[ 1.2313362e+00]	 9.8016024e-02
      70	 1.3390042e+00	 1.3169821e-01	 1.3930001e+00	 1.4058117e-01	[ 1.2378639e+00]	 9.4810009e-02


.. parsed-literal::

      71	 1.3440399e+00	 1.3152739e-01	 1.3979684e+00	 1.4035338e-01	[ 1.2454932e+00]	 9.4035864e-02
      72	 1.3480271e+00	 1.3122749e-01	 1.4019372e+00	 1.4009112e-01	[ 1.2509876e+00]	 9.6279144e-02
      73	 1.3547092e+00	 1.3018255e-01	 1.4089435e+00	 1.3941119e-01	[ 1.2573983e+00]	 9.7786188e-02


.. parsed-literal::

      74	 1.3604677e+00	 1.2954066e-01	 1.4147304e+00	 1.3919374e-01	[ 1.2612553e+00]	 9.0360880e-02
      75	 1.3650687e+00	 1.2944668e-01	 1.4192414e+00	 1.3905005e-01	[ 1.2670732e+00]	 9.5939636e-02
      76	 1.3700683e+00	 1.2916407e-01	 1.4244025e+00	 1.3890301e-01	[ 1.2692898e+00]	 9.6876144e-02


.. parsed-literal::

      77	 1.3758074e+00	 1.2875979e-01	 1.4303296e+00	 1.3888002e-01	[ 1.2709558e+00]	 9.7311020e-02
      78	 1.3808766e+00	 1.2856476e-01	 1.4357223e+00	 1.3891889e-01	  1.2687053e+00 	 9.2551947e-02
      79	 1.3863498e+00	 1.2807969e-01	 1.4410054e+00	 1.3875952e-01	[ 1.2723559e+00]	 9.4276190e-02


.. parsed-literal::

      80	 1.3905556e+00	 1.2767751e-01	 1.4451463e+00	 1.3857313e-01	[ 1.2729688e+00]	 9.7121000e-02
      81	 1.3960536e+00	 1.2721693e-01	 1.4508474e+00	 1.3849825e-01	  1.2672620e+00 	 9.3829870e-02
      82	 1.3994324e+00	 1.2602702e-01	 1.4548635e+00	 1.3802879e-01	  1.2485616e+00 	 9.3549252e-02


.. parsed-literal::

      83	 1.4067763e+00	 1.2606806e-01	 1.4620302e+00	 1.3798820e-01	  1.2557699e+00 	 9.3708038e-02
      84	 1.4097293e+00	 1.2604760e-01	 1.4649273e+00	 1.3801811e-01	  1.2596855e+00 	 9.1749907e-02
      85	 1.4149952e+00	 1.2565357e-01	 1.4702387e+00	 1.3786805e-01	  1.2592125e+00 	 9.8248959e-02


.. parsed-literal::

      86	 1.4166442e+00	 1.2570232e-01	 1.4720181e+00	 1.3785480e-01	  1.2505061e+00 	 9.2518091e-02
      87	 1.4222088e+00	 1.2524474e-01	 1.4773759e+00	 1.3743840e-01	  1.2572516e+00 	 9.5346928e-02
      88	 1.4244205e+00	 1.2494439e-01	 1.4796591e+00	 1.3713849e-01	  1.2527859e+00 	 9.4959259e-02


.. parsed-literal::

      89	 1.4271963e+00	 1.2474980e-01	 1.4824973e+00	 1.3682500e-01	  1.2494799e+00 	 9.3716145e-02
      90	 1.4315649e+00	 1.2452225e-01	 1.4869832e+00	 1.3642719e-01	  1.2420132e+00 	 9.7669840e-02
      91	 1.4356785e+00	 1.2436020e-01	 1.4912693e+00	 1.3622737e-01	  1.2357083e+00 	 9.4881773e-02


.. parsed-literal::

      92	 1.4392360e+00	 1.2429193e-01	 1.4948782e+00	 1.3610672e-01	  1.2367431e+00 	 1.0141897e-01
      93	 1.4426020e+00	 1.2415641e-01	 1.4982216e+00	 1.3588833e-01	  1.2395325e+00 	 9.3044996e-02
      94	 1.4452330e+00	 1.2378909e-01	 1.5009731e+00	 1.3542852e-01	  1.2349928e+00 	 1.0049987e-01


.. parsed-literal::

      95	 1.4478999e+00	 1.2372399e-01	 1.5035529e+00	 1.3522923e-01	  1.2394383e+00 	 9.5501184e-02
      96	 1.4498314e+00	 1.2363119e-01	 1.5054945e+00	 1.3507005e-01	  1.2392445e+00 	 9.6026897e-02
      97	 1.4529785e+00	 1.2350969e-01	 1.5087310e+00	 1.3496968e-01	  1.2338652e+00 	 9.7826004e-02


.. parsed-literal::

      98	 1.4560544e+00	 1.2325561e-01	 1.5120406e+00	 1.3472697e-01	  1.2184181e+00 	 9.5282078e-02
      99	 1.4601931e+00	 1.2315006e-01	 1.5161470e+00	 1.3475172e-01	  1.2144619e+00 	 9.5616102e-02
     100	 1.4625952e+00	 1.2310565e-01	 1.5185234e+00	 1.3479664e-01	  1.2136389e+00 	 9.2005968e-02


.. parsed-literal::

     101	 1.4651864e+00	 1.2303210e-01	 1.5211530e+00	 1.3477574e-01	  1.2117883e+00 	 9.8113060e-02
     102	 1.4693975e+00	 1.2301770e-01	 1.5253801e+00	 1.3466502e-01	  1.2133255e+00 	 9.2395067e-02
     103	 1.4729753e+00	 1.2282797e-01	 1.5290403e+00	 1.3451447e-01	  1.2120811e+00 	 9.5125914e-02


.. parsed-literal::

     104	 1.4755593e+00	 1.2273067e-01	 1.5315762e+00	 1.3431929e-01	  1.2167503e+00 	 9.3053102e-02
     105	 1.4785902e+00	 1.2265350e-01	 1.5346046e+00	 1.3415112e-01	  1.2189257e+00 	 9.2437983e-02
     106	 1.4793490e+00	 1.2232543e-01	 1.5355789e+00	 1.3409376e-01	  1.2103877e+00 	 9.2444181e-02


.. parsed-literal::

     107	 1.4821132e+00	 1.2240497e-01	 1.5382277e+00	 1.3413409e-01	  1.2147616e+00 	 9.4266176e-02
     108	 1.4835906e+00	 1.2239366e-01	 1.5397132e+00	 1.3420929e-01	  1.2135034e+00 	 9.9435091e-02
     109	 1.4851097e+00	 1.2230343e-01	 1.5412966e+00	 1.3425076e-01	  1.2111584e+00 	 9.7300053e-02


.. parsed-literal::

     110	 1.4878451e+00	 1.2209748e-01	 1.5441258e+00	 1.3418291e-01	  1.2108876e+00 	 9.4192982e-02
     111	 1.4896553e+00	 1.2194636e-01	 1.5461226e+00	 1.3392480e-01	  1.2048424e+00 	 1.9658232e-01


.. parsed-literal::

     112	 1.4928594e+00	 1.2172536e-01	 1.5494352e+00	 1.3379452e-01	  1.2066742e+00 	 9.5595837e-02
     113	 1.4951019e+00	 1.2157950e-01	 1.5517479e+00	 1.3365233e-01	  1.2055424e+00 	 9.6490860e-02
     114	 1.4981293e+00	 1.2150063e-01	 1.5549238e+00	 1.3352794e-01	  1.2020336e+00 	 9.5744133e-02


.. parsed-literal::

     115	 1.5003580e+00	 1.2134175e-01	 1.5571830e+00	 1.3349353e-01	  1.1932303e+00 	 9.5281839e-02
     116	 1.5023959e+00	 1.2137030e-01	 1.5591262e+00	 1.3353244e-01	  1.1939685e+00 	 1.0081291e-01
     117	 1.5046389e+00	 1.2135606e-01	 1.5612715e+00	 1.3372344e-01	  1.1933724e+00 	 9.6329927e-02


.. parsed-literal::

     118	 1.5066195e+00	 1.2121398e-01	 1.5631988e+00	 1.3376734e-01	  1.1921961e+00 	 9.7168207e-02
     119	 1.5087264e+00	 1.2112878e-01	 1.5652532e+00	 1.3391001e-01	  1.1944645e+00 	 9.5256090e-02
     120	 1.5104534e+00	 1.2089602e-01	 1.5670202e+00	 1.3406268e-01	  1.1886629e+00 	 9.2550993e-02


.. parsed-literal::

     121	 1.5119183e+00	 1.2085317e-01	 1.5685316e+00	 1.3401418e-01	  1.1901143e+00 	 9.5901966e-02
     122	 1.5137500e+00	 1.2081208e-01	 1.5704453e+00	 1.3400657e-01	  1.1889475e+00 	 9.4391108e-02
     123	 1.5157225e+00	 1.2080951e-01	 1.5725301e+00	 1.3413370e-01	  1.1810743e+00 	 9.6185923e-02


.. parsed-literal::

     124	 1.5176996e+00	 1.2083638e-01	 1.5745500e+00	 1.3419732e-01	  1.1766782e+00 	 9.4478846e-02
     125	 1.5191090e+00	 1.2082314e-01	 1.5759246e+00	 1.3427092e-01	  1.1718765e+00 	 9.7519159e-02
     126	 1.5206558e+00	 1.2093297e-01	 1.5774959e+00	 1.3440086e-01	  1.1576392e+00 	 9.3613625e-02


.. parsed-literal::

     127	 1.5223818e+00	 1.2089510e-01	 1.5791886e+00	 1.3445247e-01	  1.1559081e+00 	 9.2792034e-02
     128	 1.5234229e+00	 1.2086813e-01	 1.5802555e+00	 1.3447205e-01	  1.1545531e+00 	 8.7055206e-02
     129	 1.5251758e+00	 1.2084700e-01	 1.5821156e+00	 1.3455816e-01	  1.1476916e+00 	 9.4126940e-02


.. parsed-literal::

     130	 1.5271846e+00	 1.2081007e-01	 1.5842829e+00	 1.3465261e-01	  1.1353075e+00 	 9.4917774e-02
     131	 1.5279245e+00	 1.2099026e-01	 1.5855020e+00	 1.3494851e-01	  1.1043401e+00 	 9.8795891e-02
     132	 1.5310161e+00	 1.2076949e-01	 1.5885080e+00	 1.3480422e-01	  1.0992839e+00 	 9.3265772e-02


.. parsed-literal::

     133	 1.5319083e+00	 1.2078959e-01	 1.5892900e+00	 1.3474216e-01	  1.1048468e+00 	 9.4877005e-02
     134	 1.5329734e+00	 1.2079128e-01	 1.5903319e+00	 1.3468267e-01	  1.1042861e+00 	 9.0919256e-02
     135	 1.5353272e+00	 1.2075694e-01	 1.5927068e+00	 1.3456224e-01	  1.1052183e+00 	 9.9418163e-02


.. parsed-literal::

     136	 1.5359344e+00	 1.2082583e-01	 1.5934173e+00	 1.3450401e-01	  1.0962620e+00 	 9.4704151e-02
     137	 1.5384080e+00	 1.2070409e-01	 1.5957841e+00	 1.3446544e-01	  1.1063482e+00 	 9.6126080e-02
     138	 1.5393786e+00	 1.2061379e-01	 1.5967604e+00	 1.3445583e-01	  1.1071402e+00 	 8.8132143e-02


.. parsed-literal::

     139	 1.5408949e+00	 1.2049918e-01	 1.5983223e+00	 1.3445821e-01	  1.1068462e+00 	 9.1531992e-02
     140	 1.5419312e+00	 1.2040978e-01	 1.5994433e+00	 1.3438616e-01	  1.1007827e+00 	 1.0122681e-01
     141	 1.5432295e+00	 1.2037079e-01	 1.6006874e+00	 1.3439229e-01	  1.1018909e+00 	 9.1532707e-02


.. parsed-literal::

     142	 1.5440101e+00	 1.2037103e-01	 1.6014690e+00	 1.3436538e-01	  1.1010554e+00 	 9.4745874e-02
     143	 1.5450121e+00	 1.2037490e-01	 1.6024959e+00	 1.3436421e-01	  1.0992861e+00 	 8.8326931e-02
     144	 1.5464485e+00	 1.2036257e-01	 1.6040382e+00	 1.3439594e-01	  1.0864280e+00 	 1.0011220e-01


.. parsed-literal::

     145	 1.5480516e+00	 1.2037693e-01	 1.6056513e+00	 1.3445287e-01	  1.0887670e+00 	 8.8518143e-02
     146	 1.5491853e+00	 1.2037164e-01	 1.6067521e+00	 1.3448255e-01	  1.0897676e+00 	 9.5055103e-02
     147	 1.5512685e+00	 1.2032891e-01	 1.6087879e+00	 1.3457641e-01	  1.0874318e+00 	 9.1689110e-02


.. parsed-literal::

     148	 1.5524178e+00	 1.2038710e-01	 1.6099431e+00	 1.3465860e-01	  1.0864432e+00 	 9.5110893e-02
     149	 1.5536510e+00	 1.2035771e-01	 1.6111347e+00	 1.3465218e-01	  1.0861738e+00 	 9.2668295e-02
     150	 1.5554239e+00	 1.2026943e-01	 1.6129072e+00	 1.3460281e-01	  1.0863461e+00 	 9.9720955e-02


.. parsed-literal::

    [2m2026-12-09 18:44:11[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: inprogress_model.pkl, GPzInformer[0m


This should have taken about 30 seconds on a typical desktop computer,
and you should now see a file called ``GPz_model.pkl`` in the directory.
This model file is used by the ``GPzEstimator`` stage to determine our
redshift PDFs for the test set of galaxies. Let’s set up that stage,
again defining a dictionary of variables for the config params:

.. code:: ipython3

    gpz_test_dict = dict(hdf5_groupname="photometry", model=model)

Let’s run the stage and compute photo-z’s for our test set:

.. code:: ipython3

    results = ri.estimation.algos.gpz.gpz_estimator(input_data=test_data, **gpz_test_dict)


.. parsed-literal::

    [2m2026-12-09 18:44:11[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, GPzEstimator[0m


.. parsed-literal::

    [2m2026-12-09 18:44:11[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: <rail.estimation.algos._gpz_util.GP object at 0x38aa482f0>, GPzEstimator[0m


.. parsed-literal::

    [2m2026-12-09 18:44:11[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 20,449[0m


.. parsed-literal::

    [2m2026-12-09 18:44:11[0m [[32m[1minfo     [0m] [1mProcess 0 estimating GPz PZ PDF for rows 0 - 20,449[0m


.. parsed-literal::

    [2m2026-12-09 18:44:11[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output: inprogress_output.hdf5, GPzEstimator[0m


This should be very fast, under a second for our 20,449 galaxies in the
test set. Now, let’s plot a scatter plot of the point estimates, as well
as a few example PDFs. We can get access to the ``qp`` ensemble that was
written via the DataStore via ``results()``

.. code:: ipython3

    ens = results["output"]

.. code:: ipython3

    expdfids = [2, 180, 13517, 18032]
    fig, axs = plt.subplots(4, 1, figsize=(12, 10))
    for i, xx in enumerate(expdfids):
        axs[i].set_xlim(0, 3)
        ens[xx].plot_native(axes=axs[i])
    axs[3].set_xlabel("redshift", fontsize=15)




.. parsed-literal::

    Text(0.5, 0, 'redshift')




.. image:: GPz_files/GPz_13_1.png


GPzEstimator parameterizes each PDF as a single Gaussian, here we see a
few examples of Gaussians of different widths. Now let’s grab the mode
of each PDF (stored as ancil data in the ensemble) and compare to the
true redshifts from the test_data file:

.. code:: ipython3

    truez = test_data["photometry"]["redshift"]
    zmode = ens.ancil["zmode"].flatten()

.. code:: ipython3

    plt.figure(figsize=(12, 12))
    plt.scatter(truez, zmode, s=3)
    plt.plot([0, 3], [0, 3], "k--")
    plt.xlabel("redshift", fontsize=12)
    plt.ylabel("z mode", fontsize=12)




.. parsed-literal::

    Text(0, 0.5, 'z mode')




.. image:: GPz_files/GPz_16_1.png

