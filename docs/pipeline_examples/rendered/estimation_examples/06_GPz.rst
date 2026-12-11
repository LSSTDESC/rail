GPz Estimation Example
======================

**Author:** Sam Schmidt

**Last Run Successfully:** September 26, 2023

**Note:** If you’re planning to run this in a notebook, you may want to
use interactive mode instead. See
`GPz.ipynb <https://github.com/LSSTDESC/rail/blob/main/interactive_examples/estimation_examples/GPz.ipynb>`__
in the ``interactive_examples/estimation_examples/`` folder for a
version of this notebook in interactive mode.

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

    import os
    import matplotlib.pyplot as plt
    import numpy as np
    import rail
    import tables_io
    import qp
    from rail.core.data import TableHandle
    from rail.core.stage import RailStage
    from rail.estimation.algos.gpz import GPzInformer, GPzEstimator

.. code:: ipython3

    # find_rail_file is a convenience function that finds a file in the RAIL ecosystem   We have several example data files that are copied with RAIL that we can use for our example run, let's grab those files, one for training/validation, and the other for testing:
    from rail.utils.path_utils import find_rail_file
    trainFile = find_rail_file('examples_data/testdata/test_dc2_training_9816.hdf5')
    testFile = find_rail_file('examples_data/testdata/test_dc2_validation_9816.hdf5')
    training_data = tables_io.read(trainFile)
    test_data = tables_io.read(testFile)

Now, we need to set up the stage that will run GPz. We begin by defining
a dictionary with the config options for the algorithm. There are
sensible defaults set, we will override several of these as an example
of how to do this. Config parameters not set in the dictionary will
automatically be set to their default values.

.. code:: ipython3

    gpz_train_dict = dict(n_basis=60, trainfrac=0.8, csl_method="normal", max_iter=150, hdf5_groupname="photometry") 

Let’s set up the training stage. We need to provide a name for the stage
for ceci, as well as a name for the model file that will be written by
the stage. We also include the arguments in the dictionary we wrote
above as additional arguments:

.. code:: ipython3

    # set up the stage to run our GPZ_training
    pz_train = GPzInformer.make_stage(name="GPz_Train", model="GPz_model.pkl", **gpz_train_dict)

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

    %%time
    pz_train.inform(training_data)


.. parsed-literal::

    [2m2026-12-09 19:27:42[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, GPz_Train[0m


.. parsed-literal::

    [2m2026-12-09 19:27:42[0m [[32m[1minfo     [0m] [1mngal: 10225                   [0m


.. parsed-literal::

    [2m2026-12-09 19:27:42[0m [[32m[1minfo     [0m] [1mtraining model...             [0m


.. parsed-literal::

    /Users/echarles/software/DESC/rail_gpz_v1/src/rail/estimation/algos/_gpz_util.py:247: OptimizeWarning: Unknown solver options: disp
      result = minimize(


.. parsed-literal::

    Iter	 logML/n 		 Train RMSE		 Train RMSE/n		 Valid RMSE		 Valid MLL		 Time    
       1	-3.4718535e-01	 3.2145817e-01	-3.3692764e-01	 3.1811758e-01	[-3.3062545e-01]	 3.3757901e-01
       2	-2.7755598e-01	 3.1153520e-01	-2.5378235e-01	 3.0831278e-01	[-2.4433426e-01]	 1.7692685e-01


.. parsed-literal::

       3	-2.3278867e-01	 2.8999339e-01	-1.8980522e-01	 2.8828356e-01	[-1.8097742e-01]	 1.6605115e-01
       4	-1.9520178e-01	 2.6759094e-01	-1.5353942e-01	 2.6311151e-01	[-1.2612036e-01]	 8.8224173e-02
       5	-1.0922065e-01	 2.5933754e-01	-7.6839978e-02	 2.5102369e-01	[-3.9038254e-02]	 8.5189819e-02


.. parsed-literal::

       6	-7.8342544e-02	 2.5397387e-01	-4.9776426e-02	 2.4482083e-01	[-1.7304340e-02]	 8.2725048e-02
       7	-6.1295981e-02	 2.5134237e-01	-3.8396248e-02	 2.4171819e-01	[-1.6365905e-03]	 8.7481022e-02
       8	-4.9018607e-02	 2.4919243e-01	-2.9474207e-02	 2.3956678e-01	[ 8.3030391e-03]	 8.5637093e-02


.. parsed-literal::

       9	-3.7246714e-02	 2.4695831e-01	-1.9998468e-02	 2.3753021e-01	[ 1.7531763e-02]	 8.7596893e-02
      10	-2.8057042e-02	 2.4528569e-01	-1.2560171e-02	 2.3541811e-01	[ 2.7566022e-02]	 8.8666201e-02
      11	-2.3612252e-02	 2.4457119e-01	-8.9289532e-03	 2.3409588e-01	[ 3.2712772e-02]	 9.1650009e-02


.. parsed-literal::

      12	-2.1087589e-02	 2.4399391e-01	-6.5017760e-03	 2.3326796e-01	[ 3.6117888e-02]	 8.9627266e-02
      13	-1.6143877e-02	 2.4299339e-01	-1.4347815e-03	 2.3162838e-01	[ 4.4338249e-02]	 8.9050770e-02


.. parsed-literal::

      14	 2.6379099e-02	 2.3554267e-01	 4.2655464e-02	 2.2286873e-01	[ 8.7759147e-02]	 1.7224312e-01
      15	 6.8509431e-02	 2.2769731e-01	 8.7498788e-02	 2.1230692e-01	[ 1.2609310e-01]	 1.7771196e-01


.. parsed-literal::

      16	 1.4672788e-01	 2.2420664e-01	 1.7000761e-01	 2.1021599e-01	[ 2.0890620e-01]	 9.1191053e-02
      17	 2.4379761e-01	 2.2131727e-01	 2.7562408e-01	 2.0561867e-01	[ 3.4056400e-01]	 8.8363647e-02
      18	 2.9793996e-01	 2.1442515e-01	 3.3027511e-01	 2.0096654e-01	[ 3.9324431e-01]	 9.2602015e-02


.. parsed-literal::

      19	 3.4408474e-01	 2.1016580e-01	 3.7687667e-01	 1.9593131e-01	[ 4.3634155e-01]	 8.7951183e-02
      20	 3.9233063e-01	 2.0678020e-01	 4.2588817e-01	 1.9264642e-01	[ 4.8279294e-01]	 8.7021112e-02
      21	 5.0669187e-01	 2.0229261e-01	 5.4270083e-01	 1.9025332e-01	[ 5.8945941e-01]	 8.8132858e-02


.. parsed-literal::

      22	 5.8000072e-01	 2.0172383e-01	 6.2244265e-01	 1.8933260e-01	[ 6.4088719e-01]	 8.8551760e-02
      23	 6.2981356e-01	 1.9804456e-01	 6.7094529e-01	 1.8620915e-01	[ 6.6863073e-01]	 9.3025923e-02
      24	 6.6309215e-01	 1.9424016e-01	 7.0366206e-01	 1.8073290e-01	[ 7.1268152e-01]	 8.9081764e-02


.. parsed-literal::

      25	 6.8916032e-01	 1.9583838e-01	 7.2709886e-01	 1.7962669e-01	[ 7.6384917e-01]	 8.6396217e-02
      26	 7.1781861e-01	 1.9561305e-01	 7.5481589e-01	 1.7857546e-01	[ 7.9977791e-01]	 9.0035200e-02
      27	 7.5462695e-01	 1.9237018e-01	 7.9368273e-01	 1.7600233e-01	[ 8.1129354e-01]	 9.1547012e-02


.. parsed-literal::

      28	 7.8349476e-01	 1.9227788e-01	 8.2376463e-01	 1.7481749e-01	[ 8.4276861e-01]	 8.9649200e-02
      29	 8.0848581e-01	 1.9165569e-01	 8.4810516e-01	 1.7459480e-01	[ 8.6511425e-01]	 9.4306946e-02
      30	 8.3815409e-01	 1.8719060e-01	 8.7857249e-01	 1.7106036e-01	[ 8.8742094e-01]	 8.9508057e-02


.. parsed-literal::

      31	 8.6814973e-01	 1.8526662e-01	 9.1075529e-01	 1.6964494e-01	[ 9.3030230e-01]	 8.8769913e-02
      32	 8.8956745e-01	 1.8308236e-01	 9.3320271e-01	 1.6678791e-01	[ 9.3976418e-01]	 9.1406107e-02
      33	 9.0957734e-01	 1.8164921e-01	 9.5266167e-01	 1.6588520e-01	[ 9.5802573e-01]	 8.8732243e-02


.. parsed-literal::

      34	 9.2747941e-01	 1.8073006e-01	 9.7140114e-01	 1.6472711e-01	[ 9.8172013e-01]	 9.1534138e-02
      35	 9.4669704e-01	 1.8065661e-01	 9.9198201e-01	 1.6444198e-01	[ 9.9845346e-01]	 9.2656851e-02
      36	 9.6357886e-01	 1.8068249e-01	 1.0092987e+00	 1.6448987e-01	[ 1.0046084e+00]	 9.3112946e-02


.. parsed-literal::

      37	 9.8025635e-01	 1.7999627e-01	 1.0263211e+00	 1.6419181e-01	[ 1.0213261e+00]	 9.1995239e-02
      38	 9.9636040e-01	 1.7914743e-01	 1.0432498e+00	 1.6388349e-01	[ 1.0392931e+00]	 9.0548038e-02
      39	 1.0080553e+00	 1.7829018e-01	 1.0554543e+00	 1.6414035e-01	[ 1.0532045e+00]	 9.3430996e-02


.. parsed-literal::

      40	 1.0195758e+00	 1.7719653e-01	 1.0671567e+00	 1.6336160e-01	[ 1.0661352e+00]	 9.1892004e-02
      41	 1.0333071e+00	 1.7459142e-01	 1.0819446e+00	 1.6167666e-01	[ 1.0754007e+00]	 8.8969946e-02
      42	 1.0444124e+00	 1.7429446e-01	 1.0933652e+00	 1.6222575e-01	[ 1.0873241e+00]	 8.9753628e-02


.. parsed-literal::

      43	 1.0533419e+00	 1.7200348e-01	 1.1026145e+00	 1.6063017e-01	[ 1.0973003e+00]	 8.8512182e-02
      44	 1.0607607e+00	 1.7093606e-01	 1.1097777e+00	 1.5939296e-01	[ 1.1012715e+00]	 8.7582350e-02
      45	 1.0726739e+00	 1.6926482e-01	 1.1218438e+00	 1.5751817e-01	[ 1.1132719e+00]	 9.2997074e-02


.. parsed-literal::

      46	 1.0795257e+00	 1.6736183e-01	 1.1288679e+00	 1.5628040e-01	[ 1.1178735e+00]	 8.4820271e-02
      47	 1.0881733e+00	 1.6646623e-01	 1.1373750e+00	 1.5568680e-01	[ 1.1270751e+00]	 8.9771032e-02
      48	 1.0942035e+00	 1.6548079e-01	 1.1436604e+00	 1.5507947e-01	[ 1.1298618e+00]	 8.4201097e-02


.. parsed-literal::

      49	 1.1044251e+00	 1.6427443e-01	 1.1543860e+00	 1.5428321e-01	[ 1.1346095e+00]	 8.9614153e-02
      50	 1.1135677e+00	 1.6338387e-01	 1.1647141e+00	 1.5462359e-01	[ 1.1374652e+00]	 9.0574980e-02
      51	 1.1228662e+00	 1.6247856e-01	 1.1738935e+00	 1.5327844e-01	[ 1.1498683e+00]	 8.7389946e-02


.. parsed-literal::

      52	 1.1280539e+00	 1.6231206e-01	 1.1788785e+00	 1.5308458e-01	[ 1.1575866e+00]	 9.2757940e-02
      53	 1.1370080e+00	 1.6197069e-01	 1.1878397e+00	 1.5247395e-01	[ 1.1693049e+00]	 8.7134123e-02
      54	 1.1435944e+00	 1.6114249e-01	 1.1945739e+00	 1.5167283e-01	[ 1.1803614e+00]	 9.0198994e-02


.. parsed-literal::

      55	 1.1502506e+00	 1.5982727e-01	 1.2015064e+00	 1.5018129e-01	[ 1.1857376e+00]	 8.7393999e-02
      56	 1.1562986e+00	 1.5881844e-01	 1.2075862e+00	 1.4893816e-01	[ 1.1919815e+00]	 8.8196039e-02
      57	 1.1645640e+00	 1.5700280e-01	 1.2160609e+00	 1.4688507e-01	[ 1.2009135e+00]	 9.1861010e-02


.. parsed-literal::

      58	 1.1708637e+00	 1.5624823e-01	 1.2226893e+00	 1.4607329e-01	[ 1.2054249e+00]	 9.0563059e-02
      59	 1.1769215e+00	 1.5564073e-01	 1.2286048e+00	 1.4542052e-01	[ 1.2111248e+00]	 9.1682911e-02
      60	 1.1878861e+00	 1.5431505e-01	 1.2397624e+00	 1.4420576e-01	[ 1.2216571e+00]	 8.9488983e-02


.. parsed-literal::

      61	 1.1948900e+00	 1.5310685e-01	 1.2468490e+00	 1.4359055e-01	[ 1.2240590e+00]	 8.9134932e-02
      62	 1.2018932e+00	 1.5197844e-01	 1.2539951e+00	 1.4279929e-01	[ 1.2304874e+00]	 9.1166973e-02
      63	 1.2111541e+00	 1.5022612e-01	 1.2636924e+00	 1.4164979e-01	[ 1.2382114e+00]	 8.5463047e-02


.. parsed-literal::

      64	 1.2161059e+00	 1.4938387e-01	 1.2691890e+00	 1.4124295e-01	[ 1.2399238e+00]	 8.7252855e-02
      65	 1.2223467e+00	 1.4891709e-01	 1.2754296e+00	 1.4090078e-01	[ 1.2456234e+00]	 9.2236757e-02
      66	 1.2271760e+00	 1.4856516e-01	 1.2803365e+00	 1.4052215e-01	[ 1.2482353e+00]	 9.0796709e-02


.. parsed-literal::

      67	 1.2337193e+00	 1.4829322e-01	 1.2870597e+00	 1.4011532e-01	[ 1.2516131e+00]	 8.7148905e-02
      68	 1.2395230e+00	 1.4822701e-01	 1.2932910e+00	 1.3973723e-01	  1.2486162e+00 	 9.0408087e-02
      69	 1.2463292e+00	 1.4815710e-01	 1.3000871e+00	 1.3984051e-01	[ 1.2539393e+00]	 8.9963675e-02


.. parsed-literal::

      70	 1.2505505e+00	 1.4791276e-01	 1.3041248e+00	 1.3966764e-01	[ 1.2575660e+00]	 9.1686964e-02
      71	 1.2557876e+00	 1.4734011e-01	 1.3095489e+00	 1.3928982e-01	[ 1.2585825e+00]	 9.1362953e-02
      72	 1.2632783e+00	 1.4650078e-01	 1.3173489e+00	 1.3884237e-01	[ 1.2595168e+00]	 9.0013981e-02


.. parsed-literal::

      73	 1.2672545e+00	 1.4624173e-01	 1.3215944e+00	 1.3889715e-01	  1.2580743e+00 	 8.8336229e-02
      74	 1.2712137e+00	 1.4617173e-01	 1.3253919e+00	 1.3875405e-01	[ 1.2651818e+00]	 9.2628956e-02
      75	 1.2751556e+00	 1.4604491e-01	 1.3293795e+00	 1.3870361e-01	[ 1.2704598e+00]	 9.0870142e-02


.. parsed-literal::

      76	 1.2792047e+00	 1.4596117e-01	 1.3334981e+00	 1.3872456e-01	[ 1.2759821e+00]	 9.2355013e-02
      77	 1.2826650e+00	 1.4557853e-01	 1.3373974e+00	 1.3849712e-01	[ 1.2792097e+00]	 8.9747906e-02
      78	 1.2884544e+00	 1.4564612e-01	 1.3430679e+00	 1.3853296e-01	[ 1.2848120e+00]	 9.0219975e-02


.. parsed-literal::

      79	 1.2917012e+00	 1.4554869e-01	 1.3463014e+00	 1.3831195e-01	[ 1.2877635e+00]	 9.5228910e-02
      80	 1.2964175e+00	 1.4532445e-01	 1.3511648e+00	 1.3787933e-01	[ 1.2911462e+00]	 8.3947659e-02
      81	 1.3015421e+00	 1.4486528e-01	 1.3566981e+00	 1.3714643e-01	[ 1.2967407e+00]	 8.7368965e-02


.. parsed-literal::

      82	 1.3067667e+00	 1.4451786e-01	 1.3621837e+00	 1.3681460e-01	  1.2966335e+00 	 8.7898016e-02
      83	 1.3103617e+00	 1.4421569e-01	 1.3657417e+00	 1.3648005e-01	[ 1.2982126e+00]	 9.0538979e-02
      84	 1.3160724e+00	 1.4392127e-01	 1.3717038e+00	 1.3632741e-01	  1.2934366e+00 	 9.2031956e-02


.. parsed-literal::

      85	 1.3207086e+00	 1.4353211e-01	 1.3763676e+00	 1.3608047e-01	  1.2896600e+00 	 9.0395927e-02
      86	 1.3252002e+00	 1.4348146e-01	 1.3808666e+00	 1.3612118e-01	  1.2906492e+00 	 9.3552113e-02
      87	 1.3296610e+00	 1.4348845e-01	 1.3854067e+00	 1.3622310e-01	  1.2904356e+00 	 9.2365980e-02


.. parsed-literal::

      88	 1.3331278e+00	 1.4332221e-01	 1.3888080e+00	 1.3596208e-01	  1.2954922e+00 	 9.7397089e-02
      89	 1.3369408e+00	 1.4316555e-01	 1.3926438e+00	 1.3582499e-01	  1.2978544e+00 	 9.3543053e-02
      90	 1.3408912e+00	 1.4294633e-01	 1.3967154e+00	 1.3570285e-01	[ 1.3010345e+00]	 9.4254971e-02


.. parsed-literal::

      91	 1.3444569e+00	 1.4246525e-01	 1.4003178e+00	 1.3534514e-01	[ 1.3045191e+00]	 9.5940113e-02
      92	 1.3483395e+00	 1.4215752e-01	 1.4041510e+00	 1.3509733e-01	[ 1.3096443e+00]	 9.3247890e-02
      93	 1.3528310e+00	 1.4156453e-01	 1.4086600e+00	 1.3455472e-01	[ 1.3140596e+00]	 9.3922853e-02


.. parsed-literal::

      94	 1.3564172e+00	 1.4123520e-01	 1.4122848e+00	 1.3418978e-01	[ 1.3159107e+00]	 9.1971874e-02
      95	 1.3604399e+00	 1.4069319e-01	 1.4164007e+00	 1.3365480e-01	[ 1.3195203e+00]	 9.2473030e-02
      96	 1.3636709e+00	 1.4056229e-01	 1.4196916e+00	 1.3354714e-01	  1.3195010e+00 	 9.4871044e-02


.. parsed-literal::

      97	 1.3674865e+00	 1.4044372e-01	 1.4237112e+00	 1.3353469e-01	[ 1.3198608e+00]	 9.1830015e-02
      98	 1.3709849e+00	 1.4028614e-01	 1.4273981e+00	 1.3345424e-01	  1.3154746e+00 	 9.4493866e-02
      99	 1.3745125e+00	 1.4001568e-01	 1.4310177e+00	 1.3325554e-01	  1.3148134e+00 	 9.1318130e-02


.. parsed-literal::

     100	 1.3782519e+00	 1.3972214e-01	 1.4348064e+00	 1.3298817e-01	  1.3129929e+00 	 9.5651865e-02
     101	 1.3814535e+00	 1.3947531e-01	 1.4381464e+00	 1.3265032e-01	  1.3159674e+00 	 9.4161987e-02
     102	 1.3854773e+00	 1.3928477e-01	 1.4422083e+00	 1.3239916e-01	  1.3158949e+00 	 9.2276812e-02


.. parsed-literal::

     103	 1.3899144e+00	 1.3908186e-01	 1.4467656e+00	 1.3218086e-01	  1.3149020e+00 	 9.4506025e-02
     104	 1.3928561e+00	 1.3883673e-01	 1.4498611e+00	 1.3197108e-01	  1.3116335e+00 	 9.6050978e-02
     105	 1.3962797e+00	 1.3861404e-01	 1.4533049e+00	 1.3186059e-01	  1.3126290e+00 	 9.3665123e-02


.. parsed-literal::

     106	 1.4003483e+00	 1.3818394e-01	 1.4574899e+00	 1.3163224e-01	  1.3107421e+00 	 9.2211246e-02
     107	 1.4026398e+00	 1.3797357e-01	 1.4598459e+00	 1.3148036e-01	  1.3085939e+00 	 9.0199232e-02
     108	 1.4058064e+00	 1.3775385e-01	 1.4629133e+00	 1.3127290e-01	  1.3130498e+00 	 8.8644981e-02


.. parsed-literal::

     109	 1.4081288e+00	 1.3760200e-01	 1.4652192e+00	 1.3106642e-01	  1.3157192e+00 	 9.3965054e-02
     110	 1.4110559e+00	 1.3731838e-01	 1.4681576e+00	 1.3071420e-01	[ 1.3203150e+00]	 9.0427876e-02
     111	 1.4135669e+00	 1.3707812e-01	 1.4707563e+00	 1.3039894e-01	[ 1.3278228e+00]	 9.3966961e-02


.. parsed-literal::

     112	 1.4177655e+00	 1.3655671e-01	 1.4749458e+00	 1.2988471e-01	[ 1.3333576e+00]	 9.5850229e-02
     113	 1.4200231e+00	 1.3636231e-01	 1.4771713e+00	 1.2971184e-01	[ 1.3359585e+00]	 9.6599102e-02
     114	 1.4230040e+00	 1.3610203e-01	 1.4801955e+00	 1.2947020e-01	[ 1.3382965e+00]	 8.8897228e-02


.. parsed-literal::

     115	 1.4270473e+00	 1.3590269e-01	 1.4843080e+00	 1.2915845e-01	  1.3366223e+00 	 8.8147163e-02
     116	 1.4299882e+00	 1.3580283e-01	 1.4873394e+00	 1.2888456e-01	[ 1.3391000e+00]	 1.8681479e-01


.. parsed-literal::

     117	 1.4328916e+00	 1.3576232e-01	 1.4902733e+00	 1.2875062e-01	  1.3341458e+00 	 9.0698957e-02
     118	 1.4349916e+00	 1.3570215e-01	 1.4923924e+00	 1.2863081e-01	  1.3339506e+00 	 9.4976902e-02
     119	 1.4374851e+00	 1.3566892e-01	 1.4949389e+00	 1.2857390e-01	  1.3333894e+00 	 9.0732813e-02


.. parsed-literal::

     120	 1.4402666e+00	 1.3525170e-01	 1.4979065e+00	 1.2813070e-01	  1.3372996e+00 	 8.8500977e-02
     121	 1.4425631e+00	 1.3532475e-01	 1.5002909e+00	 1.2819588e-01	[ 1.3393759e+00]	 9.3717098e-02
     122	 1.4442619e+00	 1.3517935e-01	 1.5020147e+00	 1.2805812e-01	[ 1.3414392e+00]	 9.1254950e-02


.. parsed-literal::

     123	 1.4465141e+00	 1.3496504e-01	 1.5043532e+00	 1.2783191e-01	  1.3410699e+00 	 9.2342138e-02
     124	 1.4493745e+00	 1.3464436e-01	 1.5073686e+00	 1.2755221e-01	  1.3401489e+00 	 9.4058990e-02
     125	 1.4519448e+00	 1.3430091e-01	 1.5100894e+00	 1.2712523e-01	  1.3349233e+00 	 9.6148968e-02


.. parsed-literal::

     126	 1.4537279e+00	 1.3435294e-01	 1.5117645e+00	 1.2721890e-01	  1.3364226e+00 	 9.0681076e-02
     127	 1.4554254e+00	 1.3433322e-01	 1.5134280e+00	 1.2719946e-01	  1.3375583e+00 	 9.6752167e-02
     128	 1.4575073e+00	 1.3425476e-01	 1.5155764e+00	 1.2715101e-01	  1.3365128e+00 	 9.2650890e-02


.. parsed-literal::

     129	 1.4598845e+00	 1.3414017e-01	 1.5180707e+00	 1.2696452e-01	  1.3376948e+00 	 8.7472200e-02
     130	 1.4617555e+00	 1.3402920e-01	 1.5199869e+00	 1.2687710e-01	  1.3365194e+00 	 9.3992949e-02
     131	 1.4642704e+00	 1.3381328e-01	 1.5226170e+00	 1.2666624e-01	  1.3327755e+00 	 8.7324858e-02


.. parsed-literal::

     132	 1.4659019e+00	 1.3390468e-01	 1.5243716e+00	 1.2678566e-01	  1.3228763e+00 	 9.4475031e-02
     133	 1.4682412e+00	 1.3374928e-01	 1.5266630e+00	 1.2664156e-01	  1.3229792e+00 	 9.0647936e-02
     134	 1.4702396e+00	 1.3367075e-01	 1.5286340e+00	 1.2654383e-01	  1.3205440e+00 	 9.1261148e-02


.. parsed-literal::

     135	 1.4720952e+00	 1.3364157e-01	 1.5304613e+00	 1.2650757e-01	  1.3195772e+00 	 8.9580059e-02
     136	 1.4743030e+00	 1.3339072e-01	 1.5327997e+00	 1.2627657e-01	  1.3108413e+00 	 9.0560198e-02
     137	 1.4769131e+00	 1.3337618e-01	 1.5353886e+00	 1.2631261e-01	  1.3124405e+00 	 9.0763807e-02


.. parsed-literal::

     138	 1.4782692e+00	 1.3331500e-01	 1.5367241e+00	 1.2628905e-01	  1.3154179e+00 	 9.2812777e-02
     139	 1.4806377e+00	 1.3303912e-01	 1.5392628e+00	 1.2617223e-01	  1.3116687e+00 	 9.2625141e-02
     140	 1.4816063e+00	 1.3288726e-01	 1.5404216e+00	 1.2603605e-01	  1.3047494e+00 	 8.4552050e-02


.. parsed-literal::

     141	 1.4831673e+00	 1.3281206e-01	 1.5419063e+00	 1.2599648e-01	  1.3058593e+00 	 9.1299772e-02
     142	 1.4843527e+00	 1.3273723e-01	 1.5430942e+00	 1.2593616e-01	  1.3034279e+00 	 9.2205048e-02
     143	 1.4856295e+00	 1.3265955e-01	 1.5443948e+00	 1.2583942e-01	  1.3023233e+00 	 9.2644930e-02


.. parsed-literal::

     144	 1.4881504e+00	 1.3255091e-01	 1.5469709e+00	 1.2568582e-01	  1.3037570e+00 	 9.4369888e-02
     145	 1.4894571e+00	 1.3242815e-01	 1.5483589e+00	 1.2552895e-01	  1.3035378e+00 	 1.8864465e-01


.. parsed-literal::

     146	 1.4918193e+00	 1.3248874e-01	 1.5507580e+00	 1.2556351e-01	  1.3061906e+00 	 9.1579914e-02
     147	 1.4933778e+00	 1.3242756e-01	 1.5524083e+00	 1.2553354e-01	  1.3101045e+00 	 9.1967106e-02
     148	 1.4947392e+00	 1.3246746e-01	 1.5538070e+00	 1.2557606e-01	  1.3078467e+00 	 9.0445995e-02


.. parsed-literal::

     149	 1.4956853e+00	 1.3241769e-01	 1.5547636e+00	 1.2553663e-01	  1.3074074e+00 	 9.3831778e-02
     150	 1.4974385e+00	 1.3205823e-01	 1.5566541e+00	 1.2527991e-01	  1.2991327e+00 	 9.3581200e-02
    [2m2026-12-09 19:27:56[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model_GPz_Train: inprogress_GPz_model.pkl, GPz_Train[0m


.. parsed-literal::

    CPU times: user 17.9 s, sys: 6.53 s, total: 24.4 s
    Wall time: 14.5 s




.. parsed-literal::

    <rail.core.data.ModelHandle at 0x30821a510>



This should have taken about 30 seconds on a typical desktop computer,
and you should now see a file called ``GPz_model.pkl`` in the directory.
This model file is used by the ``GPzEstimator`` stage to determine our
redshift PDFs for the test set of galaxies. Let’s set up that stage,
again defining a dictionary of variables for the config params:

.. code:: ipython3

    gpz_test_dict = dict(hdf5_groupname="photometry", model="GPz_model.pkl")
    
    gpz_run = GPzEstimator.make_stage(name="gpz_run", **gpz_test_dict)

Let’s run the stage and compute photo-z’s for our test set:

.. code:: ipython3

    %%time
    results = gpz_run.estimate(test_data)


.. parsed-literal::

    [2m2026-12-09 19:27:56[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, gpz_run[0m


.. parsed-literal::

    [2m2026-12-09 19:27:56[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: GPz_model.pkl, gpz_run[0m


.. parsed-literal::

    [2m2026-12-09 19:27:56[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 20,449[0m


.. parsed-literal::

    [2m2026-12-09 19:27:56[0m [[32m[1minfo     [0m] [1mProcess 0 estimating GPz PZ PDF for rows 0 - 20,449[0m


.. parsed-literal::

    [2m2026-12-09 19:27:56[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_gpz_run: inprogress_output_gpz_run.hdf5, gpz_run[0m


.. parsed-literal::

    CPU times: user 184 ms, sys: 81.8 ms, total: 266 ms
    Wall time: 236 ms


This should be very fast, under a second for our 20,449 galaxies in the
test set. Now, let’s plot a scatter plot of the point estimates, as well
as a few example PDFs. We can get access to the ``qp`` ensemble that was
written via the DataStore via ``results()``

.. code:: ipython3

    ens = results()

.. code:: ipython3

    expdfids = [2, 180, 13517, 18032]
    fig, axs = plt.subplots(4, 1, figsize=(12,10))
    for i, xx in enumerate(expdfids):
        axs[i].set_xlim(0,3)
        ens[xx].plot_native(axes=axs[i])
    axs[3].set_xlabel("redshift", fontsize=15)




.. parsed-literal::

    Text(0.5, 0, 'redshift')




.. image:: 06_GPz_files/06_GPz_15_1.png


GPzEstimator parameterizes each PDF as a single Gaussian, here we see a
few examples of Gaussians of different widths. Now let’s grab the mode
of each PDF (stored as ancil data in the ensemble) and compare to the
true redshifts from the test_data file:

.. code:: ipython3

    truez = test_data['photometry']['redshift']
    zmode = ens.ancil['zmode'].flatten()

.. code:: ipython3

    plt.figure(figsize=(12,12))
    plt.scatter(truez, zmode, s=3)
    plt.plot([0,3],[0,3], 'k--')
    plt.xlabel("redshift", fontsize=12)
    plt.ylabel("z mode", fontsize=12)




.. parsed-literal::

    Text(0, 0.5, 'z mode')




.. image:: 06_GPz_files/06_GPz_18_1.png

