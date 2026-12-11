RAIL_Lephare example on LSST data
=================================

**Author:** Raphael Shirley, Edited by Tianqing Zhang

**Last successfully run:** Feb 9, 2026

**Note:** If you’re interested in running this in pipeline mode, see
`14_LePhare_LSST.ipynb <https://github.com/LSSTDESC/rail/blob/main/pipeline_examples/estimation_examples/14_LePhare_LSST.ipynb>`__
in the ``pipeline_examples/estimation_examples/`` folder.

This example notebook uses synthetic data produced by PZFlow in
combination with several predefined SED templates and filter definition
files.

.. code:: ipython3

    import os
    # macOS abort workaround: multiple packages (healpy, lephare, sklearn) each bundle
    # their own libomp.dylib; set this before any OMP-using import or macOS will SIGABRT.
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    
    import lephare as lp
    import matplotlib.pyplot as plt
    import numpy as np
    import tables_io
    from rail.utils.path_utils import find_rail_file
    
    from rail import interactive as ri


.. parsed-literal::

    LEPHAREDIR is being set to the default cache directory:
    /Users/echarles/Library/Caches/lephare/data
    More than 1Gb may be written there.
    LEPHAREWORK is being set to the default cache directory:
    /Users/echarles/Library/Caches/lephare/work
    Default work cache is already linked. 
    This is linked to the run directory:
    /Users/echarles/Library/Caches/lephare/runs/20250213T141910
    OMP_NUM_THREADS set to 9 (max available CPUs: 10)


.. parsed-literal::

    Install FSPS with the following commands:
    pip uninstall fsps
    git clone --recursive https://github.com/dfm/python-fsps.git
    cd python-fsps
    python -m pip install .
    export SPS_HOME=$(pwd)/src/fsps/libfsps
    


Here we load previously created synthetic data

.. code:: ipython3

    trainFile = find_rail_file("examples_data/testdata/output_table_conv_train.hdf5")
    testFile = find_rail_file("examples_data/testdata/output_table_conv_test.hdf5")
    traindata_io = tables_io.read(trainFile)
    testdata_io = tables_io.read(testFile)

Retrieve all the required filter and template files

One could add or take out bandpasses by editing the configuration file.

.. code:: ipython3

    lephare_config_file = find_rail_file("examples_data/estimation_data/data/lsst.para")
    lephare_config = lp.keymap_to_string_dict(lp.read_config(lephare_config_file))
    
    lp.data_retrieval.get_auxiliary_data(keymap=lephare_config)


.. parsed-literal::

    Number of keywords read in the config file: 86


.. parsed-literal::

    Registry file downloaded and saved as data_registry.txt.


.. parsed-literal::

    /Users/echarles/miniconda3/envs/rail/lib/python3.14/site-packages/lephare/data_retrieval.py:431: UserWarning: /Users/echarles/Library/Caches/lephare/data/sed/STAR/STAR_MOD_ALL.list is present locally and will not be overwritten.
      warnings.warn(
    /Users/echarles/miniconda3/envs/rail/lib/python3.14/site-packages/lephare/data_retrieval.py:431: UserWarning: /Users/echarles/Library/Caches/lephare/data/sed/GAL/COSMOS_SED/COSMOS_MOD.list is present locally and will not be overwritten.
      warnings.warn(
    /Users/echarles/miniconda3/envs/rail/lib/python3.14/site-packages/lephare/data_retrieval.py:431: UserWarning: /Users/echarles/Library/Caches/lephare/data/sed/QSO/SALVATO09/AGN_MOD.list is present locally and will not be overwritten.
      warnings.warn(


.. parsed-literal::

    Checking/downloading 418 files...
    418 completed.
    All files downloaded successfully and are non-empty.


We use the inform stage to create the library of SEDs with various
redshifts, extinction parameters, and reddening values. This typically
takes ~3-4 minutes.

.. code:: ipython3

    lephare_model = ri.estimation.algos.lephare.lephare_informer(
        training_data=traindata_io,
        name="lephare",
        nondetect_val=np.nan,
        hdf5_groupname="",
        # Use a sparse redshift grid to speed up the notebook
        zmin=0,
        zmax=3,
        nzbins=31,
        **{f"lephare.{k}": v for k, v in lephare_config.items()},
    )


.. parsed-literal::

    [2m2026-12-09 19:08:39[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, lephare[0m


.. parsed-literal::

    [2m2026-12-09 19:08:39[0m [[32m[1minfo     [0m] [1mrail_lephare is setting the Z_STEP config to 0.1,0.0,3.0 based on the informer params.[0m


.. parsed-literal::

    User defined LEPHAREDIR is set. Code runs depend on all required
    auxiliary data being present at /Users/echarles/Library/Caches/lephare/data.
    User defined LEPHAREWORK is set. All intermediate files will be written to:
     /Users/echarles/Library/Caches/lephare/runs/lephare
    OMP_NUM_THREADS set to 9 (max available CPUs: 10)
    # NAME                        IDENT      Lbda_mean Lbeff(Vega)       FWHM     AB-cor    TG-cor      VEGA M_sun(AB)   CALIB      Lb_eff    Fac_corr
    total_u.pb                    1             3717.2      3767.4       446.2    0.6034   -0.2606  -20.8561    6.2709       0      0.3703      1.0000
    total_g.pb                    2             4844.4      4746.1      1422.6   -0.0854   -0.2506  -20.7225    5.0868       0      0.4767      1.0000
    total_r.pb                    3             6249.0      6161.5      1383.1    0.1515    0.2644  -21.5241    4.6488       0      0.6194      1.0000
    total_i.pb                    4             7579.1      7517.1      1278.4    0.3729    0.5879  -22.1705    4.5353       0      0.7539      1.0000
    total_z.pb                    5             8691.7      8670.2      1046.8    0.5178    0.7624  -22.6171    4.5165       0      0.8669      1.0000
    total_y.pb                    6             9768.5      9732.3       898.0    0.5512    0.7770  -22.9043    4.5084       0      0.9744      1.0000


.. parsed-literal::

    #######################################
    # It s translating SEDs to binary library #
    # with the following options :           
    # Config file     : 
    # Library type     : STAR


.. parsed-literal::

    # STAR_SED    :/Users/echarles/Library/Caches/lephare/data/sed/STAR/STAR_MOD_ALL.list
    # STAR_LIB    :LSST_STAR_BIN
    # STAR_LIB doc:/Users/echarles/Library/Caches/lephare/runs/lephare/lib_bin/LSST_STAR_BIN.doc
    # STAR_FSCALE :0.0000
    #######################################
    Number of templates in the list 254
    Number of SED in the list (including different ages) 254
    WRONG NUMBER OF ARGUMENTS FOR OPTION MOD_EXTINC
    We have 2 instead of 8
    Use default value 0,0 for all filters 
    #######################################
    # It s computing the SYNTHETIC MAGNITUDES #
    # For Gal/QSO libraries with these OPTIONS #
    # with the following options :           
    # Config file     : 
    # Filter file     : filter_lsst
    # Magnitude type     : AB
    # COSMOLOGY   :70.0000,0.3000,0.7000
    # STAR_LIB_IN    :/Users/echarles/Library/Caches/lephare/runs/lephare/lib_bin/LSST_STAR_BIN(.doc & .bin)
    # STAR_LIB_OUT   :/Users/echarles/Library/Caches/lephare/runs/lephare/lib_mag/LSST_STAR_MAG(.doc & .bin)
    # LIB_ASCII   YES
    # MW_GALAMETZ   NO
    # EXT_MW_CURVE   CARDELLI
    # CREATION_DATE Wed Dec  9 19:08:40 2026
    #############################################
    #######################################
    # It s translating SEDs to binary library #
    # with the following options :           
    # Config file     : 
    # Library type     : GAL
    # GAL_SED    :/Users/echarles/Library/Caches/lephare/data/sed/GAL/COSMOS_SED/COSMOS_MOD.list
    # GAL_LIB    :LSST_GAL_BIN
    # GAL_LIB doc:/Users/echarles/Library/Caches/lephare/runs/lephare/lib_bin/LSST_GAL_BIN.doc
    # GAL_LIB phys:/Users/echarles/Library/Caches/lephare/runs/lephare/lib_bin/LSST_GAL_BIN.phys
    # SEL_AGE    :none
    # GAL_FSCALE :1.0000
    # AGE_RANGE   0.0000 15000000000.0000
    #######################################
    Number of templates in the list 31
    Number of SED in the list (including different ages) 31


.. parsed-literal::

    #######################################
    # It s computing the SYNTHETIC MAGNITUDES #
    # For Gal/QSO libraries with these OPTIONS #
    # with the following options :           
    # Config file     : 
    # Filter file     : filter_lsst
    # Magnitude type     : AB
    # GAL_LIB_IN    :/Users/echarles/Library/Caches/lephare/runs/lephare/lib_bin/LSST_GAL_BIN(.doc & .bin)
    # GAL_LIB_OUT   :/Users/echarles/Library/Caches/lephare/runs/lephare/lib_mag/LSST_GAL_MAG(.doc & .bin)
    # Z_STEP   :0.1000 0.0000 3.0000
    # COSMOLOGY   :70.0000,0.3000,0.7000
    # EXTINC_LAW   :SMC_prevot.dat SB_calzetti.dat SB_calzetti_bump1.dat SB_calzetti_bump2.dat 
    # MOD_EXTINC   :18 26 26 33 26 33 26 33 
    # EB_V   :0.0000 0.0500 0.1000 0.1500 0.2000 0.2500 0.3000 0.3500 0.4000 0.5000 
    # EM_LINES   EMP_UV
    # EM_DISPERSION   0.5000,0.7500,1.0000,1.5000,2.0000,
    # MW_GALAMETZ   NO
    # EXT_MW_CURVE   CARDELLI
    # LIB_ASCII   YES
    # CREATION_DATE Wed Dec  9 19:08:40 2026
    #############################################


.. parsed-literal::

    #######################################
    # It s translating SEDs to binary library #
    # with the following options :           
    # Config file     : 
    # Library type     : QSO
    # QSO_SED    :/Users/echarles/Library/Caches/lephare/data/sed/QSO/SALVATO09/AGN_MOD.list
    # QSO_LIB    :LSST_QSO_BIN
    # QSO_LIB doc:/Users/echarles/Library/Caches/lephare/runs/lephare/lib_bin/LSST_QSO_BIN.doc
    # QSO_FSCALE :1.0000
    #######################################
    Number of templates in the list 30
    Number of SED in the list (including different ages) 30
    #######################################
    # It s computing the SYNTHETIC MAGNITUDES #
    # For Gal/QSO libraries with these OPTIONS #
    # with the following options :           
    # Config file     : 
    # Filter file     : filter_lsst
    # Magnitude type     : AB
    # QSO_LIB_IN    :/Users/echarles/Library/Caches/lephare/runs/lephare/lib_bin/LSST_QSO_BIN(.doc & .bin)
    # QSO_LIB_OUT   :/Users/echarles/Library/Caches/lephare/runs/lephare/lib_mag/LSST_QSO_MAG(.doc & .bin)
    # Z_STEP   :0.1000 0.0000 3.0000
    # COSMOLOGY   :70.0000,0.3000,0.7000
    # EXTINC_LAW   :SB_calzetti.dat 
    # MOD_EXTINC   :0 1000 
    # EB_V   :0.0000 0.1000 0.2000 0.3000 
    # MW_GALAMETZ   NO
    # EXT_MW_CURVE   CARDELLI
    # LIB_ASCII   YES
    # CREATION_DATE Wed Dec  9 19:08:42 2026
    #############################################
    Using user columns from input table assuming they are in the standard MEME order.
    Processing 70 objects with 6 bands


.. parsed-literal::

    ####################################### 
    # PHOTOMETRIC REDSHIFT with OPTIONS   # 
    # Config file            : 
    # CAT_IN                 : bidon
    # CAT_OUT                : zphot.out
    # CAT_LINES              : 0 1000000000
    # PARA_OUT               : /Users/echarles/Library/Caches/lephare/data/examples/output.para
    # INP_TYPE               : M
    # CAT_FMT[0:MEME 1:MMEE] : 0
    # CAT_MAG                : AB
    # ZPHOTLIB               : LSST_STAR_MAG LSST_GAL_MAG LSST_QSO_MAG 
    # APPLY_MW_EXTINCTION    : NO
    # FIR_LIB                : 
    # FIR_LMIN               : 7.000000
    # FIR_CONT               : -1.000000
    # FIR_SCALE              : -1.000000
    # FIR_FREESCALE          : YES
    # FIR_SUBSTELLAR         : NO
    # ERR_SCALE              : 0.020000 0.020000 0.020000 0.020000 0.020000 0.020000 
    # ERR_FACTOR             : 1.500000 
    # GLB_CONTEXT            : 63
    # FORB_CONTEXT           : -1
    # DZ_WIN                 : 1.000000
    # MIN_THRES              : 0.020000
    # Z_FLAG_PAR             : nb_peak=2,height=0.43,peaOffsets from auto-adapt: 0.0,0.0,0.0,0.0,0.0,0.0
    


.. parsed-literal::

    [2m2026-12-09 19:08:42[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model_lephare: inprogress_model_lephare.pkl, lephare[0m
    k_dz=0.05,tail=0.23,n_window=2,peak_ratio=0.1,error=0.1,fwhm_level=0.5 (definition 2)
    # MAG_ABS                : -24.000000 -5.000000
    # MAG_ABS_AGN            : -30.000000 -10.000000
    # MAG_REF                : 3
    # NZ_PRIOR               : -1 -1
    # Z_INTERP               : YES
    # Z_METHOD               : BEST
    # MABS_METHOD            : 1
    # MABS_CONTEXT           : 63 
    # MABS_REF               : 1 
    # AUTO_ADAPT             : NO
    # ADAPT_BAND             : 5
    # ADAPT_LIM              : 1.500000 23.000000
    # ADAPT_ZBIN             : 0.010000 6.000000
    # ZFIX                   : NO
    # SPEC_OUT               : NO
    # CHI_OUT                : NO
    # PDZ_OUT                : test
    ####################################### 
    Reading input librairies ...
    Read lib 
    Number of keywords to be read in the doc: 15
    Number of keywords read at the command line (excluding -c config): 0
    Reading keywords from /Users/echarles/Library/Caches/lephare/runs/lephare/lib_mag/LSST_QSO_MAG.doc
    Number of keywords read in the config file: 18
    Keyword NUMBER_ROWS not provided 
    Keyword NUMBER_SED not provided 
    Keyword Z_FORM not provided 
    Reading library: /Users/echarles/Library/Caches/lephare/runs/lephare/lib_mag/LSST_QSO_MAG.bin
     Done with the library reading with 3720 SED read. 
    Number of keywords to be read in the doc: 15
    Number of keywords read at the command line (excluding -c config): 0
    Reading keywords from /Users/echarles/Library/Caches/lephare/runs/lephare/lib_mag/LSST_GAL_MAG.doc
    Number of keywords read in the config file: 18
    Keyword NUMBER_ROWS not provided 
    Keyword NUMBER_SED not provided 
    Keyword Z_FORM not provided 
    Reading library: /Users/echarles/Library/Caches/lephare/runs/lephare/lib_mag/LSST_GAL_MAG.bin
     Done with the library reading with 46190 SED read. 
    Number of keywords to be read in the doc: 15
    Number of keywords read at the command line (excluding -c config): 0
    Reading keywords from /Users/echarles/Library/Caches/lephare/runs/lephare/lib_mag/LSST_STAR_MAG.doc
    Number of keywords read in the config file: 18
    Keyword NUMBER_ROWS not provided 
    Keyword NUMBER_SED not provided 
    Keyword Z_FORM not provided 
    Reading library: /Users/echarles/Library/Caches/lephare/runs/lephare/lib_mag/LSST_STAR_MAG.bin
     Done with the library reading with 46444 SED read. 
    Read lib out 
    Done reading the FIR lib 
    # NAME                        IDENT      Lbda_mean Lbeff(Vega)       FWHM     AB-cor      VEGA   CALIB    Fac_corr
    total_u.pb                    1             3717.2      3767.4       446.2    0.6034  -20.8561       0      1.0000
    total_g.pb                    2             4844.4      4746.1      1422.6   -0.0854  -20.7225       0      1.0000
    total_r.pb                    3             6249.0      6161.5      1383.1    0.1515  -21.5241       0      1.0000
    total_i.pb                    4             7579.1      7517.1      1278.4    0.3729  -22.1705       0      1.0000
    total_z.pb                    5             8691.7      8670.2      1046.8    0.5178  -22.6171       0      1.0000
    total_y.pb                    6             9768.5      9732.3       898.0    0.5512  -22.9043       0      1.0000


Now we take the sythetic test data, and find the best fits from the
library. This results in a PDF, zmode, and zmean for each input test
data. Takes ~2 minutes to run on 1500 inputs.

.. code:: ipython3

    lephare_estimated = ri.estimation.algos.lephare.lephare_estimator(
        input_data=testdata_io,
        nondetect_val=np.nan,
        model=lephare_model["model"],
        hdf5_groupname="",
        aliases=dict(input="test_data", output="lephare_estim"),
    )


.. parsed-literal::

    [2m2026-12-09 19:08:42[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  test_data: None, LephareEstimator[0m


.. parsed-literal::

    [2m2026-12-09 19:08:42[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: {'lephare_version': '1.1.0', 'lephare_config': {'ADAPT_BAND': '5', 'ADAPT_CONTEXT': '-1', 'ADAPT_LIM': '1.5,23.0', 'ADAPT_MODBIN': '1,1000', 'ADAPT_ZBIN': '0.01,6', 'ADDITIONAL_MAG': 'none', 'ADD_DUSTEM': 'NO', 'ADD_EMLINES': '0,10000', 'AGE_RANGE': '0.,15.e9', 'AUTO_ADAPT': 'NO', 'CAT_FMT': 'MEME', 'CAT_IN': 'bidon', 'CAT_LINES': '0,1000000000', 'CAT_MAG': 'AB', 'CAT_OUT': 'zphot.out', 'CAT_TYPE': 'LONG', 'CHI2_OUT': 'NO', 'COSMOLOGY': '70,0.3,0.7', 'DZ_WIN': '1.0', 'EBV_RANGE': '0,9', 'EB_V': '0.,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.5', 'EM_DISPERSION': '0.5,0.75,1.,1.5,2.', 'EM_LINES': 'EMP_UV', 'ERR_FACTOR': '1.5', 'ERR_SCALE': '0.02,0.02,0.02,0.02,0.02,0.02', 'EXTERNALZ_FILE': 'NONE', 'EXTINC_LAW': 'SMC_prevot.dat,SB_calzetti.dat,SB_calzetti_bump1.dat,SB_calzetti_bump2.dat', 'FILTER_CALIB': '0,0,0,0,0,0', 'FILTER_FILE': 'filter_lsst', 'FILTER_LIST': 'lsst/total_u.pb,lsst/total_g.pb,lsst/total_r.pb,lsst/total_i.pb,lsst/total_z.pb,lsst/total_y.pb', 'FILTER_REP': '/Users/echarles/Library/Caches/lephare/data/filt', 'FIR_CONT': '-1', 'FIR_FREESCALE': 'YES', 'FIR_LIB': 'NONE', 'FIR_LMIN': '7.0', 'FIR_SCALE': '-1', 'FIR_SUBSTELLAR': 'NO', 'FORB_CONTEXT': '-1', 'GAL_FSCALE': '1.', 'GAL_LIB': 'LSST_GAL_BIN', 'GAL_LIB_IN': 'LSST_GAL_BIN', 'GAL_LIB_OUT': 'LSST_GAL_MAG', 'GAL_SED': 'sed/GAL/COSMOS_SED/COSMOS_MOD.list', 'GLB_CONTEXT': '63', 'INP_TYPE': 'M', 'LIB_ASCII': 'NO', 'LIMITS_MAPP_CUT': '90', 'LIMITS_MAPP_REF': '1', 'LIMITS_MAPP_SEL': '1', 'LIMITS_ZBIN': '0,99', 'MABS_CONTEXT': '63', 'MABS_FILT': '1,2,3,4', 'MABS_METHOD': '1', 'MABS_REF': '1', 'MABS_ZBIN': '0,0.5,2,4,6', 'MAGTYPE': 'AB', 'MAG_ABS': '-24,-5', 'MAG_ABS_QSO': '-30,-10', 'MAG_REF': '3', 'MIN_THRES': '0.02', 'MOD_EXTINC': '0,0', 'PARA_OUT': '/Users/echarles/Library/Caches/lephare/data/examples/output.para', 'PDZ_OUT': 'test', 'PDZ_TYPE': 'BAY_ZG', 'QSO_FSCALE': '1.', 'QSO_LIB': 'LSST_QSO_BIN', 'QSO_LIB_IN': 'LSST_QSO_BIN', 'QSO_LIB_OUT': 'LSST_QSO_MAG', 'QSO_SED': 'sed/QSO/SALVATO09/AGN_MOD.list', 'RF_COLORS': '32,4,4,13', 'RM_DISCREPANT_BD': '500', 'SPEC_OUT': 'NO', 'STAR_FSCALE': '3.432E-09', 'STAR_LIB': 'LSST_STAR_BIN', 'STAR_LIB_IN': 'LSST_STAR_BIN', 'STAR_LIB_OUT': 'LSST_STAR_MAG', 'STAR_SED': 'sed/STAR/STAR_MOD_ALL.list', 'TRANS_TYPE': '1', 'VERBOSE': 'NO', 'ZFIX': 'NO', 'ZGRID_TYPE': '0', 'ZPHOTLIB': 'LSST_STAR_MAG,LSST_GAL_MAG,LSST_QSO_MAG', 'Z_INTERP': 'YES', 'Z_METHOD': 'BEST', 'Z_RANGE': '0.,99.99', 'Z_STEP': '0.1,0.0,3.0'}, 'offsets': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'run_dir': '/Users/echarles/Library/Caches/lephare/runs/lephare', 'star_config': {'LIB_ASCII': 'YES'}, 'gal_config': {'LIB_ASCII': 'YES', 'MOD_EXTINC': '18,26,26,33,26,33,26,33', 'EXTINC_LAW': 'SMC_prevot.dat,SB_calzetti.dat,SB_calzetti_bump1.dat,SB_calzetti_bump2.dat', 'EM_LINES': 'EMP_UV', 'EM_DISPERSION': '0.5,0.75,1.,1.5,2.'}, 'qso_config': {'LIB_ASCII': 'YES', 'MOD_EXTINC': '0,1000', 'EB_V': '0.,0.1,0.2,0.3', 'EXTINC_LAW': 'SB_calzetti.dat'}}, LephareEstimator[0m


.. parsed-literal::

    User defined LEPHAREDIR is set. Code runs depend on all required
    auxiliary data being present at /Users/echarles/Library/Caches/lephare/data.
    User defined LEPHAREWORK is set. All intermediate files will be written to:
     /Users/echarles/Library/Caches/lephare/runs/lephare
    OMP_NUM_THREADS set to 9 (max available CPUs: 10)
    [2m2026-12-09 19:08:42[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 1,500[0m


.. parsed-literal::

    Using user columns from input table assuming they are in the standard MEME order.
    Processing 1500 objects with 6 bands
    ####################################### 
    # PHOTOMETRIC REDSHIFT with OPTIONS   # 
    # Config file            : 
    # CAT_IN                 : bidon
    # CAT_OUT                : zphot.out
    # CAT_LINES              : 0 1000000000
    # PARA_OUT               : /Users/echarles/Library/Caches/lephare/data/examples/output.para
    # INP_TYPE               : M
    # CAT_FMT[0:MEME 1:MMEE] : 0
    # CAT_MAG                : AB
    # ZPHOTLIB               : LSST_STAR_MAG LSST_GAL_MAG LSST_QSO_MAG 
    # APPLY_MW_EXTINCTION    : NO
    # FIR_LIB                : 
    # FIR_LMIN               : 7.000000
    # FIR_CONT               : -1.000000
    # FIR_SCALE              : -1.000000
    # FIR_FREESCALE          : YES
    # FIR_SUBSTELLAR         : NO
    # ERR_SCALE              : 0.020000 0.020000 0.020000 0.020000 0.020000 0.020000 
    # ERR_FACTOR             : 1.500000 
    # GLB_CONTEXT            : 63
    # FORB_CONTEXT           : -1
    # DZ_WIN                 : 1.000000
    # MIN_THRES              : 0.020000
    # Z_FLAG_PAR             : nb_peak=2,height=0.43,pea

.. parsed-literal::

    k_dz=0.05,tail=0.23,n_window=2,peak_ratio=0.1,error=0.1,fwhm_level=0.5 (definition 2)
    # MAG_ABS                : -24.000000 -5.000000
    # MAG_ABS_AGN            : -30.000000 -10.000000
    # MAG_REF                : 3
    # NZ_PRIOR               : -1 -1
    # Z_INTERP               : YES
    # Z_METHOD               : BEST
    # MABS_METHOD            : 1
    # MABS_CONTEXT           : 63 
    # MABS_REF               : 1 
    # AUTO_ADAPT             : NO
    # ADAPT_BAND             : 5
    # ADAPT_LIM              : 1.500000 23.000000
    # ADAPT_ZBIN             : 0.010000 6.000000
    # ZFIX                   : NO
    # SPEC_OUT               : NO
    # CHI_OUT                : NO
    # PDZ_OUT                : test
    ####################################### 
    Reading input librairies ...
    Read lib 
    Number of keywords to be read in the doc: 15
    Number of keywords read at the command line (excluding -c config): 0
    Reading keywords from /Users/echarles/Library/Caches/lephare/runs/lephare/lib_mag/LSST_QSO_MAG.doc
    Number of keywords read in the config# Offsets added to the modeled magnitudes (or substracted to the observed): 0.0,0.0,0.0,0.0,0.0,0.0
    
     file: 18
    Keyword NUMBER_ROWS not provided 
    Keyword NUMBER_SED not provided 
    Keyword Z_FORM not provided 
    Reading library: /Users/echarles/Library/Caches/lephare/runs/lephare/lib_mag/LSST_QSO_MAG.bin
     Done with the library reading with 3720 SED read. 
    Number of keywords to be read in the doc: 15
    Number of keywords read at the command line (excluding -c config): 0
    Reading keywords from /Users/echarles/Library/Caches/lephare/runs/lephare/lib_mag/LSST_GAL_MAG.doc
    Number of keywords read in the config file: 18
    Keyword NUMBER_ROWS not provided 
    Keyword NUMBER_SED not provided 
    Keyword Z_FORM not provided 
    Reading library: /Users/echarles/Library/Caches/lephare/runs/lephare/lib_mag/LSST_GAL_MAG.bin
     Done with the library reading with 46190 SED read. 
    Number of keywords to be read in the doc: 15
    Number of keywords read at the command line (excluding -c config): 0
    Reading keywords from /Users/echarles/Library/Caches/lephare/runs/lephare/lib_mag/LSST_STAR_MAG.doc
    Number of keywords read in the config file: 18
    Keyword NUMBER_ROWS not provided 
    Keyword NUMBER_SED not provided 
    Keyword Z_FORM not provided 
    Reading library: /Users/echarles/Library/Caches/lephare/runs/lephare/lib_mag/LSST_STAR_MAG.bin
     Done with the library reading with 46444 SED read. 
    Read lib out 
    Done reading the FIR lib 
    # NAME                        IDENT      Lbda_mean Lbeff(Vega)       FWHM     AB-cor      VEGA   CALIB    Fac_corr
    total_u.pb                    1             3717.2      3767.4       446.2    0.6034  -20.8561       0      1.0000
    total_g.pb                    2             4844.4      4746.1      1422.6   -0.0854  -20.7225       0      1.0000
    total_r.pb                    3             6249.0      6161.5      1383.1    0.1515  -21.5241       0      1.0000
    total_i.pb                    4             7579.1      7517.1      1278.4    0.3729  -22.1705       0      1.0000
    total_z.pb                    5             8691.7      8670.2      1046.8    0.5178  -22.6171       0      1.0000
    total_y.pb                    6             9768.5      9732.3       898.0    0.5512  -22.9043       0      1.0000
    Source 113 // Band 1 removed to improve the chi2, with old and new chi2 1703.4709 470.1358


.. parsed-literal::

    Source 425 // Band 6 removed to improve the chi2, with old and new chi2 1233.4076 0.0679
    Source 449 // Band 1 removed to improve the chi2, with old and new chi2 1769.2671 535.9139
    Source 449 // Band 2 removed to improve the chi2, with old and new chi2 1769.2671 184.8723
    Source 492 // Band 2 removed to improve the chi2, with old and new chi2 3289.6386 2056.3348
    Source 492 // Band 1 removed to improve the chi2, with old and new chi2 3289.6386 823.0952
    Source 789 // Band 6 removed to improve the chi2, with old and new chi2 1213.6508 1.5067


.. parsed-literal::

    Source 898 // Band 2 removed to improve the chi2, with old and new chi2 2183.3132 1054.9139
    Source 898 // Band 1 removed to improve the chi2, with old and new chi2 2183.3132 0.0372
    Source 1140 // Band 6 removed to improve the chi2, with old and new chi2 689.2718 1.0185
    Source 1160 // Band 2 removed to improve the chi2, with old and new chi2 2645.6523 1412.7129
    Source 1160 // Band 1 removed to improve the chi2, with old and new chi2 2645.6523 180.0446
    Source 1251 // Band 3 removed to improve the chi2, with old and new chi2 3699.9768 2466.6402
    Source 1251 // Band 2 removed to improve the chi2, with old and new chi2 3699.9768 1233.3110
    Source 1302 // Band 6 removed to improve the chi2, with old and new chi2 1236.4875 3.1952


.. parsed-literal::

    Source 1427 // Band 6 removed to improve the chi2, with old and new chi2 1151.7123 0.0671
    Source 1451 // Band 6 removed to improve the chi2, with old and new chi2 1227.1517 0.0176
    [2m2026-12-09 19:08:43[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  lephare_estim: inprogress_lephare_estim.hdf5, LephareEstimator[0m


An example lephare PDF and comparison to the true value

.. code:: ipython3

    indx = 0
    zgrid = np.linspace(0, 3, 31)
    plt.plot(
        zgrid,
        np.squeeze(lephare_estimated["output"][indx].pdf(zgrid)),
        label="Estimated PDF",
    )
    plt.axvline(x=testdata_io["redshift"][indx], color="r", label="True redshift")
    plt.legend()
    plt.xlabel("z")
    plt.show()



.. image:: LePhare_LSST_files/LePhare_LSST_12_0.png


More example fits

.. code:: ipython3

    indxs = [8, 16, 32, 64, 128, 256, 512, 1024]
    zgrid = np.linspace(0, 3, 31)
    fig, axs = plt.subplots(2, 4, figsize=(20, 6))
    for i, indx in enumerate(indxs):
        ax = axs[i // 4, i % 4]
        ax.plot(
            zgrid,
            np.squeeze(lephare_estimated["output"][indx].pdf(zgrid)),
            label="Estimated PDF",
        )
        ax.axvline(x=testdata_io["redshift"][indx], color="r", label="True redshift")
        ax.set_xlabel("z")



.. image:: LePhare_LSST_files/LePhare_LSST_14_0.png


Histogram of the absolute difference between lephare estimate and true
redshift

.. code:: ipython3

    estimate_diff_from_truth = np.abs(
        lephare_estimated["output"].ancil["zmode"] - testdata_io["redshift"]
    )
    
    plt.figure()
    plt.hist(estimate_diff_from_truth, 100)
    plt.xlabel("abs(z_estimated - z_true)")
    plt.show()



.. image:: LePhare_LSST_files/LePhare_LSST_16_0.png


Let’s compare the estimated median redshift vs. the true redshift in a
scatter plot.

.. code:: ipython3

    truez = testdata_io["redshift"]
    
    plt.figure(figsize=(8, 8))
    plt.scatter(truez, lephare_estimated["output"].median(), s=3)
    plt.plot([-1, 3], [-1, 3], "k--")
    plt.xlim([-0.1, 3])
    plt.ylim([-0.1, 3])
    
    plt.xlabel("redshift", fontsize=12)
    plt.ylabel("z mode", fontsize=12)




.. parsed-literal::

    Text(0, 0.5, 'z mode')




.. image:: LePhare_LSST_files/LePhare_LSST_18_1.png

