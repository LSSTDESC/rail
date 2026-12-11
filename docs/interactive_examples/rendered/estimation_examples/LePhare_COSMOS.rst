COSMOS LePhare example
======================

The default data for testing LePHARE is the COSMOS dataset.

In this example we use RAIL to run the standard LePHARE COSMOS example.

In this example we use fluxes not magnitudes. In order to use magnitudes
you must both update the config and the values.

**Note:** If you’re interested in running this in pipeline mode, see
`15_LePhare_COSMOS.ipynb <https://github.com/LSSTDESC/rail/blob/main/pipeline_examples/estimation_examples/15_LePhare_COSMOS.ipynb>`__
in the ``pipeline_examples/estimation_examples/`` folder.

.. code:: ipython3

    import os
    # macOS abort workaround: multiple packages (healpy, lephare, sklearn) each bundle
    # their own libomp.dylib; set this before any OMP-using import or macOS will SIGABRT.
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    
    from collections import OrderedDict
    
    import lephare as lp
    import matplotlib.pyplot as plt
    import numpy as np
    from astropy.table import Table
    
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

Retrieve all the required filter and template files

.. code:: ipython3

    lephare_config = lp.default_cosmos_config
    # For useable science results you must use a denser redshift grid by commenting out the following line which will revert to the config dz of 0.01.
    lephare_config["Z_STEP"] = ".1,0.,7."
    nobj = 100  # Increase to run on more objects. Set to -1 to run on all.
    
    lp.data_retrieval.get_auxiliary_data(
        keymap=lephare_config,
        additional_files=["examples/COSMOS.in", "examples/output.para"],
    )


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

    Checking/downloading 442 files...
    442 completed.
    All files downloaded successfully and are non-empty.
    Checking/downloading 2 files...
    2 completed.
    All files downloaded successfully and are non-empty.


.. code:: ipython3

    bands = lephare_config["FILTER_LIST"].split(",")
    len(bands)




.. parsed-literal::

    30



.. code:: ipython3

    # For a test lets just look at the first 100 objects
    cosmos = Table.read(os.path.join(lp.LEPHAREDIR, "examples/COSMOS.in"), format="ascii")[
        :nobj
    ]

.. code:: ipython3

    print(f"We will run on {len(cosmos)} objects.")


.. parsed-literal::

    We will run on 100 objects.


.. code:: ipython3

    # The example file is in the historical lephare format.
    data = OrderedDict()
    flux_cols = []
    flux_err_cols = []
    for n, b in enumerate(bands):
        # print(1+2*n,2+2*n)
        flux = cosmos[cosmos.colnames[1 + 2 * n]]
        flux_err = cosmos[cosmos.colnames[2 + 2 * n]]
        data[f"flux_{b}"] = flux
        flux_cols.append(f"flux_{b}")
        data[f"flux_err_{b}"] = flux_err
        flux_err_cols.append(f"flux_err_{b}")
    data["redshift"] = np.array(cosmos[cosmos.colnames[-2]])

We use the inform stage to create the library of SEDs with various
redshifts, extinction parameters, and reddening values.

.. code:: ipython3

    lephare_model = ri.estimation.algos.lephare.lephare_informer(
        training_data=data,
        name="inform_COSMOS",
        nondetect_val=np.nan,
        hdf5_groupname="",
        **{f"lephare.{k}": v for k, v in lephare_config.items()},
        bands=flux_cols,
        err_bands=flux_err_cols,
        ref_band=flux_cols[0],
    )["model"]


.. parsed-literal::

    [2m2026-12-09 18:36:11[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  input: None, inform_COSMOS[0m


.. parsed-literal::

    [2m2026-12-09 18:36:11[0m [[32m[1minfo     [0m] [1mrail_lephare is setting the Z_STEP config to 0.01,0.0,3.0 based on the informer params.[0m


.. parsed-literal::

    User defined LEPHAREDIR is set. Code runs depend on all required
    auxiliary data being present at /Users/echarles/Library/Caches/lephare/data.
    User defined LEPHAREWORK is set. All intermediate files will be written to:
     /Users/echarles/Library/Caches/lephare/runs/inform_COSMOS
    OMP_NUM_THREADS set to 9 (max available CPUs: 10)
    # NAME                        IDENT      Lbda_mean Lbeff(Vega)       FWHM     AB-cor    TG-cor      VEGA M_sun(AB)   CALIB      Lb_eff    Fac_corr
    u_cfht.lowres                 1             3844.1      3908.3       537.9    0.3150   -0.3891  -20.6345    6.0327       0      0.3815      1.0000
    u_new.pb                      2             3689.8      3749.5       456.0    0.6195   -0.2745  -20.8527    6.3135       0      0.3668      1.0000
    gHSC.pb                       3             4850.6      4760.2      1194.2   -0.0860   -0.2458  -20.7272    5.0764       0      0.4780      1.0000
    rHSC.pb                       4             6241.4      6142.0      1538.5    0.1466    0.2580  -21.5143    4.6523       0      0.6178      1.0000
    iHSC.pb                       5             7716.5      7636.7      1476.1    0.3942    0.6138  -22.2286    4.5323       0      0.7666      1.0000
    zHSC.pb                       6             8915.2      8906.7       768.0    0.5169    0.7625  -22.6733    4.5147       0      0.8903      1.0000
    yHSC.pb                       7             9801.2      9770.6       796.8    0.5534    0.7763  -22.9145    4.5081       0      0.9782      1.0000
    Y.lowres                      8            10222.2     10195.8       919.2    0.6043    0.8180  -23.0574    4.5130       0      1.0206      1.0000
    J.lowres                      9            12554.9     12480.6      1712.3    0.9228  -99.0000  -23.8194    4.5638       0      1.2514      1.0000
    H.lowres                      10           16497.4     16351.6      2892.7    1.3701  -99.0000  -24.8565    4.7045       0      1.6409      1.0000
    K.lowres                      11           21576.6     21434.8      2926.3    1.8335  -99.0000  -25.9057    5.1316       0      2.1502      1.0000
    IB427.lowres                  12            4263.9      4255.9       206.5   -0.1446   -0.4942  -20.4117    5.5152       0      0.4262      1.0000
    IB464.lowres                  13            4636.1      4633.3       218.1   -0.1520   -0.3463  -20.5860    5.0658       0      0.4634      1.0000
    IB484.lowres                  14            4850.7      4846.4       228.2   -0.0241   -0.1770  -20.8122    4.9880       0      0.4849      1.0000
    IB505.lowres                  15            5063.6      5060.6       230.9   -0.0656   -0.1366  -20.8639    4.9423       0      0.5061      1.0000
    IB527.lowres                  16            5262.3      5258.9       242.1   -0.0260   -0.0464  -20.9871    4.8937       0      0.5260      1.0000
    IB574.lowres                  17            5766.0      5762.0       272.1    0.0657    0.1377  -21.2773    4.7042       0      0.5763      1.0000
    IB624.lowres                  18            6234.5      6230.0       300.6    0.1527    0.2768  -21.5339    4.6386       0      0.6232      1.0000
    IB679.lowres                  19            6782.6      6778.6       336.5    0.2542    0.4288  -21.8183    4.5709       0      0.6779      1.0000
    IB709.lowres                  20            7075.0      7070.6       315.6    0.2982    0.4968  -21.9541    4.5558       0      0.7072      1.0000
    IB738.lowres                  21            7362.7      7358.5       323.5    0.3460    0.5577  -22.0886    4.5449       0      0.7360      1.0000
    IB767.lowres                  22            7686.6      7681.2       363.8    0.3992    0.6164  -22.2351    4.5243       0      0.7683      1.0000
    IB827.lowres                  23            8245.9      8241.0       343.7    0.4891    0.7300  -22.4777    4.5161       0      0.8243      1.0000
    NB711.lowres                  24            7119.9      7119.4        72.6    0.3072    0.5084  -21.9774    4.5542       0      0.7120      1.0000
    NB816.lowres                  25            8149.9      8149.2       119.8    0.4713    0.7098  -22.4349    4.5154       0      0.8149      1.0000
    NB118.lowres                  26           11909.2     11908.6       112.3    0.8376  -99.0000  -23.6250    4.5554       0      1.1909      1.0000
    irac_ch1.lowres               27           35763.0     35263.7      7410.9    2.7951  -99.0000  -27.9585    6.0679       1      3.5634      1.0036
    irac_ch2.lowres               28           45289.5     44608.6     10104.6    3.2634  -99.0000  -28.9384    6.5680       1      4.5111      1.0040
    irac_ch3.lowres               29           57873.0     56764.7     13508.5    3.7537  -99.0000  -29.9581    7.0472       1      5.7592      1.0050
    irac_ch4.lowres               30           80442.3     77033.1     28394.0    4.3959  -99.0000  -31.2962    7.6701       1      7.9590      1.0110
    #######################################
    # It s translating SEDs to binary library #
    # with the following options :           
    # Config file     : 
    # Library type     : STAR
    # STAR_SED    :/Users/echarles/Library/Caches/lephare/data/sed/STAR/STAR_MOD_ALL.list
    # STAR_LIB    :LIB_STAR
    # STAR_LIB doc:/Users/echarles/Library/Caches/lephare/runs/inform_COSMOS/lib_bin/LIB_STAR.doc
    # STAR_FSCALE :0.0000
    #######################################
    Number of templates in the list 254
    Number of SED in the list (including different ages) 254


.. parsed-literal::

    WRONG NUMBER OF ARGUMENTS FOR OPTION MOD_EXTINC
    We have 2 instead of 8
    Use default value 0,0 for all filters 
    #######################################
    # It s computing the SYNTHETIC MAGNITUDES #
    # For Gal/QSO libraries with these OPTIONS #
    # with the following options :           
    # Config file     : 
    # Filter file     : filter_cosmos
    # Magnitude type     : AB
    # COSMOLOGY   :70.0000,0.3000,0.7000
    # STAR_LIB_IN    :/Users/echarles/Library/Caches/lephare/runs/inform_COSMOS/lib_bin/LIB_STAR(.doc & .bin)
    # STAR_LIB_OUT   :/Users/echarles/Library/Caches/lephare/runs/inform_COSMOS/lib_mag/STAR_COSMOS(.doc & .bin)
    # LIB_ASCII   YES
    # MW_GALAMETZ   NO
    # EXT_MW_CURVE   CARDELLI
    # CREATION_DATE Wed Dec  9 18:36:12 2026
    #############################################
    #######################################
    # It s translating SEDs to binary library #
    # with the following options :           
    # Config file     : 
    # Library type     : GAL
    # GAL_SED    :/Users/echarles/Library/Caches/lephare/data/sed/GAL/COSMOS_SED/COSMOS_MOD.list
    # GAL_LIB    :LIB_CE
    # GAL_LIB doc:/Users/echarles/Library/Caches/lephare/runs/inform_COSMOS/lib_bin/LIB_CE.doc
    # GAL_LIB phys:/Users/echarles/Library/Caches/lephare/runs/inform_COSMOS/lib_bin/LIB_CE.phys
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
    # Filter file     : filter_cosmos
    # Magnitude type     : AB
    # GAL_LIB_IN    :/Users/echarles/Library/Caches/lephare/runs/inform_COSMOS/lib_bin/LIB_CE(.doc & .bin)
    # GAL_LIB_OUT   :/Users/echarles/Library/Caches/lephare/runs/inform_COSMOS/lib_mag/CE_COSMOS(.doc & .bin)
    # Z_STEP   :0.0100 0.0000 3.0000
    # COSMOLOGY   :70.0000,0.3000,0.7000
    # EXTINC_LAW   :SMC_prevot.dat SB_calzetti.dat SB_calzetti_bump1.dat SB_calzetti_bump2.dat 
    # MOD_EXTINC   :18 26 26 33 26 33 26 33 
    # EB_V   :0.0000 0.0500 0.1000 0.1500 0.2000 0.2500 0.3000 0.3500 0.4000 0.5000 
    # EM_LINES   EMP_UV
    # EM_DISPERSION   0.5000,0.7500,1.0000,1.5000,2.0000,
    # MW_GALAMETZ   NO
    # EXT_MW_CURVE   CARDELLI
    # LIB_ASCII   YES
    # CREATION_DATE Wed Dec  9 18:36:12 2026
    #############################################
    #######################################
    # It s translating SEDs to binary library #
    # with the following options :           
    # Config file     : 
    # Library type     : QSO
    # QSO_SED    :/Users/echarles/Library/Caches/lephare/data/sed/QSO/SALVATO09/AGN_MOD.list
    # QSO_LIB    :LIB_QSO
    # QSO_LIB doc:/Users/echarles/Library/Caches/lephare/runs/inform_COSMOS/lib_bin/LIB_QSO.doc
    # QSO_FSCALE :1.0000
    #######################################
    Number of templates in the list 30
    Number of SED in the list (including different ages) 30


.. parsed-literal::

    #######################################
    # It s computing the SYNTHETIC MAGNITUDES #
    # For Gal/QSO libraries with these OPTIONS #
    # with the following options :           
    # Config file     : 
    # Filter file     : filter_cosmos
    # Magnitude type     : AB
    # QSO_LIB_IN    :/Users/echarles/Library/Caches/lephare/runs/inform_COSMOS/lib_bin/LIB_QSO(.doc & .bin)
    # QSO_LIB_OUT   :/Users/echarles/Library/Caches/lephare/runs/inform_COSMOS/lib_mag/QSO_COSMOS(.doc & .bin)
    # Z_STEP   :0.0100 0.0000 3.0000
    # COSMOLOGY   :70.0000,0.3000,0.7000
    # EXTINC_LAW   :SB_calzetti.dat 
    # MOD_EXTINC   :0 1000 
    # EB_V   :0.0000 0.1000 0.2000 0.3000 
    # MW_GALAMETZ   NO
    # EXT_MW_CURVE   CARDELLI
    # LIB_ASCII   YES
    # CREATION_DATE Wed Dec  9 18:36:32 2026
    #############################################
    Using user columns from input table assuming they are in the standard MEME order.
    Processing 100 objects with 30 bands
    ####################################### 
    # PHOTOMETRIC REDSHIFT with OPTIONS   # 
    # Config file            : 
    # CAT_IN                 : change_me_to_output_filename_required.ascii
    # CAT_OUT                : zphot.out
    # CAT_LINES              : 0 1000000000
    # PARA_OUT               : /Users/echarles/Library/Caches/lephare/data/examples/output.para
    # INP_TYPE               : F
    # CAT_FMT[0:MEME 1:MMEE] : 0
    # CAT_MAG                : AB
    # ZPHOTLIB               : CE_COSMOS STAR_COSMOS QSO_COSMOS 
    # APPLY_MW_EXTINCTION    : NO
    # FIR_LIB                : 
    # FIR_LMIN               : 7.000000
    # FIR_CONT               : -1.000000
    # FIR_SCALE              : -1.000000
    # FIR_FREESCALE          : YES
    # FIR_SUBSTELLAR         : NO
    # ERR_SCALE              : 0.020000 0.020000 0.020000 0.020000 0.020000 0.020000 0.020000 0.050000 0.050000 0.050000 0.050000 0.020000 0.020000 0.020000 0.020000 0.020000 0.020000 0.020000 0.020000 0.020000 0.020000 0.020000 0.020000 0.050000 0.050000 0.050000 0.050000 0.

.. parsed-literal::

    Offsets from auto-adapt: 0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0
    100000 0.200000 0.300000 
    # ERR_FACTOR             : 1.500000 
    # GLB_CONTEXT            : 0
    # FORB_CONTEXT           : -1
    # DZ_WIN                 : 1.000000
    # MIN_THRES              : 0.020000
    # Z_FLAG_PAR             : nb_peak=2,height=0.43,peak_dz=0.05,tail=0.23,n_window=2,peak_ratio=0.1,error=0.1,fwhm_level=0.5 (definition 2)
    # MAG_ABS                : -24.000000 -5.000000
    # MAG_ABS_AGN            : -30.000000 -10.000000
    # MAG_REF                : 3
    # NZ_PRIOR               : -1 -1
    # Z_INTERP               : YES
    # Z_METHOD               : BEST
    # MABS_METHOD            : 1
    # MABS_CONTEXT           : 33556478 
    # MABS_REF               : 11 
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
    Reading keywords from /Users/echarles/Library/Caches/lephare/runs/inform_COSMOS/lib_mag/QSO_COSMOS.doc
    Number of keywords read in the config file: 18
    Keyword NUMBER_ROWS not provided 
    Keyword NUMBER_SED not provided 
    Keyword Z_FORM not provided 
    Reading library: /Users/echarles/Library/Caches/lephare/runs/inform_COSMOS/lib_mag/QSO_COSMOS.bin
     Done with the library reading with 36120 SED read. 
    Number of keywords to be read in the doc: 15
    Number of keywords read at the command line (excluding -c config): 0
    Reading keywords from /Users/echarles/Library/Caches/lephare/runs/inform_COSMOS/lib_mag/STAR_COSMOS.doc
    Number of keywords read in the config file: 18
    Keyword NUMBER_ROWS not provided 
    Keyword NUMBER_SED not provided 
    Keyword Z_FORM not provided 
    Reading library: /Users/echarles/Library/Caches/lephare/runs/inform_COSMOS/lib_mag/STAR_COSMOS.bin
     Done with the library reading with 36374 SED read. 
    Number of keywords to be read in the doc: 15
    Number of keywords read at the command line (excluding -c config): 0
    Reading keywords from /Users/echarles/Library/Caches/lephare/runs/inform_COSMOS/lib_mag/CE_COSMOS.doc
    Number of keywords read in the config file: 18
    Keyword NUMBER_ROWS not provided 
    Keyword NUMBER_SED not provided 
    Keyword Z_FORM not provided 
    Reading library: /Users/echarles/Library/Caches/lephare/runs/inform_COSMOS/lib_mag/CE_COSMOS.bin
     Done with the library reading with 448744 SED read. 
    Read lib out 
    Done reading the FIR lib 
    # NAME                        IDENT      Lbda_mean Lbeff(Vega)       FWHM     AB-cor      VEGA   CALIB    Fac_corr
    u_cfht.lowres                 1             3844.1      3908.3       537.9    0.3150  -20.6345       0      1.0000
    u_new.pb                      2             3689.8      3749.5       456.0    0.6195  -20.8527       0      1.0000
    gHSC.pb                       3             4850.6      4760.2      1194.2   -
    [2m2026-12-09 18:36:35[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model_inform_COSMOS: inprogress_model_inform_COSMOS.pkl, inform_COSMOS[0m
    0.0860  -20.7272       0      1.0000
    rHSC.pb                       4             6241.4      6142.0      1538.5    0.1466  -21.5143       0      1.0000
    iHSC.pb                       5             7716.5      7636.7      1476.1    0.3942  -22.2286       0      1.0000
    zHSC.pb                       6             8915.2      8906.7       768.0    0.5169  -22.6733       0      1.0000
    yHSC.pb                       7             9801.2      9770.6       796.8    0.5534  -22.9145       0      1.0000
    Y.lowres                      8            10222.2     10195.8       919.2    0.6043  -23.0574       0      1.0000
    J.lowres                      9            12554.9     12480.6      1712.3    0.9228  -23.8194       0      1.0000
    H.lowres                      10           16497.4     16351.6      2892.7    1.3701  -24.8565       0      1.0000
    K.lowres                      11           21576.6     21434.8      2926.3    1.8335  -25.9057       0      1.0000
    IB427.lowres                  12            4263.9      4255.9       206.5   -0.1446  -20.4117       0      1.0000
    IB464.lowres                  13            4636.1      4633.3       218.1   -0.1520  -20.5860       0      1.0000
    IB484.lowres                  14            4850.7      4846.4       228.2   -0.0241  -20.8122       0      1.0000
    IB505.lowres                  15            5063.6      5060.6       230.9   -0.0656  -20.8639       0      1.0000
    IB527.lowres                  16            5262.3      5258.9       242.1   -0.0260  -20.9871       0      1.0000
    IB574.lowres                  17            5766.0      5762.0       272.1    0.0657  -21.2773       0      1.0000
    IB624.lowres                  18            6234.5      6230.0       300.6    0.1527  -21.5339       0      1.0000
    IB679.lowres                  19            6782.6      6778.6       336.5    0.2542  -21.8183       0      1.0000
    IB709.lowres                  20            7075.0      7070.6       315.6    0.2982  -21.9541       0      1.0000
    IB738.lo

.. parsed-literal::

    wres                  21            7362.7      7358.5       323.5    0.3460  -22.0886       0      1.0000
    IB767.lowres                  22            7686.6      7681.2       363.8    0.3992  -22.2351       0      1.0000
    IB827.lowres                  23            8245.9      8241.0       343.7    0.4891  -22.4777       0      1.0000
    NB711.lowres                  24            7119.9      7119.4        72.6    0.3072  -21.9774       0      1.0000
    NB816.lowres                  25            8149.9      8149.2       119.8    0.4713  -22.4349       0      1.0000
    NB118.lowres                  26           11909.2     11908.6       112.3    0.8376  -23.6250       0      1.0000
    irac_ch1.lowres               27           35763.0     35263.7      7410.9    2.7951  -27.9585       1      1.0036
    irac_ch2.lowres               28           45289.5     44608.6     10104.6    3.2634  -28.9384       1      1.0040
    irac_ch3.lowres               29           57873.0     56764.7     13508.5    3.7537  -29.9581       1      1.0050
    irac_ch4.lowres               30           80442.3     77033.1     28394.0    4.3959  -31.2962       1      1.0110


Now we take the sythetic test data, and find the best fits from the
library. This results in a PDF, zmode, and zmean for each input test
data.

.. code:: ipython3

    lephare_estimated = ri.estimation.algos.lephare.lephare_estimator(
        input_data=data,
        name="test_Lephare_COSMOS",
        nondetect_val=np.nan,
        model=lephare_model,
        hdf5_groupname="",
        aliases=dict(input="test_data", output="lephare_estim"),
        bands=flux_cols,
        err_bands=flux_err_cols,
        ref_band=flux_cols[0],
    )["output"]


.. parsed-literal::

    [2m2026-12-09 18:36:35[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  test_data: None, test_Lephare_COSMOS[0m


.. parsed-literal::

    [2m2026-12-09 18:36:35[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  model: {'lephare_version': '1.1.0', 'lephare_config': {'ADAPT_BAND': '5', 'ADAPT_CONTEXT': '-1', 'ADAPT_LIM': '1.5,23.0', 'ADAPT_MODBIN': '1,1000', 'ADAPT_ZBIN': '0.01,6', 'ADDITIONAL_MAG': 'none', 'ADD_DUSTEM': 'NO', 'ADD_EMLINES': '0,10000', 'AGE_RANGE': '0.,15.e9', 'AUTO_ADAPT': 'NO', 'CAT_FMT': 'MEME', 'CAT_IN': 'change_me_to_output_filename_required.ascii', 'CAT_LINES': '0,1000000000', 'CAT_MAG': 'AB', 'CAT_OUT': 'zphot.out', 'CAT_TYPE': 'LONG', 'CHI2_OUT': 'NO', 'COSMOLOGY': '70,0.3,0.7', 'DZ_WIN': '1.0', 'EBV_RANGE': '0,9', 'EB_V': '0.,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.5', 'EM_DISPERSION': '0.5,0.75,1.,1.5,2.', 'EM_LINES': 'EMP_UV', 'ERR_FACTOR': '1.5', 'ERR_SCALE': '0.02,0.02,0.02,0.02,0.02,0.02,0.02,0.05,0.05,0.05,0.05,0.02,0.02,0.02,0.02,0.02,0.02,0.02,0.02,0.02,0.02,0.02,0.02,0.05,0.05,0.05,0.05,0.1,0.2,0.3', 'EXTERNALZ_FILE': 'NONE', 'EXTINC_LAW': 'SMC_prevot.dat,SB_calzetti.dat,SB_calzetti_bump1.dat,SB_calzetti_bump2.dat', 'FILTER_CALIB': '0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1', 'FILTER_FILE': 'filter_cosmos', 'FILTER_LIST': 'cosmos/u_cfht.lowres,cosmos/u_new.pb,hsc/gHSC.pb,hsc/rHSC.pb,hsc/iHSC.pb,hsc/zHSC.pb,hsc/yHSC.pb,vista/Y.lowres,vista/J.lowres,vista/H.lowres,vista/K.lowres,cosmos/IB427.lowres,cosmos/IB464.lowres,cosmos/IB484.lowres,cosmos/IB505.lowres,cosmos/IB527.lowres,cosmos/IB574.lowres,cosmos/IB624.lowres,cosmos/IB679.lowres,cosmos/IB709.lowres,cosmos/IB738.lowres,cosmos/IB767.lowres,cosmos/IB827.lowres,cosmos/NB711.lowres,cosmos/NB816.lowres,vista/NB118.lowres,cosmos/irac_ch1.lowres,cosmos/irac_ch2.lowres,cosmos/irac_ch3.lowres,cosmos/irac_ch4.lowres', 'FILTER_REP': '/Users/echarles/Library/Caches/lephare/data/filt', 'FIR_CONT': '-1', 'FIR_FREESCALE': 'YES', 'FIR_LIB': 'NONE', 'FIR_LMIN': '7.0', 'FIR_SCALE': '-1', 'FIR_SUBSTELLAR': 'NO', 'FORB_CONTEXT': '-1', 'GAL_FSCALE': '1.', 'GAL_LIB': 'LIB_CE', 'GAL_LIB_IN': 'LIB_CE', 'GAL_LIB_OUT': 'CE_COSMOS', 'GAL_SED': '/Users/echarles/Library/Caches/lephare/data/sed/GAL/COSMOS_SED/COSMOS_MOD.list', 'GLB_CONTEXT': '0', 'INP_TYPE': 'F', 'LIB_ASCII': 'NO', 'LIMITS_MAPP_CUT': '90', 'LIMITS_MAPP_REF': '1', 'LIMITS_MAPP_SEL': '1', 'LIMITS_ZBIN': '0,99', 'MABS_CONTEXT': '33556478', 'MABS_FILT': '1,2,3,4', 'MABS_METHOD': '1', 'MABS_REF': '11', 'MABS_ZBIN': '0,0.5,2,4,6', 'MAGTYPE': 'AB', 'MAG_ABS': '-24,-5', 'MAG_ABS_QSO': '-30,-10', 'MAG_REF': '3', 'MIN_THRES': '0.02', 'MOD_EXTINC': '0,0', 'PARA_OUT': '/Users/echarles/Library/Caches/lephare/data/examples/output.para', 'PDZ_OUT': 'test', 'PDZ_TYPE': 'BAY_ZG', 'QSO_FSCALE': '1.', 'QSO_LIB': 'LIB_QSO', 'QSO_LIB_IN': 'LIB_QSO', 'QSO_LIB_OUT': 'QSO_COSMOS', 'QSO_SED': '/Users/echarles/Library/Caches/lephare/data/sed/QSO/SALVATO09/AGN_MOD.list', 'RF_COLORS': '32,4,4,13', 'RM_DISCREPANT_BD': '500', 'SPEC_OUT': 'NO', 'STAR_FSCALE': '3.432E-09', 'STAR_LIB': 'LIB_STAR', 'STAR_LIB_IN': 'LIB_STAR', 'STAR_LIB_OUT': 'STAR_COSMOS', 'STAR_SED': '/Users/echarles/Library/Caches/lephare/data/sed/STAR/STAR_MOD_ALL.list', 'TRANS_TYPE': '1', 'VERBOSE': 'NO', 'ZFIX': 'NO', 'ZGRID_TYPE': '0', 'ZPHOTLIB': 'CE_COSMOS,STAR_COSMOS,QSO_COSMOS', 'Z_INTERP': 'YES', 'Z_METHOD': 'BEST', 'Z_RANGE': '0.,99.99', 'Z_STEP': '0.01,0.0,3.0'}, 'offsets': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'run_dir': '/Users/echarles/Library/Caches/lephare/runs/inform_COSMOS', 'star_config': {'LIB_ASCII': 'YES'}, 'gal_config': {'LIB_ASCII': 'YES', 'MOD_EXTINC': '18,26,26,33,26,33,26,33', 'EXTINC_LAW': 'SMC_prevot.dat,SB_calzetti.dat,SB_calzetti_bump1.dat,SB_calzetti_bump2.dat', 'EM_LINES': 'EMP_UV', 'EM_DISPERSION': '0.5,0.75,1.,1.5,2.'}, 'qso_config': {'LIB_ASCII': 'YES', 'MOD_EXTINC': '0,1000', 'EB_V': '0.,0.1,0.2,0.3', 'EXTINC_LAW': 'SB_calzetti.dat'}}, test_Lephare_COSMOS[0m


.. parsed-literal::

    User defined LEPHAREDIR is set. Code runs depend on all required
    auxiliary data being present at /Users/echarles/Library/Caches/lephare/data.
    User defined LEPHAREWORK is set. All intermediate files will be written to:
     /Users/echarles/Library/Caches/lephare/runs/inform_COSMOS
    OMP_NUM_THREADS set to 9 (max available CPUs: 10)
    [2m2026-12-09 18:36:35[0m [[32m[1minfo     [0m] [1mProcess 0 running estimator on chunk 0 - 100[0m


.. parsed-literal::

    Using user columns from input table assuming they are in the standard MEME order.
    Processing 100 objects with 30 bands
    # Offsets added to the modeled magnitudes (or substracted to the observed): 0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0
    
    ####################################### 
    # PHOTOMETRIC REDSHIFT with OPTIONS   # 
    # Config file            : 
    # CAT_IN                 : change_me_to_output_filename_required.ascii
    # CAT_OUT                : zphot.out
    # CAT_LINES              : 0 1000000000
    # PARA_OUT               : /Users/echarles/Library/Caches/lephare/data/examples/output.para
    # INP_TYPE               : F
    # CAT_FMT[0:MEME 1:MMEE] : 0
    # CAT_MAG                : AB
    # ZPHOTLIB               : CE_COSMOS STAR_COSMOS QSO_COSMOS 
    # APPLY_MW_EXTINCTION    : NO
    # FIR_LIB                : 
    # FIR_LMIN               : 7.000000
    # FIR_CONT               : -1.000000
    # FIR_SCALE              : -1.000000
    # FIR_FREESCALE          : YES
    # FIR_SUBSTELLAR         : NO
    # ERR_SCALE              : 0.020000 0.020000 0.020000 0.020000 0.020000 0.020000 0.020000 0.050000 0.050000 0.050000 0.050000 0.020000 0.020000 0.020000 0.020000 0.020000 0.020000 0.020000 0.020000 0.020000 0.020000 0.020000 0.020000 0.050000 0.050000 0.050000 0.050000 0.100000 0.200000 0.300000 
    # ERR_FACTOR             : 1.500000 
    # GLB_CONTEXT            : 0
    # FORB_CONTEXT           : -1
    # DZ_WIN                 : 1.000000
    # MIN_THRES              : 0.020000
    # Z_FLAG_PAR             : nb_peak=2,height=0.43,peak_dz=0.05,tail=0.23,n_window=2,peak_ratio=0.1,error=0.1,fwhm_level=0.5 (definition 2)
    # MAG_ABS                : -24.000000 -5.000000
    # MAG_ABS_AGN            : -30.000000 -10.000000
    # MAG_REF                : 3
    # NZ_PRIOR               : -1 -1
    # Z_INTERP               : YES
    # Z_METHOD               : BEST
    # MABS_METHOD            : 1
    # MABS_CONTEXT           : 33556478 
    # MABS_REF               : 11 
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
    Reading keywords from /Users/echarles/Library/Caches/lephare/runs/inform_COSMOS/lib_mag/QSO_COSMOS.doc
    Number of keywords read in the config file: 18
    Keyword NUMBER_ROWS not provided 
    Keyword NUMBER_SED not provided 
    Keyword Z_FORM not provided 
    Reading library: /Users/echarles/Library/Caches/lephare/runs/inform_COSMOS/lib_mag/QSO_COSMOS.bin
     Done with the library reading with 36120 SED read. 
    Number of keywords to be read in the doc: 15
    Number of keywords read at the command line (excluding -c config): 0
    Reading keywords from /Users/echarles/Library/Caches/lephare/runs/inform_COSMOS/lib_mag/STAR_COSMOS.doc
    Number of keywords read in the config file: 18
    Keyword NUMBER_ROWS not provided 
    Keyword NUMBER_SED not provided 
    Keyword Z_FORM not provided 
    Reading library: /Users/echarles/Library/Caches/lephare/runs/inform_COSMOS/lib_mag/STAR_COSMOS.bin
     Done with the library rea

.. parsed-literal::

    ding with 36374 SED read. 
    Number of keywords to be read in the doc: 15
    Number of keywords read at the command line (excluding -c config): 0
    Reading keywords from /Users/echarles/Library/Caches/lephare/runs/inform_COSMOS/lib_mag/CE_COSMOS.doc
    Number of keywords read in the config file: 18
    Keyword NUMBER_ROWS not provided 
    Keyword NUMBER_SED not provided 
    Keyword Z_FORM not provided 
    Reading library: /Users/echarles/Library/Caches/lephare/runs/inform_COSMOS/lib_mag/CE_COSMOS.bin
     Done with the library reading with 448744 SED read. 
    Read lib out 
    Done reading the FIR lib 
    # NAME                        IDENT      Lbda_mean Lbeff(Vega)       FWHM     AB-cor      VEGA   CALIB    Fac_corr
    u_cfht.lowres                 1             3844.1      3908.3       537.9    0.3150  -20.6345       0      1.0000
    u_new.pb                      2             3689.8      3749.5       456.0    0.6195  -20.8527       0      1.0000
    gHSC.pb                       3             4850.6      4760.2      1194.2   -

.. parsed-literal::

    0.0860  -20.7272       0      1.0000
    rHSC.pb                       4             6241.4      6142.0      1538.5    0.1466  -21.5143       0      1.0000
    iHSC.pb                       5             7716.5      7636.7      1476.1    0.3942  -22.2286       0      1.0000
    zHSC.pb                       6             8915.2      8906.7       768.0    0.5169  -22.6733       0      1.0000
    yHSC.pb                       7             9801.2      9770.6       796.8    0.5534  -22.9145       0      1.0000
    Y.lowres                      8            10222.2     10195.8       919.2    0.6043  -23.0574       0      1.0000
    J.lowres                      9            12554.9     12480.6      1712.3    0.9228  -23.8194       0      1.0000
    H.lowres                      10           16497.4     16351.6      2892.7    1.3701  -24.8565       0      1.0000
    K.lowres                      11           21576.6     21434.8      2926.3    1.8335  -25.9057       0      1.0000
    IB427.lowres                  12            4263.9      4255.9       206.5   -0.1446  -20.4117       0      1.0000
    IB464.lowres                  13            4636.1      4633.3       218.1   -0.1520  -20.5860       0      1.0000
    IB484.lowres                  14            4850.7      4846.4       228.2   -0.0241  -20.8122       0      1.0000
    IB505.lowres                  15            5063.6      5060.6       230.9   -0.0656  -20.8639       0      1.0000
    IB527.lowres                  16            5262.3      5258.9       242.1   -0.0260  -20.9871       0      1.0000
    IB574.lowres                  17            5766.0      5762.0       272.1    0.0657  -21.2773       0      1.0000
    IB624.lowres                  18            6234.5      6230.0       300.6    0.1527  -21.5339       0      1.0000
    IB679.lowres                  19            6782.6      6778.6       336.5    0.2542  -21.8183       0      1.0000
    IB709.lowres                  20            7075.0      7070.6       315.6    0.2982  -21.9541       0      1.0000
    IB738.lowres                  21            7362.7      7358.5       323.5    0.3460  -22.0886       0      1.0000
    IB767.lowres                  22            7686.6      7681.2       363.8    0.3992  -22.2351       0      1.0000
    IB827.lowres                  23            8245.9      8241.0       343.7    0.4891  -22.4777       0      1.0000
    NB711.lowres                  24            7119.9      7119.4        72.6    0.3072  -21.9774       0      1.0000
    NB816.lowres                  25            8149.9      8149.2       119.8    0.4713  -22.4349       0      1.0000
    NB118.lowres                  26           11909.2     11908.6       112.3    0.8376  -23.6250       0      1.0000
    irac_ch1.lowres               27           35763.0     35263.7      7410.9    2.7951  -27.9585       1      1.0036
    irac_ch2.lowres               28           45289.5     44608.6     10104.6    3.2634  -28.9384       1      1.0040
    irac_ch3.lowres               29           57873.0     56764.7     13508.5    3.7537  -29.9581       1      1.0050
    irac_ch4.lowres               30           80442.3     77033.1     28394.0    4.3959  -31.2962       1      1.0110


.. parsed-literal::

    [2m2026-12-09 18:36:38[0m [[32m[1minfo     [0m] [1mInserting handle into data store.  output_test_Lephare_COSMOS: inprogress_output_test_Lephare_COSMOS.hdf5, test_Lephare_COSMOS[0m


.. code:: ipython3

    lephare_config["AUTO_ADAPT"]




.. parsed-literal::

    'NO'



An example lephare PDF and comparison to the true value

.. code:: ipython3

    indx = 1
    zgrid = np.linspace(0, 7, 1000)
    plt.plot(zgrid, np.squeeze(lephare_estimated[indx].pdf(zgrid)), label="Estimated PDF")
    plt.axvline(x=data["redshift"][indx], color="r", label="True redshift")
    plt.legend()
    plt.xlabel("z")
    plt.show()



.. image:: LePhare_COSMOS_files/LePhare_COSMOS_15_0.png


More example fits

.. code:: ipython3

    indxs = [8, 16, 32, 64, 65, 66, 68, 69]  # , 128, 256, 512, 1024]
    zgrid = np.linspace(0, 7, 1000)
    fig, axs = plt.subplots(2, 4, figsize=(20, 6))
    for i, indx in enumerate(indxs):
        ax = axs[i // 4, i % 4]
        ax.plot(
            zgrid,
            np.squeeze(lephare_estimated[indx].pdf(zgrid)),
            label="Estimated PDF",
        )
        ax.axvline(x=data["redshift"][indx], color="r", label="True redshift")
        ax.set_xlabel("z")



.. image:: LePhare_COSMOS_files/LePhare_COSMOS_17_0.png


Histogram of the absolute difference between lephare estimate and true
redshift

.. code:: ipython3

    estimate_diff_from_truth = np.abs(lephare_estimated.ancil["zmode"] - data["redshift"])
    
    plt.figure()
    plt.hist(estimate_diff_from_truth, 100)
    plt.xlabel("abs(z_estimated - z_true)")
    plt.show()



.. image:: LePhare_COSMOS_files/LePhare_COSMOS_19_0.png


.. code:: ipython3

    plt.scatter(data["redshift"], lephare_estimated.ancil["Z_BEST"])
    plt.xlabel("$z_{spec}$")
    plt.ylabel("$z_{LePHARE}$")




.. parsed-literal::

    Text(0, 0.5, '$z_{LePHARE}$')




.. image:: LePhare_COSMOS_files/LePhare_COSMOS_20_1.png


.. code:: ipython3

    plt.scatter(data["redshift"], lephare_estimated.ancil["zmean"])
    plt.xlabel("$z_{spec}$")
    plt.ylabel("$z_{LePHARE}$")




.. parsed-literal::

    Text(0, 0.5, '$z_{LePHARE}$')




.. image:: LePhare_COSMOS_files/LePhare_COSMOS_21_1.png

