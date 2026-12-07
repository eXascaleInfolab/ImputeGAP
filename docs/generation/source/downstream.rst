==========
Downstream
==========

ImputeGAP implements a functionality to evaluate the impact of data imputation on downstream tasks. It can be called using two modules: Artifact and Task.


.. _downstream_computation:

Impact Computation
------------------

We will illustrate the downstream functionality using forecasting as a main task.

.. code-block:: python

    # ImputeGAP imports
    from imputegap.recovery.imputation import Imputation
    from imputegap.recovery.contamination import GenGAP
    from imputegap.recovery.manager import TimeSeries
    from imputegap.recovery.downstream import Artifact, Forecaster

    # initialize the time series object
    ts = TimeSeries()
    print(f"\nImputeGAP downstream models for forcasting : {ts.forecasters}")

    # load and normalize the dataset
    ts.load_series(data="chlorine", normalizer="z_score")

    # contaminate the time series
    ts_m = GenGAP.mcar(input_data=ts.data, rate_series=0.2, offset=0, reverse=True)

    # impute the incomplete series
    imputer = Imputation.DeepLearning.SAITS(incomp_data=ts_m)
    imputer.impute()

    # define the downstream options
    forecaster = Forecaster(artifact=Artifact(model="chronos", horizon=128, season=24), pipeline=True)

    # compute and display the forecasting result after imputation
    imputer.score(input_data=ts.data, recov_data=imputer.recov_data, downstream=forecaster)


All downstream models implemented within ImputeGAP are available in the ``ts.forecasters`` attributes, which can be listed as follows:

.. code-block:: python

    from imputegap.recovery.manager import TimeSeries
    ts = TimeSeries()
    print(f"ImputeGAP downstream models for forecasting : {ts.forecasters}")



.. raw:: html

   <br>


.. _downstream_comparison:

Downstream Comparison
---------------------

To compare the downstream impact of several imputation algorithms, use the `eval()` function. The following example compares the forecasting results, using Chronos, after applying two imputation algorithms: SAITS and MeanImpute.

.. code-block:: python

    # ImputeGAP imports
    from imputegap.recovery.manager import TimeSeries
    from imputegap.recovery.contamination import GenGAP
    from imputegap.recovery.downstream import Downstream

    # initialize the time series object
    ts = TimeSeries()
    print(f"\nImputeGAP downstream models for forcasting : {ts.forecasters}")

    # load and normalize the dataset
    ts.load_series(data="chlorine", normalizer="z_score")

    # contaminate the time series
    ts_m = GenGAP.mcar(input_data=ts.data, rate_series=0.4, offset=0, reverse=True)

    # define the downstream options
    downstream = Downstream(input_data=ts.data, incomp_data=ts_m)

    # produce the downstream comparison
    comparison = downstream.eval(imp_algs=["SAITS", "MeanImpute"],
                                 model="chronos",
                                 horizons=[128],
                                 season=24,
                                 meta_pattern="mcar",
                                 meta_rate=0.4,
                                 use_cuda=2)


.. raw:: html

   <br>

Currently, forecasting is the primary supported task, with plans to expand to additional tasks in the future.

.. raw:: html

   <br>