use pyo3::prelude::*;

/// Define the `pysad_kernels` Python extension module.
#[pymodule]
fn pysad_kernels(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(pysad::legacy::loda_neg_log_densities, module)?)?;
    module.add_function(wrap_pyfunction!(pysad::legacy::streamkm_lloyd, module)?)?;
    module.add_function(wrap_pyfunction!(pysad::legacy::half_space_trees_path, module)?)?;
    module.add_function(wrap_pyfunction!(pysad::legacy::rrcf_route_to_leaf, module)?)?;
    module.add_function(wrap_pyfunction!(pysad::legacy::rrcf_codisp_sum, module)?)?;

    module.add_class::<pysad::models::loda::PyLodaEngine>()?;
    module.add_class::<pysad::models::half_space_trees::PyHalfSpaceTreesEngine>()?;
    module.add_class::<pysad::models::rrcf::PyRrcfEngine>()?;
    module.add_class::<pysad::models::stream_km_plusplus::PyStreamKmPlusPlusEngine>()?;
    module.add_class::<pysad::models::exact_storm::PyExactStormEngine>()?;
    module.add_class::<pysad::models::pewma::PyPewmaEngine>()?;
    module.add_class::<pysad::models::mad::PyMadEngine>()?;
    module.add_class::<pysad::models::sad::PySadEngine>()?;
    module.add_class::<pysad::models::knn_cad::PyKnnCadEngine>()?;
    module.add_class::<pysad::models::rs_hash::PyRsHashEngine>()?;
    module.add_class::<pysad::models::xstream::PyXStreamEngine>()?;
    module.add_class::<pysad::models::online_isolation_forest::PyOnlineIsolationForestEngine>()?;
    module.add_class::<pysad::models::damp::PyDampEngine>()?;
    module.add_class::<pysad::models::sand::PySandEngine>()?;
    module.add_class::<pysad::models::expose::PyExposeEngine>()?;
    module.add_class::<pysad::models::sdostream::PySdoStreamEngine>()?;
    module.add_class::<pysad::models::loop_detector::PyLoopEngine>()?;
    module.add_class::<pysad::models::teda::PyTedaEngine>()?;
    module.add_class::<pysad::models::mstream::PyMStreamEngine>()?;
    module.add_class::<pysad::models::incremental_lof::PyIncrementalLofEngine>()?;
    module.add_class::<pysad::models::online_ocsvm::PyOnlineOcsvmEngine>()?;
    module.add_class::<pysad::models::midas::PyMidasEngine>()?;
    module.add_class::<pysad::models::fluxev::PyFluxEvEngine>()?;
    module.add_class::<pysad::models::denstream::PyDenStreamEngine>()?;
    module.add_class::<pysad::models::kitnet::PyKitNetEngine>()?;
    module.add_class::<pysad::models::absad::PyAbsadEngine>()?;
    module.add_class::<pysad::models::dilof::PyDilofEngine>()?;
    module.add_class::<pysad::models::milof::PyMilofEngine>()?;
    module.add_class::<pysad::models::thresh_leap::PyThreshLeapEngine>()?;
    module.add_class::<pysad::models::nets::PyNetsEngine>()?;
    module.add_class::<pysad::models::mcod::PyMcodEngine>()?;
    module.add_class::<pysad::models::cpod::PyCpodEngine>()?;
    module.add_class::<pysad::models::kelos::PyKelosEngine>()?;
    module.add_class::<pysad::models::stare::PyStareEngine>()?;
    module.add_class::<pysad::models::anyout::PyAnyOutEngine>()?;
    module.add_class::<pysad::models::approx_storm::PyApproxStormEngine>()?;
    module.add_class::<pysad::models::d3::PyD3Engine>()?;
    module.add_class::<pysad::models::online_kmeans::PyOnlineKMeansEngine>()?;
    module.add_class::<pysad::models::streaming_rhf::PyStreamingRhfEngine>()?;
    module.add_class::<pysad::models::rs_forest::PyRsForestEngine>()?;
    module.add_class::<pysad::models::memstream::PyMemStreamEngine>()?;
    module.add_class::<pysad::models::smart_sifter::PySmartSifterEngine>()?;
    module.add_class::<pysad::models::seasonal_esd::PySeasonalEsdEngine>()?;
    module.add_class::<pysad::models::htm::PyHtmEngine>()?;
    module.add_class::<pysad::models::inqmad::PyInqmadEngine>()?;
    module.add_class::<pysad::models::feedback_hst::PyFeedbackHstEngine>()?;
    module.add_class::<pysad::transforms::conformal::PyConformalEngine>()?;
    module.add_class::<pysad::transforms::drain::PyDrainEngine>()?;
    module.add_class::<pysad::transforms::one_shot_stl::PyOneShotStlEngine>()?;
    module.add_class::<pysad::transforms::postprocessors::PyAveragePostprocessorEngine>()?;
    module.add_class::<pysad::transforms::postprocessors::PyMaxPostprocessorEngine>()?;
    module.add_class::<pysad::transforms::postprocessors::PyZScorePostprocessorEngine>()?;
    module.add_class::<pysad::transforms::standard_scaler::PyStandardScalerEngine>()?;
    module.add_class::<pysad::statistics::adwin::PyAdwinEngine>()?;
    module.add_class::<pysad::statistics::ddm::PyDdmEngine>()?;
    module.add_class::<pysad::statistics::ddm::PyEddmEngine>()?;
    module.add_class::<pysad::statistics::page_hinkley::PyPageHinkleyEngine>()?;
    module.add_class::<pysad::statistics::metrics::PyTimeDecayedAurocEngine>()?;
    module.add_class::<pysad::statistics::metrics::PyWindowedAurocEngine>()?;
    module.add_function(wrap_pyfunction!(pysad::pipeline::fused_pipeline_fit_score, module)?)?;
    module.add_function(wrap_pyfunction!(pysad::pipeline::fused_pipeline_score, module)?)?;
    module.add_function(wrap_pyfunction!(pysad::pipeline::run_multi_stream_fit_score, module)?)?;
    module.add_function(wrap_pyfunction!(pysad::pipeline::fused_ensemble_fit_score_batch, module)?)?;
    module.add_function(wrap_pyfunction!(pysad::pipeline::fused_ensemble_score_batch, module)?)?;
    module.add_function(wrap_pyfunction!(pysad::pipeline::fused_drift_adaptive_run_segment, module)?)?;
    Ok(())
}
