pub mod c_api;
pub mod core;
pub mod models;
pub mod pipeline;
pub mod statistics;
pub mod transforms;

#[cfg(feature = "python")]
pub mod legacy;

#[cfg(feature = "python")]
use pyo3::prelude::*;

/// Define the `pysad_kernels` Python extension module.
#[cfg(feature = "python")]
#[pymodule]
fn pysad_kernels(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(legacy::loda_neg_log_densities, module)?)?;
    module.add_function(wrap_pyfunction!(legacy::streamkm_lloyd, module)?)?;
    module.add_function(wrap_pyfunction!(legacy::half_space_trees_path, module)?)?;
    module.add_function(wrap_pyfunction!(legacy::rrcf_route_to_leaf, module)?)?;
    module.add_function(wrap_pyfunction!(legacy::rrcf_codisp_sum, module)?)?;

    module.add_class::<models::loda::PyLodaEngine>()?;
    module.add_class::<models::half_space_trees::PyHalfSpaceTreesEngine>()?;
    module.add_class::<models::rrcf::PyRrcfEngine>()?;
    module.add_class::<models::stream_km_plusplus::PyStreamKmPlusPlusEngine>()?;
    module.add_class::<models::exact_storm::PyExactStormEngine>()?;
    module.add_class::<models::pewma::PyPewmaEngine>()?;
    module.add_class::<models::mad::PyMadEngine>()?;
    module.add_class::<models::sad::PySadEngine>()?;
    module.add_class::<models::knn_cad::PyKnnCadEngine>()?;
    module.add_class::<models::rs_hash::PyRsHashEngine>()?;
    module.add_class::<models::xstream::PyXStreamEngine>()?;
    module.add_class::<models::online_isolation_forest::PyOnlineIsolationForestEngine>()?;
    module.add_class::<models::damp::PyDampEngine>()?;
    module.add_class::<models::sand::PySandEngine>()?;
    module.add_class::<models::expose::PyExposeEngine>()?;
    module.add_class::<models::sdostream::PySdoStreamEngine>()?;
    module.add_class::<models::loop_detector::PyLoopEngine>()?;
    module.add_class::<models::teda::PyTedaEngine>()?;
    module.add_class::<models::mstream::PyMStreamEngine>()?;
    module.add_class::<models::incremental_lof::PyIncrementalLofEngine>()?;
    module.add_class::<models::online_ocsvm::PyOnlineOcsvmEngine>()?;
    module.add_class::<models::midas::PyMidasEngine>()?;
    module.add_class::<models::fluxev::PyFluxEvEngine>()?;
    module.add_class::<models::denstream::PyDenStreamEngine>()?;
    module.add_class::<models::kitnet::PyKitNetEngine>()?;
    module.add_class::<models::absad::PyAbsadEngine>()?;
    module.add_class::<models::dilof::PyDilofEngine>()?;
    module.add_class::<models::milof::PyMilofEngine>()?;
    module.add_class::<transforms::conformal::PyConformalEngine>()?;
    module.add_class::<transforms::drain::PyDrainEngine>()?;
    module.add_class::<transforms::one_shot_stl::PyOneShotStlEngine>()?;
    module.add_class::<transforms::postprocessors::PyAveragePostprocessorEngine>()?;
    module.add_class::<transforms::postprocessors::PyMaxPostprocessorEngine>()?;
    module.add_class::<transforms::postprocessors::PyZScorePostprocessorEngine>()?;
    module.add_class::<transforms::standard_scaler::PyStandardScalerEngine>()?;
    module.add_class::<statistics::adwin::PyAdwinEngine>()?;
    module.add_class::<statistics::ddm::PyDdmEngine>()?;
    module.add_class::<statistics::ddm::PyEddmEngine>()?;
    module.add_class::<statistics::page_hinkley::PyPageHinkleyEngine>()?;
    module.add_class::<statistics::metrics::PyTimeDecayedAurocEngine>()?;
    module.add_class::<statistics::metrics::PyWindowedAurocEngine>()?;
    module.add_function(wrap_pyfunction!(pipeline::fused_pipeline_fit_score, module)?)?;
    module.add_function(wrap_pyfunction!(pipeline::fused_pipeline_score, module)?)?;
    module.add_function(wrap_pyfunction!(pipeline::run_multi_stream_fit_score, module)?)?;
    module.add_function(wrap_pyfunction!(pipeline::fused_ensemble_fit_score_batch, module)?)?;
    module.add_function(wrap_pyfunction!(pipeline::fused_ensemble_score_batch, module)?)?;
    module.add_function(wrap_pyfunction!(pipeline::fused_drift_adaptive_run_segment, module)?)?;
    Ok(())
}
