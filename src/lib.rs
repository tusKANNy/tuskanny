//! The native module of the `tuskanny` Python package. It compiles kANNolo, Seismic and TACHIOM
//! into one library. The three libraries therefore share one Vectorium, and Seismic and TACHIOM
//! indexes can be the first stages of kANNolo indexes.
//!
//! The Python package (`python/tuskanny`) holds the Python layer of each library as
//! `tuskanny.kannolo`, `tuskanny.seismic` and `tuskanny.tachiom`. `scripts/sync_python.sh` copies
//! these layers, and they run on top of the native modules defined here.

use kannolo::pylib::ComposedIndex;
use kannolo::pylib::extension::{ComponentType, register_external_first_stage};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

mod first_stage;

use first_stage::{adapter, seismic_stage, tachiom_stage};

/// The single-stage kANNolo index whose first stage is `obj`, a Seismic or TACHIOM index. The
/// kANNolo index shares the underlying index with `obj` and does not copy it. `tuskanny` registers
/// this function with `kannolo.register_first_stage`, so `kannolo.compose` takes these objects
/// directly.
#[pyfunction]
fn _first_stage(obj: &Bound<'_, PyAny>) -> PyResult<ComposedIndex> {
    use seismic::pylib as s;

    if let Ok(o) = obj.cast::<s::SeismicIndex>() {
        let index = adapter(o.borrow().shared_index());
        return ComposedIndex::from_external(
            index,
            seismic_stage("SeismicIndex", ComponentType::U16),
        );
    }
    if let Ok(o) = obj.cast::<s::SeismicIndexLV>() {
        let index = adapter(o.borrow().shared_index());
        return ComposedIndex::from_external(
            index,
            seismic_stage("SeismicIndexLV", ComponentType::U32),
        );
    }
    if let Ok(o) = obj.cast::<s::SeismicIndexRaw>() {
        let index = adapter(o.borrow().shared_index());
        return ComposedIndex::from_external(
            index,
            seismic_stage("SeismicIndexRaw", ComponentType::U16),
        );
    }
    if let Ok(o) = obj.cast::<s::SeismicIndexRawLV>() {
        let index = adapter(o.borrow().shared_index());
        return ComposedIndex::from_external(
            index,
            seismic_stage("SeismicIndexRawLV", ComponentType::U32),
        );
    }
    if let Ok(o) = obj.cast::<s::SeismicIndexDotPacking8>() {
        let index = adapter(o.borrow().shared_index());
        return ComposedIndex::from_external(
            index,
            seismic_stage("SeismicIndexDotPacking8", ComponentType::U16),
        );
    }
    if let Ok(o) = obj.cast::<tachiom::python::PyTachiom>() {
        let index = adapter(o.borrow().shared_index());
        return ComposedIndex::from_external(index, tachiom_stage());
    }
    Err(PyTypeError::new_err(format!(
        "{} cannot be a kANNolo first stage",
        obj.get_type().name()?
    )))
}

/// Adds `name`, filled by `init`, as a submodule of `parent`.
fn submodule(
    parent: &Bound<'_, PyModule>,
    name: &str,
    init: impl FnOnce(&Bound<'_, PyModule>) -> PyResult<()>,
) -> PyResult<()> {
    let module = PyModule::new(parent.py(), name)?;
    init(&module)?;
    parent.add_submodule(&module)
}

#[pymodule]
fn _tuskanny(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // The native module of each library, under the name its Python layer imports.
    submodule(m, "_kannolo", kannolo::kannolo)?;
    submodule(m, "_seismic", seismic::seismic)?;
    submodule(m, "_tachiom", tachiom::python::tachiom)?;

    register_external_first_stage(first_stage::SEISMIC, first_stage::load_seismic);
    register_external_first_stage(first_stage::TACHIOM, first_stage::load_tachiom);
    m.add_function(wrap_pyfunction!(_first_stage, m)?)?;
    Ok(())
}
