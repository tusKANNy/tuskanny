//! Seismic and TACHIOM indexes as first stages of kANNolo indexes.
//!
//! Each index type implements [`FirstStage`]. [`Adapter`] turns any `FirstStage` into kANNolo's
//! [`AnyIndex`], so `kannolo.compose` can add rescoring stages to it. The adapter and the Python
//! object it comes from share the index through an `Arc`, so the index is never copied.
//!
//! A composed index saved with `kannolo.Index.save` records its first stage as an external stage
//! (`"seismic"` or `"tachiom"`) with the parameters below. The loaders registered here read it
//! back.

use std::io::{Read, Write};
use std::sync::Arc;

use half::f16;
use kannolo::pylib::extension::{
    AnyIndex, ComponentType, ExternalStageConfig, Metric, MultiVecFormat, Queries, QueryFormat,
    Representation, SearchArgs, SearchResults, SparseFormat, pack, read_payload, run_queries,
    write_payload,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use vectorium::core::index::{Index, IndexStats};
use vectorium::distances::{Distance, DotProduct};
use vectorium::{
    DotPacking8U16ScalarU8Dataset, ScalarSparseQuantizer, SpaceUsage, SparseDataset, VectorId,
};

fn value_err(msg: impl Into<String>) -> PyErr {
    PyValueError::new_err(msg.into())
}

/// The operations kANNolo calls on an external index: search, sizes and serialization.
pub(crate) trait FirstStage: Send + Sync + Sized + 'static {
    /// How kANNolo's query batches are converted to this index's queries.
    type Format: QueryFormat;
    type Params: Sync;
    type Distance: Distance + From<f32>;

    /// The search parameters from `Index.search(first_stage_params=...)`.
    fn params(json: Option<&Value>) -> PyResult<Self::Params>;
    fn search_one(
        &self,
        query: <Self::Format as QueryFormat>::View<'_>,
        k: usize,
        params: &Self::Params,
    ) -> Vec<(f32, VectorId)>;
    fn n_elements(&self) -> usize;
    fn dim(&self) -> usize;
    fn space_usage_bytes(&self) -> usize;
    /// Writes the index; [`FirstStage::read`] must consume exactly these bytes.
    fn write(&self, writer: &mut dyn Write) -> Result<(), String>;
    fn read(reader: &mut dyn Read) -> Result<Self, String>;
}

/// A [`FirstStage`] as a kANNolo index ([`AnyIndex`]).
pub(crate) struct Adapter<I> {
    index: Arc<I>,
}

impl<I: FirstStage> AnyIndex for Adapter<I> {
    fn search(
        &self,
        queries: &Queries<'_>,
        k: usize,
        args: &SearchArgs,
        num_threads: usize,
    ) -> PyResult<SearchResults> {
        if k == 0 {
            return Err(value_err("k must be at least 1"));
        }
        let params = I::params(args.first_stage_params.as_ref())?;
        let converted = I::Format::convert(queries, self.index.dim())?;
        let per_query = run_queries(I::Format::len(&converted), num_threads, |i| {
            self.index
                .search_one(I::Format::view(&converted, i), k, &params)
        })?;
        Ok(pack(per_query, k))
    }

    fn within_relaxation(&self, d: f32, threshold: f32, alpha: f32) -> bool {
        I::Distance::from(d).is_within_relaxation(&I::Distance::from(threshold), alpha)
    }

    fn n_elements(&self) -> usize {
        self.index.n_elements()
    }

    fn dim(&self) -> usize {
        self.index.dim()
    }

    fn space_usage_bytes(&self) -> usize {
        self.index.space_usage_bytes()
    }

    fn write_payload(&self, writer: &mut dyn Write) -> Result<(), String> {
        self.index.write(writer)
    }
}

/// Wraps the shared `index` as a kANNolo first stage.
pub(crate) fn adapter<I: FirstStage>(index: Arc<I>) -> Arc<dyn AnyIndex> {
    Arc::new(Adapter { index })
}

fn load<I: FirstStage>(reader: &mut dyn Read) -> PyResult<Box<dyn AnyIndex>> {
    let index = I::read(reader).map_err(value_err)?;
    Ok(Box::new(Adapter {
        index: Arc::new(index),
    }))
}

/// Search parameters with defaults: the keys of `json` override the fields of `P::default()`.
/// A key that is not a field is an error.
fn params_with_defaults<P>(json: Option<&Value>, what: &str) -> PyResult<P>
where
    P: Default + Serialize + DeserializeOwned,
{
    let Some(json) = json else {
        return Ok(P::default());
    };
    let given = json
        .as_object()
        .ok_or_else(|| value_err(format!("first_stage_params of {what} must be a dict")))?;
    let mut merged = serde_json::to_value(P::default()).expect("search parameters serialize");
    let fields = merged
        .as_object_mut()
        .expect("search parameters are a struct");
    for (key, value) in given {
        if !fields.contains_key(key) {
            let mut known: Vec<&String> = fields.keys().collect();
            known.sort();
            return Err(value_err(format!(
                "{what} has no search parameter {key:?}; it takes {known:?}"
            )));
        }
        fields.insert(key.clone(), value.clone());
    }
    serde_json::from_value(merged).map_err(|e| value_err(format!("first_stage_params: {e}")))
}

// ----------------------------------------------------------------------------- Seismic

/// The forward index of Seismic's Python indexes: `f16` values, `C` components.
type SeismicDataset<C> = SparseDataset<ScalarSparseQuantizer<C, f32, f16, DotProduct>>;

pub(crate) type SeismicIndex = seismic::SeismicIndex<SeismicDataset<u16>>;
pub(crate) type SeismicIndexLv = seismic::SeismicIndex<SeismicDataset<u32>>;
pub(crate) type SeismicIndexRaw = seismic::InvertedIndexBase<SeismicDataset<u16>>;
pub(crate) type SeismicIndexRawLv = seismic::InvertedIndexBase<SeismicDataset<u32>>;
pub(crate) type SeismicIndexDotPacking8 = seismic::SeismicIndex<DotPacking8U16ScalarU8Dataset>;

macro_rules! seismic_first_stage {
    ($ty:ty, $component:ty) => {
        impl FirstStage for $ty {
            type Format = SparseFormat<$component>;
            type Params = seismic::SearchParams;
            type Distance = DotProduct;

            fn params(json: Option<&Value>) -> PyResult<seismic::SearchParams> {
                params_with_defaults(json, "a Seismic first stage")
            }

            fn search_one(
                &self,
                query: <Self::Format as QueryFormat>::View<'_>,
                k: usize,
                params: &seismic::SearchParams,
            ) -> Vec<(f32, VectorId)> {
                Index::search(self, query, k, params)
                    .into_iter()
                    .map(|s| (s.distance.distance(), s.vector))
                    .collect()
            }

            fn n_elements(&self) -> usize {
                IndexStats::n_elements(self)
            }

            fn dim(&self) -> usize {
                IndexStats::dim(self)
            }

            fn space_usage_bytes(&self) -> usize {
                SpaceUsage::space_usage_bytes(self)
            }

            fn write(&self, writer: &mut dyn Write) -> Result<(), String> {
                write_payload(self, writer)
            }

            fn read(reader: &mut dyn Read) -> Result<Self, String> {
                read_payload(reader)
            }
        }
    };
}

seismic_first_stage!(SeismicIndex, u16);
seismic_first_stage!(SeismicIndexLv, u32);
seismic_first_stage!(SeismicIndexRaw, u16);
seismic_first_stage!(SeismicIndexRawLv, u32);
seismic_first_stage!(SeismicIndexDotPacking8, u16);

pub(crate) const SEISMIC: &str = "seismic";

/// The spec of a Seismic first stage whose Python class is `class`.
pub(crate) fn seismic_stage(class: &str, component_type: ComponentType) -> ExternalStageConfig {
    ExternalStageConfig {
        external: SEISMIC.into(),
        representation: Representation::Sparse,
        metric: Metric::Ip,
        component_type: Some(component_type),
        params: json!({ "class": class }),
    }
}

/// Reads back a Seismic first stage of the class recorded in its spec.
pub(crate) fn load_seismic(
    reader: &mut dyn Read,
    stage: &ExternalStageConfig,
) -> PyResult<Box<dyn AnyIndex>> {
    let class = stage
        .params
        .get("class")
        .and_then(Value::as_str)
        .unwrap_or_default();
    match class {
        "SeismicIndex" => load::<SeismicIndex>(reader),
        "SeismicIndexLV" => load::<SeismicIndexLv>(reader),
        "SeismicIndexRaw" => load::<SeismicIndexRaw>(reader),
        "SeismicIndexRawLV" => load::<SeismicIndexRawLv>(reader),
        "SeismicIndexDotPacking8" => load::<SeismicIndexDotPacking8>(reader),
        other => Err(value_err(format!(
            "unknown Seismic first stage class {other:?}"
        ))),
    }
}

// ----------------------------------------------------------------------------- TACHIOM

pub(crate) type Tachiom = tachiom::tachiom::Tachiom<{ tachiom::python::M_FIXED }>;

/// The keyword arguments of `tachiom.Tachiom.search`, with the same names and defaults. `ef_search`
/// defaults to `1.5 * k_centroids`; `alpha` defaults to 0.45, and `None` (JSON `null`) disables it.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TachiomParams {
    #[serde(default = "default_k_centroids")]
    k_centroids: usize,
    #[serde(default = "default_k_docs_to_score")]
    k_docs_to_score: usize,
    #[serde(default)]
    ef_search: Option<usize>,
    #[serde(default = "default_alpha")]
    alpha: Option<f32>,
    #[serde(default)]
    beta: Option<usize>,
    #[serde(default)]
    lambda_: Option<f32>,
}

fn default_k_centroids() -> usize {
    20
}

fn default_k_docs_to_score() -> usize {
    500
}

fn default_alpha() -> Option<f32> {
    Some(0.45)
}

/// Counts the bytes written to it.
struct ByteCount(u64);

impl Write for ByteCount {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0 += buf.len() as u64;
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl FirstStage for Tachiom {
    type Format = MultiVecFormat;
    type Params = tachiom::tachiom::TachiomSearchParams;
    type Distance = DotProduct;

    fn params(json: Option<&Value>) -> PyResult<Self::Params> {
        let given = json.cloned().unwrap_or_else(|| json!({}));
        let p: TachiomParams = serde_json::from_value(given)
            .map_err(|e| value_err(format!("first_stage_params of a TACHIOM first stage: {e}")))?;
        Ok(tachiom::tachiom::TachiomSearchParams {
            k_centroids: p.k_centroids,
            k_docs_to_score: p.k_docs_to_score,
            ef_search: p
                .ef_search
                .unwrap_or_else(|| ((p.k_centroids as f64) * 1.5).round() as usize),
            alpha: p.alpha,
            beta: p.beta,
            lambda: p.lambda_,
        })
    }

    fn search_one(
        &self,
        query: <Self::Format as QueryFormat>::View<'_>,
        k: usize,
        params: &Self::Params,
    ) -> Vec<(f32, VectorId)> {
        Index::search(self, query, k, params)
            .into_iter()
            .map(|s| (s.distance.distance(), s.vector))
            .collect()
    }

    fn n_elements(&self) -> usize {
        IndexStats::n_elements(self)
    }

    fn dim(&self) -> usize {
        IndexStats::dim(self)
    }

    fn space_usage_bytes(&self) -> usize {
        let (centroids, lists, offsets, residuals) = self.space_usage_components();
        centroids + lists + offsets + residuals
    }

    /// TACHIOM reads an index of known length, so the payload stores the length first and then the
    /// index.
    fn write(&self, writer: &mut dyn Write) -> Result<(), String> {
        let mut count = ByteCount(0);
        self.write_to(&mut count).map_err(|e| format!("{e:?}"))?;
        writer
            .write_all(&count.0.to_le_bytes())
            .map_err(|e| e.to_string())?;
        self.write_to(writer).map_err(|e| format!("{e:?}"))
    }

    fn read(reader: &mut dyn Read) -> Result<Self, String> {
        let mut len = [0u8; 8];
        reader.read_exact(&mut len).map_err(|e| e.to_string())?;
        Tachiom::read_from(reader, u64::from_le_bytes(len)).map_err(|e| format!("{e:?}"))
    }
}

pub(crate) const TACHIOM: &str = "tachiom";

pub(crate) fn tachiom_stage() -> ExternalStageConfig {
    ExternalStageConfig {
        external: TACHIOM.into(),
        representation: Representation::Multivector,
        metric: Metric::Maxsim,
        component_type: None,
        params: json!({ "m": tachiom::python::M_FIXED }),
    }
}

pub(crate) fn load_tachiom(
    reader: &mut dyn Read,
    stage: &ExternalStageConfig,
) -> PyResult<Box<dyn AnyIndex>> {
    let m = stage.params.get("m").and_then(Value::as_u64);
    if m != Some(tachiom::python::M_FIXED as u64) {
        return Err(value_err(format!(
            "this TACHIOM first stage has m={m:?}, but this build reads m={}",
            tachiom::python::M_FIXED
        )));
    }
    load::<Tachiom>(reader)
}
