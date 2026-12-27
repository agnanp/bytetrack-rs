use numpy::{PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::byte_tracker::{BYTETracker as RustBYTETracker, ByteTrackConfig, STrack as RustSTrack};

#[pyclass(name = "STrack")]
#[derive(Clone)]
pub struct PySTrack {
    inner: RustSTrack,
}

#[pymethods]
impl PySTrack {
    #[getter]
    fn track_id(&self) -> u64 {
        self.inner.track_id
    }

    #[getter]
    fn tlwh(&self) -> [f64; 4] {
        self.inner.tlwh()
    }

    #[getter]
    fn tlbr(&self) -> [f64; 4] {
        self.inner.tlbr()
    }

    #[getter]
    fn score(&self) -> f64 {
        self.inner.score
    }

    #[getter]
    fn frame_id(&self) -> usize {
        self.inner.frame_id
    }

    #[getter]
    fn is_activated(&self) -> bool {
        self.inner.is_activated
    }

    fn __repr__(&self) -> String {
        format!(
            "STrack(track_id={}, tlbr={:?}, score={:.3})",
            self.inner.track_id,
            self.inner.tlbr(),
            self.inner.score
        )
    }
}

#[pyclass(name = "BYTETracker")]
pub struct PyBYTETracker {
    inner: RustBYTETracker,
    dets_buf: Vec<[f64; 5]>,
}

#[pymethods]
impl PyBYTETracker {
    #[new]
    #[pyo3(signature = (track_thresh=0.5, track_buffer=30, match_thresh=0.8, frame_rate=30, mot20=false))]
    fn new(
        track_thresh: f64,
        track_buffer: usize,
        match_thresh: f64,
        frame_rate: usize,
        mot20: bool,
    ) -> PyResult<Self> {
        let config = ByteTrackConfig {
            track_thresh,
            track_buffer,
            match_thresh,
            frame_rate,
            mot20,
        };
        let inner = RustBYTETracker::try_new(config)
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        Ok(Self {
            inner,
            dets_buf: Vec::new(),
        })
    }

    #[pyo3(signature = (detections, img_info=None, img_size=None))]
    fn update(
        &mut self,
        detections: &Bound<'_, PyAny>,
        img_info: Option<(f64, f64)>,
        img_size: Option<(f64, f64)>,
    ) -> PyResult<Vec<PySTrack>> {
        extract_detections_into(detections, &mut self.dets_buf)?;
        let tracks = self.inner.update(&self.dets_buf, img_info, img_size);
        Ok(tracks.into_iter().map(|inner| PySTrack { inner }).collect())
    }
}

fn extract_array<T: numpy::Element + Copy + Into<f64>>(
    arr: &PyReadonlyArray2<'_, T>,
    out: &mut Vec<[f64; 5]>,
) -> PyResult<()> {
    let shape = arr.shape();
    if shape[1] != 5 {
        return Err(PyValueError::new_err(format!(
            "detections must have shape (N, 5), got ({}, {})",
            shape[0], shape[1]
        )));
    }
    out.reserve(shape[0]);
    if let Ok(slice) = arr.as_slice() {
        for chunk in slice.chunks_exact(5) {
            out.push([
                chunk[0].into(),
                chunk[1].into(),
                chunk[2].into(),
                chunk[3].into(),
                chunk[4].into(),
            ]);
        }
    } else {
        for row in arr.as_array().rows() {
            out.push([
                row[0].into(),
                row[1].into(),
                row[2].into(),
                row[3].into(),
                row[4].into(),
            ]);
        }
    }
    Ok(())
}

fn extract_detections_into(obj: &Bound<'_, PyAny>, out: &mut Vec<[f64; 5]>) -> PyResult<()> {
    out.clear();

    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        return extract_array(&arr, out);
    }

    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f32>>() {
        return extract_array(&arr, out);
    }

    Err(PyValueError::new_err(
        "detections must be a 2D float32 or float64 NumPy array of shape (N, 5)",
    ))
}

#[pymodule]
fn bytetrack_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBYTETracker>()?;
    m.add_class::<PySTrack>()?;
    Ok(())
}
