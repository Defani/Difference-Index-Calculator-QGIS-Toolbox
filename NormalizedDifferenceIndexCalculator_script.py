# -*- coding: utf-8 -*-
"""
NormalizedDifferenceIndexCalculator_script.py — Normalized Difference Index Calculator
Author   : Defani Arman Alfitriansyah
Date     : June 11, 2026
Version  : 1.0.0
GitHub   : https://github.com/Defani/Difference-Index-Calculator-QGIS-Toolbox
Compatible: QGIS 3.x (Processing Script — class-based)

Formula  : NDI = (Band A - Band B) / (Band A + Band B)

Supported indices (non-exhaustive):
  NDVI  — B_NIR, B_Red
  NDWI  — B_Green, B_NIR
  MNDWI — B_Green, B_SWIR
  NDBI  — B_SWIR, B_NIR
  NBR   — B_NIR, B_SWIR
  EVI-like, custom, etc.
"""

__author__  = "Defani Arman Alfitriansyah"
__date__    = "2026-06-11"
__version__ = "1.0.0"

import os
import tempfile

import numpy as np

from osgeo import gdal, osr

from qgis.PyQt.QtCore import QCoreApplication
from qgis.core import (
    QgsProcessing,
    QgsProcessingAlgorithm,
    QgsProcessingParameterRasterLayer,
    QgsProcessingParameterBand,
    QgsProcessingParameterString,
    QgsProcessingParameterEnum,
    QgsProcessingParameterRasterDestination,
    QgsProcessingOutputNumber,
    QgsProcessingException,
    QgsRasterLayer,
    QgsProject,
)

gdal.UseExceptions()


# ---------------------------------------------------------------------------
# Preset index definitions (Band A, Band B, display name)
# ---------------------------------------------------------------------------
PRESETS = [
    ("Custom (define bands below)", None, None),
    ("NDVI  — (NIR − Red) / (NIR + Red)",    None, None),
    ("NDWI  — (Green − NIR) / (Green + NIR)", None, None),
    ("MNDWI — (Green − SWIR) / (Green + SWIR)", None, None),
    ("NDBI  — (SWIR − NIR) / (SWIR + NIR)",  None, None),
    ("NBR   — (NIR − SWIR) / (NIR + SWIR)",  None, None),
    ("NDSI  — (Green − SWIR) / (Green + SWIR)", None, None),
]

PRESET_HINTS = {
    1: "NIR band → Band A  |  Red band → Band B",
    2: "Green band → Band A  |  NIR band → Band B",
    3: "Green band → Band A  |  SWIR band → Band B",
    4: "SWIR band → Band A  |  NIR band → Band B",
    5: "NIR band → Band A  |  SWIR band → Band B",
    6: "Green band → Band A  |  SWIR band → Band B",
}


# ---------------------------------------------------------------------------
# Utility: resample src_ds to match ref_ds resolution & extent (in-memory)
# ---------------------------------------------------------------------------
def _resample_to_reference(src_ds, ref_ds, resampling=gdal.GRA_Bilinear):
    """Return a new in-memory GDAL dataset with src resampled to ref grid."""

    ref_gt   = ref_ds.GetGeoTransform()
    ref_proj = ref_ds.GetProjection()
    ref_cols = ref_ds.RasterXSize
    ref_rows = ref_ds.RasterYSize

    mem_drv = gdal.GetDriverByName("MEM")
    dst_ds  = mem_drv.Create(
        "", ref_cols, ref_rows,
        src_ds.RasterCount,
        src_ds.GetRasterBand(1).DataType,
    )
    dst_ds.SetGeoTransform(ref_gt)
    dst_ds.SetProjection(ref_proj)

    # Fill nodata
    for b in range(1, src_ds.RasterCount + 1):
        dst_ds.GetRasterBand(b).Fill(np.nan)

    gdal.ReprojectImage(
        src_ds, dst_ds,
        src_ds.GetProjection(), ref_proj,
        resampling,
    )
    return dst_ds


# ---------------------------------------------------------------------------
# Utility: choose which of two rasters has finer pixel resolution
# ---------------------------------------------------------------------------
def _pixel_area(ds):
    gt = ds.GetGeoTransform()
    return abs(gt[1] * gt[5])          # |xres * yres|


class NormalizedDifferenceIndexCalculatorAlgorithm(QgsProcessingAlgorithm):

    # Parameter keys
    RASTER_A   = "RASTER_A"
    BAND_A     = "BAND_A"
    RASTER_B   = "RASTER_B"
    BAND_B     = "BAND_B"
    INDEX_NAME = "INDEX_NAME"
    PRESET     = "PRESET"
    OUTPUT     = "OUTPUT"

    # Output keys
    OUT_MIN    = "OUT_MIN"
    OUT_MAX    = "OUT_MAX"
    OUT_MEAN   = "OUT_MEAN"

    # -----------------------------------------------------------------------
    def name(self):
        return "normalizeddifferenceindexcalculator"

    def displayName(self):
        return "Normalized Difference Index Calculator"

    def group(self):
        return "Remote Sensing Tools"

    def groupId(self):
        return "remotesensingtools"

    def shortHelpString(self):
        return (
            "<b>Normalized Difference Index Calculator</b><br>"
            "<i>Author: Defani Arman Alfitriansyah &nbsp;|&nbsp; June 11, 2026</i><br><br>"
            "Calculates any normalized difference index using the formula:<br>"
            "<b>NDI = (Band A − Band B) / (Band A + Band B)</b><br><br>"
            "Common indices:<br>"
            "• <b>NDVI</b>  — (NIR − Red) / (NIR + Red)<br>"
            "• <b>NDWI</b>  — (Green − NIR) / (Green + NIR)<br>"
            "• <b>MNDWI</b> — (Green − SWIR) / (Green + SWIR)<br>"
            "• <b>NDBI</b>  — (SWIR − NIR) / (SWIR + NIR)<br>"
            "• <b>NBR</b>   — (NIR − SWIR) / (NIR + SWIR)<br><br>"
            "<u>Key features:</u><br>"
            "• Band A and Band B can come from <b>different raster files</b><br>"
            "• If resolutions differ, the coarser raster is automatically <b>resampled</b> "
            "to match the finer one (bilinear interpolation)<br>"
            "• If CRS differ, the secondary raster is <b>reprojected</b> to match<br>"
            "• Output values are clipped to <b>[−1, 1]</b> and NoData is set to <b>−9999</b><br>"
            "• Index name is used as the output layer name in QGIS<br><br>"
            "<u>Tip:</u> Use the <b>Preset Index</b> dropdown for a quick hint on which "
            "bands to assign to Band A and Band B."
        )

    def createInstance(self):
        return NormalizedDifferenceIndexCalculatorAlgorithm()

    def tr(self, string):
        return QCoreApplication.translate("NDICalculator", string)

    # -----------------------------------------------------------------------
    def initAlgorithm(self, config=None):

        # Preset selector (informational — helps user know which band goes where)
        self.addParameter(
            QgsProcessingParameterEnum(
                self.PRESET,
                self.tr("Preset Index (optional — for band assignment guidance)"),
                options=[p[0] for p in PRESETS],
                defaultValue=0,
                optional=True,
            )
        )

        # Band A
        self.addParameter(
            QgsProcessingParameterRasterLayer(
                self.RASTER_A,
                self.tr("Raster for Band A"),
            )
        )
        self.addParameter(
            QgsProcessingParameterBand(
                self.BAND_A,
                self.tr("Band A  (e.g. NIR for NDVI)"),
                parentLayerParameterName=self.RASTER_A,
                defaultValue=1,
            )
        )

        # Band B
        self.addParameter(
            QgsProcessingParameterRasterLayer(
                self.RASTER_B,
                self.tr("Raster for Band B  (can be the same file as Band A)"),
            )
        )
        self.addParameter(
            QgsProcessingParameterBand(
                self.BAND_B,
                self.tr("Band B  (e.g. Red for NDVI)"),
                parentLayerParameterName=self.RASTER_B,
                defaultValue=1,
            )
        )

        # Output index name → becomes the QGIS layer name
        self.addParameter(
            QgsProcessingParameterString(
                self.INDEX_NAME,
                self.tr("Output Index Name  (e.g. NDVI, NDWI, MyCustomIndex)"),
                defaultValue="NDVI",
            )
        )

        # Raster output
        self.addParameter(
            QgsProcessingParameterRasterDestination(
                self.OUTPUT,
                self.tr("Output Raster"),
            )
        )

        # Numeric outputs for quick stats
        self.addOutput(QgsProcessingOutputNumber(self.OUT_MIN,  self.tr("Minimum value")))
        self.addOutput(QgsProcessingOutputNumber(self.OUT_MAX,  self.tr("Maximum value")))
        self.addOutput(QgsProcessingOutputNumber(self.OUT_MEAN, self.tr("Mean value")))

    # -----------------------------------------------------------------------
    def processAlgorithm(self, parameters, context, feedback):

        # ---- Read parameters -----------------------------------------------
        raster_a_layer = self.parameterAsRasterLayer(parameters, self.RASTER_A, context)
        band_a         = self.parameterAsInt(parameters, self.BAND_A, context)
        raster_b_layer = self.parameterAsRasterLayer(parameters, self.RASTER_B, context)
        band_b         = self.parameterAsInt(parameters, self.BAND_B, context)
        index_name     = self.parameterAsString(parameters, self.INDEX_NAME, context).strip()
        preset_idx     = self.parameterAsEnum(parameters, self.PRESET, context)
        output_path    = self.parameterAsOutputLayer(parameters, self.OUTPUT, context)

        if not index_name:
            index_name = "NDI_Output"

        # Preset hint in the log
        if preset_idx > 0 and preset_idx in PRESET_HINTS:
            feedback.pushInfo(
                f"Preset hint: {PRESET_HINTS[preset_idx]}"
            )

        feedback.pushInfo(f"Index name  : {index_name}")
        feedback.pushInfo(f"Band A      : band {band_a} from '{raster_a_layer.name()}'")
        feedback.pushInfo(f"Band B      : band {band_b} from '{raster_b_layer.name()}'")

        # ---- Open with GDAL -----------------------------------------------
        ds_a = gdal.Open(raster_a_layer.source(), gdal.GA_ReadOnly)
        ds_b = gdal.Open(raster_b_layer.source(), gdal.GA_ReadOnly)

        if ds_a is None:
            raise QgsProcessingException(f"Cannot open raster A: {raster_a_layer.source()}")
        if ds_b is None:
            raise QgsProcessingException(f"Cannot open raster B: {raster_b_layer.source()}")

        # ---- Validate band indices -----------------------------------------
        if band_a < 1 or band_a > ds_a.RasterCount:
            raise QgsProcessingException(
                f"Band A index {band_a} is out of range. "
                f"Raster A has {ds_a.RasterCount} band(s)."
            )
        if band_b < 1 or band_b > ds_b.RasterCount:
            raise QgsProcessingException(
                f"Band B index {band_b} is out of range. "
                f"Raster B has {ds_b.RasterCount} band(s)."
            )

        # ---- Resolution / CRS handling ------------------------------------
        area_a = _pixel_area(ds_a)
        area_b = _pixel_area(ds_b)

        feedback.pushInfo(
            f"Pixel area A: {area_a:.6f}  |  Pixel area B: {area_b:.6f}"
        )

        same_crs = (ds_a.GetProjection() == ds_b.GetProjection())

        if abs(area_a - area_b) > 1e-12 or not same_crs:
            # Determine which is the finer (reference) grid
            if area_a <= area_b:
                ref_ds, src_ds = ds_a, ds_b
                resample_b = True
                feedback.pushInfo(
                    "Raster B has coarser resolution (or different CRS). "
                    "Resampling Band B → Band A grid (bilinear)."
                )
            else:
                ref_ds, src_ds = ds_b, ds_a
                resample_b = False
                feedback.pushInfo(
                    "Raster A has coarser resolution (or different CRS). "
                    "Resampling Band A → Band B grid (bilinear)."
                )

            resampled = _resample_to_reference(src_ds, ref_ds)

            if resample_b:
                ds_b_work = resampled
                ds_a_work = ds_a
            else:
                ds_a_work = resampled
                ds_b_work = ds_b
        else:
            feedback.pushInfo("Same resolution and CRS — no resampling needed.")
            ds_a_work = ds_a
            ds_b_work = ds_b

        # ---- Read arrays ---------------------------------------------------
        feedback.setProgress(20)
        if feedback.isCanceled():
            return {}

        rb_a = ds_a_work.GetRasterBand(band_a)
        rb_b = ds_b_work.GetRasterBand(band_b)

        nodata_a = rb_a.GetNoDataValue()
        nodata_b = rb_b.GetNoDataValue()

        arr_a = rb_a.ReadAsArray().astype(np.float64)
        arr_b = rb_b.ReadAsArray().astype(np.float64)

        feedback.setProgress(40)
        if feedback.isCanceled():
            return {}

        # Mask nodata
        mask = np.ones(arr_a.shape, dtype=bool)
        if nodata_a is not None:
            mask &= (arr_a != nodata_a)
        if nodata_b is not None:
            mask &= (arr_b != nodata_b)
        mask &= np.isfinite(arr_a) & np.isfinite(arr_b)

        # ---- Calculate NDI -------------------------------------------------
        NODATA_OUT = -9999.0
        ndi = np.full(arr_a.shape, NODATA_OUT, dtype=np.float64)

        denom = arr_a + arr_b
        valid = mask & (denom != 0)

        ndi[valid] = (arr_a[valid] - arr_b[valid]) / denom[valid]
        ndi[valid] = np.clip(ndi[valid], -1.0, 1.0)

        feedback.setProgress(65)
        if feedback.isCanceled():
            return {}

        # ---- Statistics ----------------------------------------------------
        valid_vals = ndi[valid]
        if valid_vals.size > 0:
            v_min  = float(np.min(valid_vals))
            v_max  = float(np.max(valid_vals))
            v_mean = float(np.mean(valid_vals))
        else:
            v_min = v_max = v_mean = float("nan")

        feedback.pushInfo(f"Result  min : {v_min:.6f}")
        feedback.pushInfo(f"Result  max : {v_max:.6f}")
        feedback.pushInfo(f"Result mean : {v_mean:.6f}")

        # ---- Write output GeoTIFF -----------------------------------------
        ref_gt   = ds_a_work.GetGeoTransform()
        ref_proj = ds_a_work.GetProjection()
        rows, cols = ndi.shape

        driver = gdal.GetDriverByName("GTiff")
        out_ds = driver.Create(
            output_path, cols, rows, 1, gdal.GDT_Float32,
            options=["COMPRESS=LZW", "TILED=YES", "BIGTIFF=IF_SAFER"],
        )
        out_ds.SetGeoTransform(ref_gt)
        out_ds.SetProjection(ref_proj)

        out_band = out_ds.GetRasterBand(1)
        out_band.SetNoDataValue(NODATA_OUT)
        out_band.WriteArray(ndi.astype(np.float32))
        out_band.SetDescription(index_name)
        out_band.FlushCache()
        out_ds.FlushCache()
        out_ds = None          # close / flush

        feedback.setProgress(90)

        # ---- Load into QGIS with index name as layer name -----------------
        result_layer = QgsRasterLayer(output_path, index_name)
        if result_layer.isValid():
            QgsProject.instance().addMapLayer(result_layer)
            feedback.pushInfo(f"✔ Layer '{index_name}' added to QGIS.")
        else:
            feedback.pushWarning("Output raster created but could not be loaded into QGIS.")

        feedback.setProgress(100)
        feedback.pushInfo(
            f"✔ Done! '{index_name}' saved to: {output_path}"
        )

        return {
            self.OUTPUT:   output_path,
            self.OUT_MIN:  v_min,
            self.OUT_MAX:  v_max,
            self.OUT_MEAN: v_mean,
        }
