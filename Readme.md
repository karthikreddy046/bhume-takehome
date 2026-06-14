# BhuMe Take-Home Assignment

## Problem Statement

The goal of this project is to correct misaligned cadastral boundaries using satellite imagery.

The official parcel boundaries already exist in `input.geojson`, but due to historical surveying methods and georeferencing errors, many plots are displaced from their actual locations on the ground.

Initially, I thought of this as an image segmentation problem. But after exploring the data, I realized the official boundaries are already available and are often only misplaced. So instead of predicting entirely new boundaries, I reframed the task as:

> **"Where should this existing boundary actually be?"**

This changed the problem from an ML prediction problem to a geospatial alignment problem.

---

## Dataset

The dataset consists of:

* **input.geojson**

  * Official cadastral boundaries.
  * Contains plot geometries and metadata.

* **imagery.tif**

  * Satellite imagery of the village.
  * Serves as the primary source of ground truth.

* **boundaries.tif**

  * Pre-computed field-boundary raster.
  * Used as an additional signal for alignment.

* **example_truths.geojson**

  * A small set of manually corrected plots.
  * Used as reference points to estimate village-wide and local shifts.

---

## Initial Observations

My first experiment was to compare the centroids of official plots and example truths.

I observed:

* Most plots exhibit a similar directional displacement.
* The village generally has a coherent georeferencing drift.
* However, the shift is not perfectly constant across the village.
* Nearby plots tend to have similar offsets.

This suggested:

* A single global shift may be a good starting point.
* Local corrections are necessary for higher accuracy.

---

## Approach

The solution follows a hierarchical alignment pipeline:

### Step 1: Compute Example Truth Shifts

For every plot available in `example_truths.geojson`:

```text
dx = truth_x - official_x

dy = truth_y - official_y
```

These shifts become control points for the village.

---

### Step 2: Global Shift Estimation

I first compute:

* Median dx
* Median dy

This gives a rough estimate of village-wide drift.

I also compute:

* Standard deviation of dx
* Standard deviation of dy

to understand whether the shift is globally consistent.

---

### Step 3: Local Shift using IDW

A single global shift is often insufficient.

So I use:

**Inverse Distance Weighting (IDW)**

Nearby truth plots contribute more to the shift estimate than distant plots.

This produces:

```text
Plot A

↓

(dxA,dyA)


Plot B

↓

(dxB,dyB)


Plot C

↓

(dxC,dyC)
```

instead of using one shift for the entire village.

---

### Step 4: Image-based Local Refinement

The IDW estimate acts as an initial guess.

For every plot:

1. Extract a local image patch.
2. Compute image edges using Sobel filters.
3. Convert the official polygon into a thin boundary ring.
4. Perform FFT-based cross correlation between:

* Polygon boundary
* Satellite image edges
* boundaries.tif

The correlation peak provides:

```text
(dx,dy)
```

which maximizes boundary alignment.

---

### Step 5: Confidence Estimation

Every correction is assigned a confidence score.

The confidence combines:

* Correlation Signal-to-Noise Ratio (SNR)
* Area consistency
* Shift magnitude
* Edge strength

Low confidence:

```text
↓

Flag plot
```

High confidence:

```text
↓

Correct plot
```

This ensures the algorithm remains conservative and avoids over-correcting uncertain cases.

---

## Results

For Vadnerbhairav:

* Median IoU:

```text
0.911
```

* Official Median IoU:

```text
0.612
```

* Improvement:

```text
+0.242
```

* Accuracy (IoU ≥ 0.5):

```text
100%
```

* Confidence Calibration:

```text
0.83
```

The method substantially improves boundary placement while maintaining reliable confidence estimates.

---

## Limitations

The current approach primarily addresses:

✅ Placement Errors

where:

* Official shape is approximately correct.
* Only the position is incorrect.

The approach does **not explicitly correct:**

❌ Major Shape Errors

where:

* Official polygon geometry differs significantly from the actual field.

Such plots are conservatively flagged instead of being aggressively modified.

Future improvements may include:

* Active Contours (Snakes)
* Polygon Edge Snapping
* Elastic Registration
* Shape Matching
* Thin Plate Spline deformation

---

## Repository Structure

```text
solve.py

data/

├── vadnerbhairav/

│   ├── input.geojson

│   ├── imagery.tif

│   ├── boundaries.tif

│   ├── example_truths.geojson

│   └── predictions.geojson


transcripts/

README.md
```

---

## Final Thoughts

I intentionally chose an explainable and conservative solution rather than a heavy machine learning approach.

The focus of this project was:

* Understanding the geometry of the error.
* Estimating local shifts reliably.
* Using image evidence for refinement.
* Knowing when **not** to make a correction.

In short:

> Predicting a new boundary is difficult.

> Finding where an existing boundary actually belongs is often enough.
