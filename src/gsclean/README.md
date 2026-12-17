# Gaussian Model Cleaning Pipeline

This repository contains a set of scripts for cleaning 3D Gaussian Splatting
(3DGS) models, organized as two pipelines plus a few utility tools.

## Pipelines

| Pipeline | Entry point | Use case |
| --- | --- | --- |
| Mask-based single-object cleaning | `run_cleaning.py` | One foreground object, mask images available |
| YOLO-bbox multi-object segmentation | `run_cleaning_bbox.py` | Multiple objects tracked via YOLO labels |
| Fragment PLY merging | `merge.py` | Post-step that merges fragmented per-object PLYs |
| **Point-cloud cleaning** | `run_cleaning_points.py` | Same mask pipeline, but the input is a point cloud (PLY / COLMAP / VGGT npz) instead of a 3DGS ellipsoid PLY |
| **Pole / tower line fitting** | `fit_line.py` | Fits a straight line to the cleaned cloud and reports the ground-referenced tilt angle |
| **Cable-to-tree clearance** | `fit_cable_3d.py` + `cable_clearance.py` | Shortest distance (m) between a cable and a tree; cables reconstructed from the mask + camera poses, trees from the point cloud |
| **Cable visual hull** | `cable_hull.py` | The mask → a multi-view-consistent *synthetic* point cloud (no direction prior); also reports whether that hull is geometrically usable |

A second-pass DBSCAN denoiser (`cleanply.py`) can be plugged into either
cleaning pipeline.

Runnable regression checks for the clearance pipeline live in
[`regression/`](regression/) (`bash regression/run_all.sh`).

## Prerequisites

Install dependencies (covers everything in the repo):

```bash
pip install -r requirements.txt
```

## Pipeline 1 — Mask-based single-object cleaning (`run_cleaning.py`)

This script `run_cleaning.py` orchestrates the full four-step cleaning flow:

1. **Binarize mask** — convert raw mask images to pure black/white binaries.
2. **Resize** — match mask size to the COLMAP `images` resolution.
3. **First filter** — project 3D points to 2D and keep only those inside masks.
4. **Second filter** — DBSCAN clustering to remove outlier floater points.

### Basic usage

```bash
python run_cleaning.py \
    --mask_input  <path/to/raw/masks> \
    --colmap_images <path/to/colmap/images> \
    --ply_file    <path/to/source.ply> \
    --cameras_json <path/to/cameras.json>
```

### Full parameters

```
--mask_input       Source mask folder (required)
--colmap_images    COLMAP images folder (required)
--ply_file         Source 3DGS PLY file (required)
--cameras_json     cameras.json file (required)
--output_dir       Output directory (default ./output)
--threshold        Binarization threshold (default 127)
--invert           Invert mask colors (swap black/white)
--workers          Number of parallel workers (default 8)
--clean_gs_threshold  First-pass threshold (default 0.5)
--eps              DBSCAN radius (default 0.2)
--min_points       DBSCAN min cluster size (default 20)
--top_k            Keep the K largest clusters (default 1)
```

### Example

```bash
python run_cleaning.py \
    --mask_input ./original_masks \
    --colmap_images ./colmap/images \
    --ply_file ./original_model.ply \
    --cameras_json ./cameras.json \
    --output_dir ./cleaned_result \
    --threshold 127 \
    --workers 12 \
    --clean_gs_threshold 0.6 \
    --eps 0.3 \
    --min_points 30
```

### Output

- `binary_masks/` — binarized mask images
- `resized_masks/` — mask images resized to camera resolution
- `first_cleaned.ply` — model after the first pass (mask projection)
- `final_cleaned.ply` — final model after DBSCAN denoising

### Step-by-step

1. **Binarize mask** — uses `process_mask.py`. `--threshold` controls the
   binarization cutoff; `--invert` swaps black and white.
2. **Resize** — uses `resize_data.py`. Automatically detects the COLMAP
   image size and resizes the masks to match.
3. **First filter** — uses `clean_gs.py`. Projects each 3D point to 2D and
   keeps only the points that fall inside the corresponding mask.
4. **Second filter** — uses `cleanply.py`. Runs DBSCAN clustering and
   retains the largest connected component.

### Notes

1. Make sure mask filenames correspond to COLMAP image filenames.
2. For different scenes, you may need to tune `--eps` and `--min_points`.
3. Test on a small subset first, then run on the full dataset.
4. Increase `--workers` for large datasets to speed up processing.

---

## Pipeline 2 — YOLO-bbox multi-object segmentation (`run_cleaning_bbox.py`)

Splits a 3DGS scene into one PLY per tracked object by projecting 3D points
into 2D YOLO bounding boxes. An optional `--clean_ply` flag enables a
DBSCAN second-pass denoiser on each per-object PLY.

```bash
python run_cleaning_bbox.py \
    --ply  <path/to/point_cloud.ply> \
    --cameras <path/to/cameras.json> \
    --bbox_dir <path/to/labels> \
    --output_dir ./out [--clean_ply]
```

Output layout:

```
out/
├── pass1/   object<id>.ply   # first pass: bbox projection split
└── pass2/   object<id>.ply   # second pass: DBSCAN-denoised (if --clean_ply)
```

The YOLO label format is `classid x_center y_center width height id` with
normalized coordinates. Use `--class_ids` to filter by classid; the `id`
column always participates in object naming.

---

## Pipeline 3 — Merge fragmented object PLYs (`merge.py`)

After `run_cleaning_bbox.py`, `pass1/` and `pass2/` may contain many
"fragment" PLYs of the same physical object (caused by tracker drops,
occlusions, or bbox jitter). `merge.py` groups them by 3D AABB Jaccard
IoU and concatenates each group into a single PLY, preserving all 62
3DGS attributes (xyz, normals, f_dc, f_rest_0..44, opacity, scale, rot).

```bash
python3 merge.py \
    --input_dir   ./out/pass2/ \
    --output_dir  ./out/merged/
```

Output naming:

- `merged_<group>_<id1>_<id2>...ply` — a group of merged PLYs
- `object<id>.ply` — a singleton (no overlap with any other PLY)

Parameters: `--iou_threshold` (default 0.5), `--no_copy_singles`,
`--log_level`. The script refuses to write into `--input_dir` to prevent
clobbering the originals. Transitive overlaps (A↔B↔C) are merged into one
group via Union-Find.

---

## Pipeline 4 — Point-cloud cleaning (`run_cleaning_points.py`)

Same four-step principle as Pipeline 1 (resize mask → binarize → 2D projection
filter → DBSCAN), but the input is an ordinary **point cloud** instead of a 3DGS
ellipsoid PLY, and the output keeps the point cloud's own attributes.

| | 3DGS pipeline | Point-cloud pipeline |
| --- | --- | --- |
| Input | `point_cloud.ply` (62 ellipsoid attributes) | `.ply` / COLMAP `sparse/0` / `.xyz` |
| Mask filter | `clean_gs.py` | `clean_points.py` |
| DBSCAN | `cleanply.py` (open3d) | `cleanply.py` if open3d is available, otherwise the scipy fallback in `dbscan_fallback.py` |
| Output | 3DGS PLY | point-cloud PLY (all original vertex properties preserved) and/or a cleaned COLMAP model |

### Usage

```bash
python run_cleaning_points.py \
    --mask_input   <path/to/raw/masks> \
    --points       <path/to/cloud.ply> \
    --cameras_json <path/to/cameras.json> \
    --output_dir   ./out
```

With a COLMAP sparse model as input (the model is also re-written with the
surviving points, and `images` are re-indexed so the model stays valid):

```bash
python run_cleaning_points.py \
    --mask_input   ./masks \
    --colmap_model ./sparse/0 \
    --cameras_json ./cameras.json \
    --output_dir   ./out \
    --output_model ./sparse_clean
```

### Input directly from a VGGT `predictions.npz`

Feed-forward reconstructions (VGGT / VGGT-Ω) already carry the camera poses and
a dense point cloud, so the COLMAP round-trip can be skipped entirely:

```bash
python run_cleaning_points.py \
    --mask_input   ./masks \
    --vggt_npz     ./predictions.npz \
    --images_dir   ./images \
    --output_dir   ./out
```

The tool then writes `<output_dir>/cameras.json` and `<output_dir>/vggt_points.ply`
itself and runs the usual four steps on them.

Why COLMAP is not needed: the cleaning only needs **points + cameras**. The
COLMAP model's track / triangulation never takes part in the scoring — it is
just one source of `cameras.json` (`cameras_from_colmap_model` merely
re-expresses COLMAP data in the `cameras.json` schema).

| Parameter | Default | Meaning |
| --- | --- | --- |
| `--vggt_npz` | — | VGGT `predictions.npz` (mutually exclusive with `--points` / `--colmap_model`) |
| `--images_dir` | — | original images: supplies the per-frame file names and the original resolution. The file count must equal the number of npz frames |
| `--orig_width` / `--orig_height` | — | set the original resolution manually (both or neither) |
| `--npz_conf_thresh` | 2.0 | `depth_conf` cutoff (the field's floor is 1.0; 3.0 keeps < 5 % of the pixels) |
| `--npz_stride` | 2 | sampling stride on the VGGT grid (1 = every pixel) |
| `--npz_voxel_size` | 0 | > 0 fuses points per voxel (highest-confidence observation wins); 0 keeps every observation |
| `--npz_image_resolution` / `--npz_patch_size` | 512 / 16 | must match the values used when VGGT ran |

**Resolution.** `cameras.json` is written at the *original* image resolution
when it is known (`--images_dir` or `--orig_width/--orig_height`); otherwise it
falls back to the npz's preprocessed resolution (e.g. 592×448), in which case
the intrinsics stay untouched. The preprocessed resolution has a smaller
projection error (~2 px instead of ~16 px at 5280 px wide) but the masks are
downsampled along with it.

**Self-check.** Before the pipeline starts, every frame's own points are
projected back into that frame and compared with their source pixel
coordinates. The error is ~0.0004 px (float32 rounding); a larger value means
the intrinsics / poses and the reproduced VGGT preprocessing geometry no longer
agree, and the run aborts.

**Scale.** VGGT's output is in a normalised scale (~1 unit for the whole
scene), not metres. Projection is scale invariant, but DBSCAN `eps` is in the
cloud's own units (leave `--eps <= 0` to auto-estimate it), and anything that
expects metres (e.g. `bbox_3d_xyxy.py`) needs a global scale factor first.

**Point budget.** The default `--npz_stride 2 --npz_conf_thresh 2.0` yields
roughly 320 k points for a 7-frame 592×448 npz. The scipy DBSCAN fallback is
pure Python and gets slow above ~500 k points — raise the stride or pass
`--skip_dbscan`.

### Generating `cameras.json` from a COLMAP model

The 3DGS pipeline gets `cameras.json` from the training run. For point-cloud
work there may be no trained model yet — in that case just **omit
`--cameras_json`** and the tool derives the cameras from `--colmap_model`
itself (it writes them to `<output_dir>/cameras.json` so you can reuse them):

```bash
python run_cleaning_points.py \
    --mask_input   ./masks \
    --colmap_model ./sparse/0 \
    --output_dir   ./out            # <- 不需要 --cameras_json
```

To generate the file separately (or to feed it to other tools):

```bash
python -c "import pointcloud_io as pio; pio.colmap_model_to_cameras_json('./sparse/0', './cameras.json')"
```

It produces the same schema as `camera_to_JSON` (`rotation` = **c2w** rotation,
`position` = camera centre) plus the true principal point `cx` / `cy`, which the
3DGS version approximates as `w/2, h/2`.

### `clean_points.py` parameters

```
--points / --colmap_model   input (mutually exclusive)
--cameras                   cameras.json (optional: derived from --colmap_model if omitted)
--dump-cameras-json         save the cameras actually used to this path
--masks                     mask folder
--output                    output point-cloud PLY
--output_model              write a cleaned COLMAP model (COLMAP input only)
--threshold                 keep if in_mask/visible >= threshold (default 0.5)
--project_convention        c2w (default, matches clean_gs.py) | w2c
--cx_override/--cy_override principal-point overrides (default: use the camera's
                            cx/cy when present, else w/2, h/2)
--z_near                    near plane (default 0.1)
--mask_threshold            mask binarisation cutoff (default 127)
--min_visible               keep only points seen by at least N cameras
--drop_invisible            also drop points never seen by any camera
--require_all_views         strict: every camera that sees a point must have it
                            inside its mask
```

### Notes

1. `top_k` defaults to **0** (keep-ratio mode) in the point-cloud pipeline. A
   point cloud usually contains several disconnected structures (ground, wall,
   vegetation), so `top_k=1` would throw away most of the scene. Pass
   `--top_k 1` explicitly if you really want a single connected component.
2. The point cloud and `cameras.json` must live in the same world frame. For a
   COLMAP model that is automatic; for a feed-forward reconstruction (e.g.
   VGGT) use the COLMAP model produced from that same reconstruction, or feed
   the npz in directly with `--vggt_npz`.
3. Projection is scale invariant, but DBSCAN `eps` is in the cloud's own units —
   leave `--eps <= 0` to auto-estimate it from the median nearest-neighbour
   distance.
4. The projection runs on the GPU through torch when it is available (same as
   `clean_gs.py`); set `POINTS_CLEAN_BACKEND=numpy` to force the CPU path.
5. `--require_all_views` is very aggressive on multi-view scenes: a point that
   is occluded in a single view fails the test. Prefer the ratio rule
   (`--threshold`) unless you really need the strict semantics.

---

## Pipeline 5 — Pole / tower line fitting (`fit_line.py`)

### Purpose

`final_cleaned.ply` (the output of Pipeline 4) is a **pole + surrounding
environment** cloud: the mask covers the pole, but the projection filter keeps
every point that lands inside the mask in *any* view, so background surfaces
projected onto the pole survive the cut.

`fit_line.py` fits a single straight line to that cloud and reports:

- the **line equation** (point–direction form + the implicit two-plane form),
- the **tilt angle relative to the ground** (for judging whether a pole is
  leaning),
- how well the line actually fits (inlier ratio, RMS residual, linearity),
- the **segments** along the line (a pole that is really two stacked parts
  shows up as two segments with a gap),
- the **per-layer centres** the line was built from (one centre per height
  slice, with residuals) — the physical picture behind the number.

> 中文专题文档:[杆塔倾斜角与轴心偏移算法.md](杆塔倾斜角与轴心偏移算法.md) ——
> 倾斜角与轴心偏移的算法口径、完整 CLI、以及「偏移量为什么不可信」的实测证据。

### Method

The **layered centre-line fit** is the default (`--method layered`). It is the
method the lab actually used on pole imagery:

1. **RANSAC** with a 2-point minimal sample → picks the dominant direction,
   robust to the background points that survive the mask cut.
2. **TLS / PCA refinement** (total least squares) on the inlier set, then
   iterative re-selection of the inliers.
3. **Along-line 1-D clustering** of the inliers' `t` coordinate → segments
   (breaks in the pole). The **dominant segment** (most points) is selected
   and the axis is re-fitted on it, so two separate structures never get
   strung onto one line.
4. **Layering**: the dominant segment is sliced into `--layer_count` layers
   along its own axis (`--layer_mode height` = equal-height bins, the original
   method; `count` = equal point count).
5. **One centre per layer**: the coordinate-wise median `np.median(pts, axis=0)`
   of the layer's points (X, Y and Z separately). The median, not the mean, so
   a handful of wrong points cannot drag the centre.
6. **Line through the layer centres**: TLS on the N centre points.
7. **Tilt**: angle between the fitted direction and an explicit *up* vector.

The plain RANSAC+TLS fit is kept as the **reference** (`--method direct`) and
is also the automatic fallback: if the layered fit fails or disagrees with the
direct fit by more than `--layer_max_angle_deg`, the script falls back and says
so.

`--cluster` additionally runs DBSCAN before the fit, to drop isolated
background points first.

#### Why the median, and why a coordinate-wise median

The layer centre is an *approximate* cross-section centre. If the point cloud
only recovered one side of the pole's surface, the median centre drifts away
from the true cylinder axis (by roughly the chord height of the visible arc).

Measured on the bundled test scene, replacing the coordinate-wise median with
a "2-D median in the cross-section + a separately computed `t`" **doubles** the
error (0.33° → 0.67°), so the implementation keeps the plain
`np.median(pts, axis=0)`.

#### When the circle fit is untrustworthy

`--layer_center circle` fits a circle to each layer's cross-section and uses
the circle centre instead of the median. That is the physically correct
answer, but it is **ill-conditioned** when only part of the circumference is
visible: extrapolating the centre of a 60 % arc is a wild extrapolation.

Measured on the bundled test scene, the per-layer arc coverage is only
**58 %–89 %**. With a free radius the circle fit was **10× worse** than the
median (3.83° vs 0.33° against the direct fit). The script therefore:

- reports the **arc coverage**, radius and circle-centre standard error for
  every layer,
- applies **degeneracy gates** (≥ 6 points, coverage ≥
  `--layer_circle_min_coverage`, centre SE ≤ `--layer_circle_max_se_ratio` ×
  radius, radius within a sane band of the median radius, centre within
  `--inlier_dist` of the median centre, cross-section not degenerate), and
- **falls back to the median centre** for any layer that fails a gate, with the
  reason printed in the layer table.

`--layer_circle_radius global` pins the radius to the pole's overall
cross-section radius instead of fitting it per layer — much better
conditioned, and on the test scene it actually gives the closest answer to the
direct fit (0.27°).

### Global cylinder / frustum joint fit (stage 2)

The layered fit above still produces a **centre line**, not the **axis of a
cylinder**: every layer centre is a median of whatever points that layer
happens to contain, and when only one side of the pole's surface was
reconstructed, that median sits on the chord of the visible arc, not on the
axis.

Stage 2 stops estimating a centre per layer. It treats the whole tower as one
cylinder (or frustum) and solves for **six numbers at once**:

| parameter | meaning |
|---|---|
| `d(α,β)` | axis direction, `normalize(d₀ + α·e₁ + β·e₂)`, where `e₁,e₂` is a fixed cross-section basis of the stage-1 axis `d₀` |
| `w = a·e₁ + b·e₂` | axis offset inside the cross-section plane |
| `r₀` | radius at the anchor height |
| `k` | rate of change of the radius along the axis (the taper) |

The anchor `q` is pinned at the centroid of the points, which removes the exact
degeneracy `(c, r₀, k) → (c + λd, r₀ − kλ, k)`. Each surface point `Pᵢ`
contributes one residual — its distance to the axis minus the model radius at
that height:

```
ρᵢ = ‖(Pᵢ − q − w) − tᵢd‖,   tᵢ = (Pᵢ − q − w)·d
residualᵢ = ρᵢ − (r₀ + k·tᵢ)
```

`ρ` goes through a **Huber** loss with `f_scale = 0.3·r₀`, so the handful of
background points that survive the mask cut cannot drag the radius.

**Two fits are run and both are reported.** The *reported* fit carries a radius
prior (σ = 0.5 × r₀, the prior value being the median of the per-layer
measured radii); the *diagnostic* fit is completely free. The gap between them
is the honest measure of how much the data actually constrains the answer.

#### The centre and the radius are coupled — measured, not assumed

This is the failure mode the stage-1 warnings point at, and it is visible in
the output. Pinning the radius at ±10 % and re-fitting (everything else free)
moves the axis by a measurable amount:

| quantity | test scene A | test scene B |
|---|---|---|
| **radius → axis shift** (profile method) | **1.07 % of R per 1 % of R** | **2.03 % of R per 1 % of R** |
| free-fit axis offset from the anchor | 0.00083 (**39 % of R**) | 0.00016 (6 % of R) |
| free-fit axis swing vs stage 1 | 1.84° | 4.03° |
| free-fit `r₀` | 0.002111 ± 0.000086 | 0.002843 ± 0.000093 |
| reported `r₀` (radius prior on) | 0.001737 | 0.002156 |
| camera azimuth coverage | 191.8° (blind sector 168.2°) | 210.6° (blind sector 149.4°) |
| camera distance / radius (median) | 61 | 52 |
| identifiability verdict | **poor** | fair |

Read the first row carefully: the axis moves about as far as the radius moves.
**The two are not separately determined by this data** — a 1 % error in the
assumed radius drags the axis by ~1 % of the radius.

A **radius prior constrains the radius, and with it the axis — but it does not
pin the centre**: with the radius prior on, the reported axis is still 0.00048
(**28 % of R**) away from the anchor and still swings 0.93°. Only an **axis
prior** pins it — with
`--cyl_axis_prior_sigma 5` the offset drops to 0.0000006 (0 % of R, i.e. zero
to within the printed precision) and the swing drops to 0.59°.

> **Why the obvious metric is not reported.** The "correlation between centre
> and radius" is computed in the local cross-section basis, and that basis
> flips one of its two axes when the axis direction is negated
> (`cross_section_basis` gives `e₁ → −e₁`, `e₂ → e₂`). The *same* fit
> therefore reports **+0.62 or −0.15** depending only on the sign convention
> of `--up`. That number has no meaning, so it is not in the output. The
> profile shift above compares **world-frame vectors** and is invariant: it
> reports the same 1.07 under either sign.

#### Cross-section shape and multi-view coverage

Two further checks run next to the fit, because a cylinder model is only as
good as its cross-section and its observers:

- **Cross-section** — a circle fit and an ellipse fit are compared. On test
  scene A the ellipse RMS is 0.000740 against the circle's 0.000760, but the
  long/short axis ratio is **1.189** (≈ 9 % anisotropy, rotation 80.9°): the
  section is *not* a circle, so the radius is a magnitude rather than a
  measurement. Scene B is worse (ratio 1.395, ≈ 20 %). When the section points
  are nearly collinear (σ₂/σ₁ = 0.066 on the 15921-point cloud) the code says
  so outright — that is not a pole surface at all.
- **Multi-view** — the cameras' azimuth coverage, the largest gap (the blind
  sector) and the camera-distance / radius ratio (how much parallax there is)
  are reported, together with how many cameras see each point. Scene A:
  191.8° coverage, a 168.2° blind sector, distance/radius 15–120 (median 61) →
  **poor identifiability**. Scene B: 210.6°, 149.4° gap, median 52 → fair.

  The parallax ratio is the geometric reason the coupling is strong: the
  cameras sit 15–120 times further from the axis than the pole radius, so a
  one-sided arc cannot be broken by parallax.

#### What the taper verdict means

`k` (the taper) is essentially **not measurable** with this data — it moves
between 0.0010 and 0.0139 depending on which prior is used. It is therefore
always reported with its standard error, and the model is called a **cylinder**
unless `|k| / se(k) ≥ 2`. On both test scenes that test fails, so both are
reported as cylinders.

### Usage

```bash
# 最小用法:cameras.json 提供上方向(camera0)
python fit_line.py --ply ./out/final_cleaned.ply --cameras_json ./out/cameras.json

# 严格做法:单独给一份地面点云,先拟合地平面,用法向量当真值
python fit_line.py --ply ./out/final_cleaned.ply --ground_ply ./ground.ply

# 输出 JSON,方便后续程序消费
python fit_line.py --ply ./out/final_cleaned.ply --cameras_json ./out/cameras.json \
    --json_out ./out/line.json

# 等点数分箱 + 把层中心点导出成 PLY
python fit_line.py --ply ./out/final_cleaned.ply --cameras_json ./out/cameras.json \
    --layer_mode count --dump_layers ./out/layer_centers.ply

# 第二阶段:整体圆柱/锥台联合拟合(默认就开着;加上多视角校验要给 cameras.json)
python fit_line.py --ply ./out/final_cleaned.ply --cameras_json ./out/cameras.json \
    --json_out ./out/line.json

# 关掉第二阶段(只留分层直线)
python fit_line.py --ply ./out/final_cleaned.ply --cylinder off
```

### Choosing the "up" direction

**The world frame is not gravity-aligned.** VGGT anchors the world frame to
camera 0 (`extrinsic[0] ≈ identity`), so the world Z axis has nothing to do
with "up". The tilt angle is therefore only meaningful once you say what
"up" is:

| `--up` | meaning |
|---|---|
| `camera0` | default when `--cameras_json` is given: the up axis of the first camera (`-R_c2w[:,1]`) |
| `cameras` | mean of all cameras' up axes — unreliable when the rig moved a lot between frames |
| `x` / `y` / `z` | a world axis (only meaningful if you know the frame is aligned) |
| `vx,vy,vz` | an explicit vector |
| *(default, no `--cameras_json`)* | world Z axis |

The script always prints the `cameras_mean` value next to the chosen one so
the gap is visible. On the bundled test scene the pole reads **11.4°** from
vertical with `camera0` but **33.2°** with `cameras_mean` — the difference is
camera rig motion, not pole motion.

The rigorous option is `--ground_ply`: fit a plane to a *separate* ground
cloud (RANSAC, 3-point minimal set) and use its normal as "up". Then the
reported angle is a true ground-referenced tilt.

**But it has a price.** An error δ in the "up" vector propagates **1:1** into
the reported tilt angle (worst case over 2000 random perturbation directions):

| ground-normal error δ | A (true tilt 12.048°) | B (true tilt 5.408°) |
|---|---|---|
| 1° | +1.000° (8%) | +1.000° (18%) |
| 3° | +3.000° (25%) | +3.000° (55%) |
| 6° | +6.000° (50%) | +6.000° (111%) |

The closer the pole is to vertical, the smaller its tilt, and the more a
small "up" error matters — B's pole leans only 5.4°, so 3–6° of ground
undulation alone swamps the measurement.

→ **If you know which world axis is vertical, `--up 0,1,0` is actually more
accurate than `--ground_ply`**: the first source's error is "you named the
wrong axis" (checkable), the second's is "the ground isn't flat" (not
controllable). Use `--ground_ply` only when you have no idea which axis is up.

Always pass `--ground_inlier_dist 0.01~0.03` for a real ground. The default
(3× the ground cloud's median NN distance) is only 3.5–4.6 mm on this repo's
clouds; with 10 mm of undulation it keeps just **72.9%** of the points and
inflates the normal error to **6.205°**, while 0.01–0.03 keeps ~100% and
brings it down to **3.577°**. The fit itself is fine — pure 1 mm noise gives a
**0.002°** normal error; essentially all the error comes from real ground
undulation.

Two failure modes are *not* caught (they abort the whole run with a
traceback rather than degrading gracefully): a missing `--ground_ply` file
(`FileNotFoundError`) and a degenerate one (`ValueError: RANSAC 没能拟合出平面`).
Also: don't feed the pole cloud itself as `--ground_ply` — that fits the pole's
side surface (measured: 290/311 inliers, 88.63° from vertical — meaningless).

### Parameters

```
--ply                   input point cloud (.ply / .xyz)   [required]
--cameras_json          cameras.json, for the up vector and its cross-check
--ground_ply            ground cloud to fit the ground plane from
--ground_inlier_dist    plane inlier distance (default: 3× the ground's median NN distance;
                        use 0.01~0.03 for real ground — see "Choosing the up direction")
--up                    camera0 | cameras | x | y | z | vx,vy,vz
--inlier_dist           line inlier distance (default: 3× the cloud's median NN distance)
--gap                   segment break distance along the line (default: 5× median NN distance)
--ransac_iters          RANSAC iterations (default 2000)
--seed                  RNG seed (default 0)
--cluster               run DBSCAN before fitting (drops isolated background points)
--cluster_eps           DBSCAN radius (default -1 = auto)
--cluster_min_points    DBSCAN min cluster size (default 5)
--json_out              write the result as JSON

# ---- layered centre-line fit (--method layered, the default) ----
--method                layered | direct            (default layered)
--layer_count           number of layers           (default 8)
--layer_mode            height | count              (default height = equal-height bins)
--layer_axis            axis | up                  (default axis = slice across the pole axis)
--layer_center          median | circle            (default median = coordinate-wise median)
--layer_min_points      min points per layer        (default 5)
--layer_sparse          drop | merge               (default drop = discard sparse layers)
--layer_seg             count | long                (default count = pick the segment with most points)
--layer_circle_radius   auto | global               (default auto = free radius per layer)
--layer_circle_min_coverage  min arc coverage for a circle fit  (default 0.5)
--layer_circle_max_se_ratio   max (centre SE / radius)         (default 0.5)
--layer_loo_max_deg     drop a layer if leave-one-out moves the direction more than this
                        (default 0 = only report, never drop)
--layer_max_angle_deg   fall back to the direct fit if the two disagree by more (default 10)
--layer_bootstrap       bootstrap resamples for an uncertainty estimate (default 0 = off)
--dump_layers           write the layer centre points to a PLY

# ---- global cylinder / frustum joint fit (stage 2, on by default) ----
--cylinder              on | off                (default on = run it; it never
                                                  replaces the reported line)
--cyl_radius_prior      auto | none             (default auto = median of the
                                                  per-layer measured radii)
--cyl_radius_prior_sigma  prior σ, in multiples of the radius  (default 0.5)
--cyl_axis_prior_sigma    axis prior σ, in multiples of the radius (default 0 = off;
                                                  an *axis* prior is what actually
                                                  pins the centre)
--cyl_loss              huber | soft_l1 | linear (default huber)
--cyl_f_scale_frac      f_scale = this × r0     (default 0.3)
--cyl_mv_check          on | off                (default on; skipped when no
                                                  --cameras_json is given)
```

### Output

```
--- 直接拟合(RANSAC + TLS 精修,作为对照) ---
内点: 163 / 311 (52.4%)
内点残差: RMS 0.002017  最大 0.003451
内点散布(标准差): 沿直线 0.01535  横向 0.00166 / 0.00115
线状度 s1/s2 = 9.27
内点阈值 ×0.5 / ×1 / ×2 时,直线方向最大差 2.00°
--- 分层中位中心拟合(逐层取中位 → 层中心 → 再拟合直线) ---
分层方式: 等高(height)   层数: 8   层中心算法: 坐标中位(median)
切片轴: 杆轴方向(主体段重新拟合) d = (+0.017110, -0.980405, -0.196250)
主体段: 第 1 段(163 点,切片坐标 t ∈ [-0.0316, +0.0183](切片原点 = 主体段质心)
  层   点数   t 区间(切片坐标)       中心 X       中心 Y       中心 Z      残差
    1     18   [-0.0316,-0.0254]   -0.08441  +0.24347  +0.10989   0.000383
    2     13   [-0.0248,-0.0195]   -0.08371  +0.23742  +0.10904   0.000445
    3     12   [-0.0189,-0.0130]   -0.08334  +0.23240  +0.10775   0.000533
    -      3   [-0.0120,-0.0072]   ← 点数 3 < 阈值,已丢弃
    4     16   [-0.0060,-0.0005]   -0.08353  +0.21901  +0.10436   0.000373
    5     19   [-0.0001,+0.0058]   -0.08398  +0.21256  +0.10230   0.001127
    6     40   [+0.0059,+0.0121]   -0.08407  +0.20710  +0.10234   0.000651
    7     42   [+0.0123,+0.0183]   -0.08267  +0.20015  +0.10146   0.000977
  参与拟合: 7 层(丢弃 1 层)
  层中心直线: P0 = (-0.083673, +0.221729, +0.105305)
              d  = (+0.016189, -0.977973, -0.208104)
  与直接拟合(RANSAC+TLS)的夹角: 0.70°
  与主体段自身 TLS 的夹角: 0.70°  (同口径对照)
  层中心到该直线的残差: RMS 0.000699  最大 0.001127
  留一法: 去掉任意一层后方向变化 0.04° ~ 1.28°
  → 采用分层直线作为结果
--- 整体圆柱/锥台联合拟合(轴线 + 底部半径 + 锥度) ---
  点集: 主体段 163 点   鲁棒损失: huber(f_scale = 0.000521)
  上报档(半径先验 σ=0.5r,先验 r=0.00174)
    轴线 d = (+0.006319, -0.980675, -0.195540)   相对阶段一轴线摆动 0.93°
    轴心偏移: 0.00048 (28% 半径)
    底部半径 r0 = 0.001737 ± 0.000001(后验标准差)
      半径不确定度由**先验**主导(先验 σ = 0.000868);数据单独能定到
      ± 0.000086(见下方诊断档,那一档没有先验)
    锥度     k  = -0.0042 ± 0.0060   → |k|/se = 0.7 < 2,判为「圆柱」(锥度不显著)
    径向残差: RMS 0.000767  p95 0.001461  最大 0.001750
  诊断档(完全自由,无任何先验):
    半径↔轴心耦合(剖面法):半径每变 1%,轴心跟着挪 1.07% 半径  → 强耦合
    轴线最多摆动 1.84°   中心偏移可达 0.00083 (39% 半径)
    r0 = 0.002111 ± 0.000086   k = -0.0139 ± 0.0062
  截面形状诊断:
    圆 RMS 0.000760   椭圆 RMS 0.000740   长短轴比 1.189(旋转 80.9°)
    → 截面不是圆(长短轴差 ~9%),「圆柱」模型有形状误差,半径只能当量级看
  多视角校验:
    相机方位角跨度 191.8°(最大间隙 168.2°,盲区中心方位角 +59.8°)
    相机到轴线距离 / 半径 = 15 ~ 120(中位 61),视差弱
    可见视角数: 0 帧 0 点 / 1 帧 0 点 / 2 帧 0 点 / ≥3 帧 163 点(中位 5)
    → 轴心可辨识性: 差(相机方位角只覆盖 191.8°;存在 168.2° 的观测盲区;视距/半径比中位 61,视差约束弱)
  [!] 径向残差 RMS 是半径的 44%,这个点集不像一根均匀的杆(多半混进了环境点),半径不可当真值
  [!] 轴心可辨识性差(方位覆盖/视差不足),轴心位置只能当参考
  [!] 半径↔轴心强耦合(半径每变 1%,轴心跟着挪 1.07% 半径):轴心位置基本由半径假设决定,不给半径先验就定不下来
--- 沿直线分段(一维聚类) ---
  段 1: t ∈ [-0.0255, +0.0243]    161 点  长 0.0498  与主方向夹角 0.40°
--- 倾斜角 ---
  与竖直方向夹角: 12.08°   (0° = 完全竖直)
  与地平面夹角  : 77.92°   (90° = 完全竖直)
  (直接拟合对照: 与竖直 11.39°,与地平面 78.61%,与分层直线差 0.70°)
--- 直线方程 ---
  (来源: 分层中心)
  P(t) = P0 + t · d
    P0 = (-0.083673, +0.221729, +0.105305)
    d  = (+0.016189, -0.977973, -0.208104)   (单位向量)
  隐式形式(两个过直线的平面):
    -0.999863x -0.016551y +0.000000z = +0.079992
    -0.003444x +0.208075y -0.978107z = -0.056575
```

**Read the layered block like this:**

- the **layer table** is the physical picture: one centre per height slice,
  with its residual to the fitted line. A residual that jumps around means a
  layer is contaminated; a residual that grows with height means the pole is
  bent;
- **参与拟合: N 层(丢弃 M 层)** — layers dropped for having too few points
  (`--layer_min_points`). Equal-height bins on a pole with a sparse top can
  leave a layer with 3 points;
- **与直接拟合的夹角** — how far the centre axis is from the raw point-set
  principal axis. On a clean pole this is well under 1°; if it is large,
  something else (a wall, a second structure) is in the cloud;
- **留一法** — the direction change when any single layer is removed. It is
  the per-layer influence: one layer that swings the answer by degrees is a
  bad layer;
- **自助法** (with `--layer_bootstrap N`) — the direction uncertainty from
  resampling the points inside each layer.

The **threshold-sensitivity check** (the `×0.5 / ×1 / ×2` line) is the
important one: it re-fits the line with the inlier threshold scaled by 0.5×
and 2× and reports the largest direction change. A few degrees means the
direction is a property of the geometry; tens of degrees means the threshold
is doing the work and the answer needs a human.

**Read the cylinder block like this:**

- **上报档 / 诊断档** — the reported fit carries a radius prior, the diagnostic
  fit is free. Compare their `r₀` (0.001737 vs 0.002111 here, 22 % apart) and
  their axis offsets (28 % of R vs 39 % of R): that gap *is* the uncertainty
  the radius prior is papering over;
- **半径↔轴心耦合(剖面法)** — the headline number. "Radius changes by 1 % →
  the axis moves 1.07 % of the radius" means the axis and the radius are
  entangled and neither is individually pinned down by the data;
- **锥度 k 与 |k|/se** — the taper is reported with its standard error; unless
  `|k|/se ≥ 2` the model stays a **cylinder**. On this data the taper is not
  measurable, so treat `r₀` as a single radius, not a profile;
- **截面形状诊断** — a circle versus an ellipse on the cross-section. If the
  long/short axis ratio is far from 1, the section is not round and "radius"
  is only a magnitude;
- **多视角校验** — whether the observers could ever separate centre from
  radius: azimuth coverage, blind sector, distance/radius ratio (parallax
  strength) and how many cameras see each point. A **差** verdict means the
  axis position is a reference, not a measurement.

Units are the point cloud's own units — for VGGT output that is the
**normalised scene scale**, not metres (see note 7 of Pipeline 4).

### JSON

`--json_out` keeps every key the old version wrote (`n_points`, `inliers`,
`line`, `segments`, `up`, …) and adds:

| key | meaning |
|---|---|
| `line_source` | `"layered"` or `"direct"` — which line `line` holds |
| `line` | the **reported** line (the layered one unless it fell back) |
| `direct_line` | the direct RANSAC+TLS line, always present |
| `angle_direct_vs_layered_deg` | angle between the two |
| `layered` | the full layered record: `layers[]` (per-layer centres, counts, arc coverage, circle diagnostics, residuals), `line` (the layer-centre line, its RMS, leave-one-out angles, bootstrap stats), `main_segment`, `segments_info`, `used_span_ratio` |
| `cylinder` | the stage-2 cylinder/frustum record, or `null` when it was not run or failed |

The `cylinder` block:

| key | meaning |
|---|---|
| `model` | `"cylinder"` or `"frustum"` (the latter when `\|k\|/se ≥ 2`) |
| `loss`, `f_scale` | the robust loss used and its scale (`0.3 × r₀`) |
| `warnings[]` | Chinese one-liners about anything that invalidates the numbers |
| `axis.p0`, `axis.direction` | the fitted axis |
| `axis.angle_to_stage1_deg` | swing of the fitted axis against the stage-1 line |
| `axis.offset`, `axis.offset_ratio` | axis offset from the anchor, and as a fraction of `r₀` |
| `radius.r0`, `radius.r0_se` | bottom radius and its posterior standard error |
| `radius.prior` | the radius prior actually used (`mode` = `auto`/`pca`/`none`, `value`, `sigma`) |
| `radius.per_layer_measured[]` | the per-layer measured radii the prior came from |
| `radius.pca_cross_section_radius` | the global PCA cross-section radius (fallback prior) |
| `taper.k`, `taper.k_se`, `taper.significance` | taper, its standard error, and `\|k\|/se` |
| `taper.verdict` | `"cylinder"` / `"frustum"` |
| `residual` | `rms`, `p95`, `max`, `n` of the radial residuals |
| `coupling.center_shift_vs_radius` | the profile measurement: `delta_r0_rel`, `center_shift`, `shift_ratio` (axis travel per unit relative radius change), `verdict` |
| `coupling.free_*` | the free (no-prior) fit: axis swing, offset, `r₀`, `k`, RMS |
| `coupling.axis_prior_offset` | the axis offset when an axis prior is on (present only then) |
| `cross_section` | `circle_rms`, `ellipse_rms`, `axis_ratio`, `ellipse_rotation_deg`, `circle_offset`, `section_likeness` (σ₂/σ₁ — how close the section is to being a ring), `anisotropy_pct` |
| `multiview` | `azimuth_span_deg`, `max_gap_deg`, `blind_sector_center_deg`, `dist_over_radius[]` + median, `view_count_hist`, `identifiable` (良/一般/差), `reason` |

---

## Pipeline 6 — Cable-to-tree clearance (`fit_cable_3d.py` + `cable_clearance.py`)

### Purpose

Shortest distance between a **cable** and a **tree**, in metres, in the
`cameras.json` world frame. A cable that runs through a crown reports **0**.

Tested on `data/cabletest` (207 frames, street with roadside trees and a
distribution pole).

### The two sides use *different* data

| object | source | why |
|---|---|---|
| **tree** | point cloud (`clean_points` output) + tree masks | the tree reconstructs and segments cleanly |
| **cable** | **mask + camera poses** (multi-view back-projection) | the cable is *not reconstructed* — see below |

Measured on `cabletest`: at the cable-mask pixels the reconstructed surface
sits **3.4–17.9 m behind** the cable, and **0 %** of the points land within
±0.1 m of it. So the cable's own point cloud is **empty** — not a parameter
problem, the geometry is physically absent from the 3DGS reconstruction. Its
3D position has to come from the mask plus the camera poses.

### Method

1. **2D multi-line extraction** per frame — iterative RANSAC on the cable
   mask (a blob mask is not a ridge; a frame holds 4–20 strokes, and one
   cable is often split into several strokes).
2. **3D line families** — fix a direction `d`, back-project the anchor
   stroke to a plane through the camera; the family of lines parallel to `d`
   that meet that plane is `{C + t·e + s·d}` with `e ⊥ d`. One scalar `t`
   (the lateral offset) is scanned, the pixel reprojection error over all
   frames picks the winner.
3. **Direction estimation** — for a family of parallel 3D lines every image
   passes through one vanishing point, so the objective is the **truncated
   perpendicular distance from each stroke to the direction's vanishing
   point**, minimised over a 2-DOF tangent-plane parameterisation.
4. **Clearance** — for every wire and every matched frame: recover the 3D
   **observed segment**, measure the 3D distance from the tree cloud to that
   segment, and run the occlusion test.

### Two routes — and when each one works

There are two independent ways to get the cable's 3D geometry out of the
mask. They are **not** interchangeable; the choice is a property of the
*flight*, not of the tuning.

| | **A. Direction-family route** | **B. Point-cloud route (visual hull)** |
|---|---|---|
| tools | `fit_cable_3d.py` → `cable_clearance.py --wires` | `cable_hull.py` → `cable_clearance.py --hull_points` |
| what it assumes | the cable family has a direction `d` (estimated) | nothing but the mask + poses |
| tunable parameters | direction seed, `t` range, depth tolerance | voxel size, pixel tolerance, support |
| per-cable separation | yes (one 3D line per stroke) | only if the strokes do not merge |
| output | an observed 3D segment per cable | a point cloud per connected component |
| **fails when** | the direction cannot be estimated | the camera is **coplanar** with the cable |

**Why route B degenerates when the camera is coplanar with the cable.**
A straight 3D line seen by a camera is confined to *the plane through that
camera and that line*. The intersection of those planes over all cameras is

- a **line** (a thin tube) if the cameras are **not** coplanar with the cable;
- a **plane** (a flat sheet) if they are.

Measured on `cabletest` (a drone flying along the street, the wires running
along the same street): the hull of the biggest component is a **funnel**,
16.5 m long, **2.36 m** median radius, widening with depth (2.0 m wide at
the wire's own height, 10.8 m wide 14 m below). The pixel tolerance only
allows ≈0.03 m there, so the hull is ~60× too fat and it swallows all 12
wires into one component — it cannot produce a per-cable clearance.
`cable_hull.py` detects this and says so (`degenerate: true`,
`degenerate_reason`), and `cable_clearance.py --hull_points` then reports
`status="unknown"` for that component instead of a number.

The same code on a synthetic rig **with** transverse parallax produces a
0.20 m-radius tube around the true line (regression V16) — so route B is
the right tool when the camera moves *across* the cables, and the wrong one
when it flies *along* them.

### Automatic parameters (no per-dataset tuning)

Only three parameters really change from scene to scene, and all three are
now derived from the data:

| parameter | auto rule | why it is scene-independent |
|---|---|---|
| `--estimate_dirs auto` | candidate seeds = camera-trajectory principal axis, its horizontal normal, world X, world Y; each is refined (±8° grid + Nelder-Mead) and the one with the smallest truncated vanishing-point distance wins | a cable running along the street runs along the trajectory too — measured on `cabletest`: trajectory axis `(0.033, 0.999, −0.002)` vs. fitted cable direction `(0.008, 0.998, −0.063)`, i.e. 3.6°, and the difference *is* the cable's own sag |
| `--t_max auto` | `max(50, 2·p99(‖C − median(C)‖) + 20)` m | the scan range follows the trajectory's extent |
| `--depth_tol auto` | `max(0.10, 5 × median nearest-neighbour distance of the tree cloud)` m | the tolerance must match the *sampling density* of the cloud it is compared against |

`--depth_tol auto` reproduces the hand-tuned baseline **bit for bit**
(0.000 m / 0.000 px difference on all 8 wires at 26 frames, and 12/12
identical at the full 207 frames). The direction seed is neutral too: at
207 frames the `TRAJ` and `Y` seeds refine to the *same line* (opposite
orientation), so all 12 wires come out identical.

`--t_max auto` is the one parameter that still moves the answer. On the
26-frame subset it only permutes the index order (the same physical cable
detected twice, 0.12 m apart, all 8 wires within 0.12 m). On the **full 207
frames** it changes the solution more visibly:

| what | hand-tuned (`t_max=400`) | `t_max auto` (=94.1 m) |
|---|---|---|
| lateral position of the 12 cables | — | 5 of 12 move by 0.2 – 1.3 m |
| frames assigned per cable | — | Jaccard 0.05 – 1.0 (the greedy assignment shifts) |
| Σ median reprojection error | 77.1 px | 79.3 px |
| **clearance verdict** | min **0 m**, 11 of 12 cables at 0 | min **0 m**, 10 of 12 at 0 |

So `t_max` is *not* a cosmetic knob on this scene — the cables' lateral
position is genuinely weakly determined here, because the cameras are
**nearly coplanar with the cables** (the drone flies along the street, the
wires run along the same street). That is the *same* degeneracy that makes
route B collapse into a funnel. The clearance answer (minimum 0 m — the
cables run into the crowns) is stable across both settings; the
sub-metre differences on individual cables are not, and should not be
quoted to better than ~1 m on this scene.

The density estimate must be taken on the **full** cloud: sampling inflates
it (1.16 M points → 0.035 m; 400 k → 0.061 m; 200 k → 0.084 m).

### Four traps (all of them were hit while building this)

1. **Row-vector camera convention.** `cameras.json["rotation"]` is **c2w**,
   so `p_cam = (xyz − C) @ R`. Writing `@ R.T` transposes the rotation and
   puts the geometry 89° off.
2. **The observed segment must be bounded by the stroke's *pixel extent*, not
   by its infinite line.** A cable nearly parallel to the view direction
   projects every distant sample onto the vanishing point — which lies *on*
   that line, so the perpendicular test still passes. Bounded by the line
   alone, the "observed segment" ran out to **193 m** depth (that number is
   the cable's intersection with the anchor's back-projection plane, nothing
   to do with what the camera saw). Bounded by the stroke's two end pixels,
   it becomes **8–30 m**, which matches the scene.
3. **The clearance is the distance to the *segment*, not the perpendicular to
   the infinite line.** The perpendicular ignores the along-cable offset
   entirely, so a tree point 6 m *behind* the cable but only 0.1 m to the
   side reports 0.1 m. `cable_clearance.py` reports both numbers
   (`min_dist_m` and `infinite_line_perp_m`) so the difference is visible.
4. **"Through the tree" cannot be decided by the nearest-point distance
   alone.** The tree cloud holds only the *visible* surface; a cable inside
   a crown can be metres from that surface. The occlusion test (is a tree
   surface nearer than the cable within ±6 px?) is what turns it into 0.

### Usage

```bash
# 1) cables: mask + poses → 3D wires
python fit_cable_3d.py \
    --cameras out_cable/cameras.json \
    --masks   data/cabletest/cable_masks \
    --tree_ply out_cable/tree/first_cleaned.ply \
    --estimate_dirs auto \
    --t_max auto --depth_tol auto \
    --cache_2d /tmp/lines_all.json \
    --json_out out_cable/wires.json

# 2) clearance: 3D wires + tree cloud → metres
python cable_clearance.py \
    --wires      out_cable/wires.json \
    --tree_ply   out_cable/tree/first_cleaned.ply \
    --cameras    out_cable/cameras.json \
    --cable_masks data/cabletest/cable_masks \
    --json_out   out_cable/clearance.json \
    --viz_dir    out_cable/viz --images data/cabletest/images
```

`--dirs "NS=0,1,0;EW=1,0,0"` sets the direction families explicitly;
`--estimate_dirs "NS=0,1,0"` refines each seed (±4° grid + Nelder-Mead);
`--estimate_dirs auto` picks the seeds from the camera trajectory (see
above). The direction seed used to be the one parameter that had to be
re-chosen per dataset — it no longer is: every remaining parameter is either
a pixel quantity or is derived from the data.

**Route B (visual hull) on the same data:**

```bash
python cable_hull.py \
    --cameras out_cable/cameras.json \
    --masks   data/cabletest/cable_masks \
    --cache_2d /tmp/lines_all.json \
    --tree_ply out_cable/tree/first_cleaned.ply \
    --out      out_cable/cable_hull.npz \
    --json_out out_cable/cable_hull.json

python cable_clearance.py \
    --hull_points out_cable/cable_hull.npz \
    --tree_ply    out_cable/tree/first_cleaned.ply \
    --cameras     out_cable/cameras.json \
    --cable_masks data/cabletest/cable_masks \
    --json_out    out_cable/clearance_hull.json
```

`cable_hull.py` never reports a number it cannot back up: if the hull comes
out empty it writes `status="unknown"` and records every (τ, support, test
level) combination it tried; if a component is geometrically degenerate it
says so and `cable_clearance.py --hull_points` returns `unknown` for it.

> **How the fallback ladder actually behaves.** The effective pixel tolerance
> is `τ_px + cell_r · f / z` (`cell_r` = the half-diagonal of the cell the
> candidate point sits in), so on a well-fitted scene the *cell* term
> dominates: `--tau_px 1` is **not** empty on `cabletest` (109 529 points at
> the finest level). The axis that fails first is therefore the **support**
> axis, not τ. The ladder climbs support first, then τ, then falls back to
> the loose (mask-level) test — and it always records the effective combo in
> `effective` and every attempt in `tried`.

### Result on `cabletest`

Full run, 207 frames, `fit_cable_3d.py` (new kernel, 536 s) →
`cable_clearance.py` (34 s). The run used the hand-tuned direction seed
(`NS=0,1,0`, `t_max=400`, `depth_tol=0.25`); the `auto` direction and
`auto` depth tolerance give **bit-identical** wires, and `auto` `t_max`
gives the same verdict (see *Automatic parameters* below).

> **Wall clock depends on the machine.** An independent re-run (2D cache
> rebuilt from scratch, same parameters) reproduced every number in the
> table below **bit-identically** — same `t`, same median residuals, same
> clearances — but took **1693 s** instead of 536 s: this box is shared
> (a 3DGS training job at ~960 % CPU plus three other users' trainings
> were running). The speed-up figure in V13 is a ratio measured on the
> same machine in the same run, so it is unaffected; the absolute seconds
> are not a property of the code.

| wire | status | clearance | note |
|---|---|---|---|
| 0 | `partial` | **0** | distance 0.0015 m, 36 % of the segment occluded |
| 1 | `partial` | **0** | distance 0.0052 m, 42 % occluded |
| 2 | `partial` | **0** | distance 0.0065 m, 39 % occluded |
| 3 | `free` | **0.012 m** | the tightest *free* gap (≈ reconstruction noise) |
| 4 | `partial` | **0** | distance 0.0006 m, 47 % occluded |
| 5 | `partial` | **0** | distance 0.0078 m, 26 % occluded |
| 6 | `partial` | **0** | distance 0.0042 m, 15 % occluded |
| 7 | `partial` | **0** | distance 0.0025 m, 43 % occluded |
| 8 | `partial` | **0** | distance 0.0101 m, 27 % occluded |
| 9 | `partial` | **0** | distance 0.0042 m, 23 % occluded |
| 10 | `free` | **0.014 m** | no occlusion at all |
| 11 | `unknown` | — | never observed in a matched stroke |

So the minimum cable-to-tree distance on this scene is **0 m**: nine of the
twelve cables run into the crowns. The nearest tree points are at
z ≈ −5.3 … −6.8 m, 35–60 m down the street — the canopy the wires run into.
Every non-zero distance here is below the reconstruction noise (2–5 cm),
so read them as "touching", not as millimetres.

**The same scene through route B** (visual hull): 6 components survive the
200-point filter. The one that actually holds the cables (742 452 points,
98 % of the hull) is **degenerate** → `status="unknown"`, no number. Of the
five small fragments, 2 are degenerate as well, 1 is `embedded` (0 m, 96 %
occluded) and 3 are `free` (0.019 m / 1.95 m / 3.48 m) — but none of them
corresponds to a specific cable: they are crumbs of the same blob, and the
nearest wire is 4.5–11.7 m away from each of their axes. Route B therefore
**cannot** answer the question on this scene; route A can. (Its tightest
numbers — `min_clearance_m` = 0 m and `min_hull_lower_bound_m` = 0.0009 m
— come from a 239-point crumb and from the degenerate component
respectively; neither is a statement about a cable.)

The reverse check (V24) says the same thing from the other side: the hull
**contains** the cables — 9 of the 12 wires have their nearest hull point
0.028–0.365 m away, and for all 9 those nearest points lie **100 %** in the
dominant component — but that component is 16.5 m long with a 2.36 m median
radius (PCA extents 16.5 × 2.9 × 1.0 m), i.e. the hull swallows all the
cables. Route B is not *wrong* here, it is ~60× too fat.

### Regression checks

Runnable versions of the checks below live in [`regression/`](regression/) —
`bash regression/run_all.sh` regenerates the artifacts and re-runs them.

| id | what it proves | result |
| V13 | the rewritten analytic scan kernel ≡ the old one | hits/front identical, cost 6.7e-12, residual 1.6e-9 |
| V14 | 26-frame baseline reproduced | 8 wires, field-by-field identical |
| V15 | the vanishing-point pruning changes nothing | JSON identical with pruning on/off |
| V16 | the visual hull is geometrically correct | 0.20 m tube when the cameras are not coplanar with the line; a 12.1 × 3.2 × 0.1 m sheet when they are |
| V17 | the hull is non-empty and splits the strokes | 757 732 points, 1948 components |
| V18/V19 | the two routes agree | **they do not** on `cabletest` — see above; the hull is a 2.4 m funnel that merges the cables |
| V20 | the automatic parameters do not change the result | at 207 frames `depth_tol auto` and `estimate_dirs auto` are **bit-identical** (12/12 wires); `t_max auto` moves 5 of 12 cables laterally by 0.2–1.3 m (the cables' lateral position is weakly determined here — the cameras are coplanar with them) but the verdict is unchanged |
| V25 | the fully automatic pipeline reproduces the verdict | 207 frames, `--estimate_dirs auto --t_max auto --depth_tol auto` → 12 wires: 2 embedded + 8 partial (all 0), 1 free 0.009 m, 1 unknown; **minimum = 0 m** |
| V26 | the summary's minimum counts the cables that hit the tree | `summary.min_clearance_m` = 0.0 (9 of 12 cables touch a crown), `min_free_clearance_m` = 0.0125 m — the old code reported only the latter as "the minimum", which was misleading |
| V21 | an empty hull reports no numbers | wrong ROI → `status="unknown"`, no numeric field, 24 combinations logged |
| V22 | the fallback ladder really climbs | with `--min_pts 200000` the ladder rejects τ=1 at support (4, 0.25) (109 529 pts) and climbs to support (2, 0.10) → 291 190 pts; the effective combo is recorded in `effective` and every attempt in `tried` |
| V23 | the new kernel on the full 207 frames ≡ the old kernel | 12 wires identical (p0/direction/t bit-equal), **6138 s → 536 s (11.5×)** — the old kernel no longer exists in the repo, so this one can only be re-run against an archived reference JSON |

### Output

`clearance.json`:

| key | meaning |
|---|---|
| `wires[].clearance.value_m` | the clearance in metres (`0.0` for `embedded`/`partial`) |
| `wires[].clearance.status` | `free` / `partial` / `embedded` / `unknown` |
| `wires[].clearance.min_dist_m` | raw 3D distance from the tree cloud to the observed segment |
| `wires[].clearance.infinite_line_perp_m` | the (wrong) infinite-line perpendicular, for comparison |
| `wires[].clearance.occluded_ratio` | share of the segment hidden behind a tree surface |
| `wires[].clearance.observed_len_m` | total observed length of the cable, in metres |
| `wires[].clearance.closest_point_enu` | the nearest tree point, ENU metres |
| `wires[].per_view[]` | per segment: frame, length, depth range, distance, occlusion ratio |
| `summary.min_clearance_m` | the **scene minimum** clearance — includes the `0` of the cables that run into a crown |
| `summary.min_free_clearance_m` | the minimum over the *free* cables only (diagnostic: the tightest gap that is not touching) |
| `summary` | counts per status and the minimum clearance |

With `--hull_points` (route B) the same JSON is produced with
`"method": "hull"`, one entry per hull component, plus:

| key | meaning |
|---|---|
| `wires[].clearance.hull_lower_bound_m` | strict lower bound: nearest hull point ↔ nearest tree point |
| `wires[].clearance.hull_radius_m` | median distance of the hull points from its own axis |
| `wires[].quality.shape` | `tube` / `cone` / `sheet` / `blob` |
| `wires[].quality.degenerate` | the component is geometrically unusable → `status="unknown"` |
| `wires[].quality.degenerate_reason` | why (coplanar cameras / too fat / conical spread) |
| `summary.min_hull_lower_bound_m` | the tightest lower bound over all usable components |

### Limitations

- **The clearance is a lower bound.** The tree cloud contains only the
  reconstructed *visible* surface; the back of a crown, leaves that were not
  reconstructed, and twigs are all missing.
- **Below the reconstruction noise (~2–5 cm) the number is not
  meaningful** — report "≈0 / touching", not 0.006 m.
- **Cables are straight lines here.** A real span is a catenary; over long
  spans the straight-line model drifts. Fit per span if the spans are long.
- **Only the frames where the cable was actually seen count.** Where a cable
  is hidden behind a tree the clearance is `unknown`, never an extrapolated
  number.
- **Parallel cables closer than the mask resolution cannot be separated.**
  Every wire reports its matched-frame count so an anomaly is visible.
- **The same physical cable can be detected twice.** The scan is a 1-D
  search over `t`; when two strokes of the mask describe the same cable
  (e.g. a thick blob's two edges) the greedy selection can keep both, ~12 cm
  apart. Merge wires whose segments overlap by more than half their length
  before quoting a count — in the 207-frame run, 12 wires were reported where
  11 physical cables exist.
- **Route B (visual hull) only works when the cameras are *not* coplanar with
  the cables.** Flying along a street (cameras on a line) and running cables
  along the same street is the coplanar case: the hull becomes a funnel
  (2.4 m median radius, 10.8 m wide 14 m below the wire) that swallows every
  cable into one blob. `cable_hull.py` detects this (`camera_coplanar_ratio`,
  `too_fat`, `shape="cone"`) and `cable_clearance.py --hull_points` then
  answers `unknown` instead of a number. Use route A there.
- **The same coplanarity limits route A's lateral accuracy.** With the
  cameras coplanar with the cables, a cable's *lateral* position is weakly
  determined: changing the `t` grid alone moves 5 of 12 cables by 0.2–1.3 m
  (see *Automatic parameters*). The clearance *verdict* survives that; an
  individual cable's position should not be quoted to better than ~1 m on
  such a scene. Fly the camera across the cables and both problems vanish.
- **A hull's point-to-point distance is only a lower bound**, and it is a
  *very* conservative one when the hull is fat: the funnel's radius (2.4 m)
  dwarfs the real clearance (≈0), so route B can never report "touching".
  It can only say "at most X".

---

## 3D AABB in xyxy format (meters)

### Purpose

`run_cleaning_bbox.py` produces a number of `object{id}.ply` files in its
output directory (DBSCAN-denoised subsets of the original 3DGS scene).
`bbox_3d_xyxy.py` reads those subset PLYs and exports their 3D AABBs in
**3D xyxy format `[x_min, y_min, z_min, x_max, y_max, z_max]`** expressed
in the `cameras.json` world coordinate system, in meters.

> **Important**: the `x, y, z` fields of a 3DGS PLY live in the **same
> world coordinate system as `cameras.json` `position`** (meter scale).
> This script performs **no coordinate transform** — it simply reads PLY
> vertices and computes the AABB. The result is in real-world coordinates
> (meters).

### Prerequisites

Same as `run_cleaning.py`. You need `plyfile` and `numpy`:

```bash
pip install plyfile numpy
```

> If the system `python3` complains about `libblas.so.3`, set
> `LD_LIBRARY_PATH` first, e.g.:
>
> ```bash
> LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu/blas:/usr/lib/x86_64-linux-gnu/lapack \
>   python3 bbox_3d_xyxy.py <input>
> ```

### Usage

#### Single file

```bash
# Output to a sibling JSON by default
python3 bbox_3d_xyxy.py <...>/object12.ply

# Custom output path
python3 bbox_3d_xyxy.py <...>/object12.ply -o <...>/object12.json
```

#### Batch folder

```bash
# In-place output (same-name .json next to each PLY)
python3 bbox_3d_xyxy.py <...>/output_v2/pass2/

# Output to a separate directory (recommended to keep pass2 clean)
python3 bbox_3d_xyxy.py <...>/output_v2/pass2/ \
    --output-dir <...>/output_v2/bbox_3d_xyxy/
```

### Output format

One JSON per object:

```json
{
  "source_ply": "object325.ply",
  "id": 325,
  "xyxy_3d": [-2.2016, 0.4037, 1.7274, -2.1208, 0.4883, 1.8190],
  "center":  [-2.1612, 0.4460, 1.7732],
  "size":    [0.0808, 0.0846, 0.0916],
  "total_vertices": 136
}
```

Field reference:

| Field | Meaning | Unit |
| --- | --- | --- |
| `source_ply` | Source PLY filename (provenance only) | — |
| `id` | Object id (parsed from `object{id}.ply`; `null` otherwise) | — |
| `xyxy_3d` | `[x_min, y_min, z_min, x_max, y_max, z_max]` | meters |
| `center` | `[cx, cy, cz]` — AABB center | meters |
| `size` | `[w, h, d]` — AABB side lengths | meters |
| `total_vertices` | Number of Gaussians contributing to the AABB | — |

### Full parameters

```
input_path       PLY file path or folder containing PLYs (required)
-o, --output     Output JSON path (single-file mode)
--output-dir     Output directory (batch mode; default in-place)
```

### Example

Batch-compute 3D AABBs for the 31 objects under
`test2biandianzhan/output_v2/pass2/`:

```bash
python3 bbox_3d_xyxy.py \
    <...>/output_v2/pass2/ \
    --output-dir <...>/output_v2_bbox_3d_xyxy/
```

Sample output (numerically verified to match `Bounding_box.py`):

```
[12]       object12.ply  center=(-1.969, +0.666, +0.643)  size=(0.110 x 0.104 x 0.133) m
[143]      object143.ply center=(-1.046, +0.893, -0.011)  size=(0.181 x 0.237 x 0.207) m
[146]      object146.ply center=(+0.179, +1.317, -0.749)  size=(0.279 x 0.250 x 0.311) m
[325]      object325.ply center=(-2.161, +0.446, +1.773)  size=(0.081 x 0.085 x 0.092) m
...
Batch processing complete! Success: 31/31
```

### Coordinate system verification

You can confirm that outputs are in meters with no unexpected offset:

```python
import json, numpy as np
# 1) Read cameras.json
cams = json.load(open("cameras.json"))
cam_pos = np.array([c["position"] for c in cams])
# 2) Read the 31 xyxy_3d files
import glob
mins = np.array([json.load(open(p))["xyxy_3d"][:3]
                 for p in sorted(glob.glob("output_v2_bbox_3d_xyxy/object*.json"))])
maxs = np.array([json.load(open(p))["xyxy_3d"][3:]
                 for p in sorted(glob.glob("output_v2_bbox_3d_xyxy/object*.json"))])
print("Object AABB range:", mins.min(0), maxs.max(0))
print("Camera center range:", cam_pos.min(0), cam_pos.max(0))
# Expect: all object AABBs lie within the camera-center bounding box (±0.5m tolerance)
```

### Relationship to `Bounding_box.py`

The repo also has `Bounding_box.py`, which exports `center` / `bounds_min` /
`bounds_max` / 8 corners / dimensions. Its `bounds_min` / `bounds_max` are
**numerically identical** to this tool's `xyxy_3d[0:3]` / `xyxy_3d[3:6]`.
The difference is only in output shape:

| Tool | Output | Best for |
| --- | --- | --- |
| `Bounding_box.py` | center / min / max / 8 corners / dimensions | 8-corner visualization, single-object debugging |
| `bbox_3d_xyxy.py` | 6-element xyxy_3d + center + size | Programmatic downstream use, aligned with 2D bbox concept |
