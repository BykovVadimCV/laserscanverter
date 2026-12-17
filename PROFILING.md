# Scan profiles

Run from the repository root with a scan or a metric XYZ archive containing xyz.

    python -m laserscanverter.profile_scan scan.e57 out.json --level 0 2.8 --level 3 5.8

Supply floor and ceiling Z in shifted scan metres. Each interval excludes 15 cm
at each slab. Verify boundaries independently, particularly on stepped levels.
E57 input uses the streaming reader without neural inference or reflection removal.
Native counts accumulate per occupied 10 cm XY column per level across chunks.
Memory scales with occupied columns plus the sample cap. NPZ inputs may already
be subsampled, so native counts are omitted.

The remaining features use a uniform sample of up to two million finite points
per building. Use identical sampling budgets and comparable floor areas for
synthetic comparisons. Every distribution reports n and p05, p25, p50, p75, p95.
Null means insufficient evidence. Coordinate quantization and point density
influence all surface measurements.

* Surface statistics sample up to 20,000 point-weighted anchors per level. PCA
  uses up to 32 neighbors within 10 cm including the anchor. At least 12 points
  and two nondegenerate axes are required. Residual is RMS distance to a local
  plane in mm. Spacing is nearest other sample distance. Planarity is the gap
  between the two smallest covariance eigenvalues divided by the largest.
  Vertical planar samples require planarity ≥0.30 and absolute normal Z <0.25.
  Edges, mixed materials and registration contribute to residuals.
* Columns use ten equal relative height bins. At least ten returns qualify a
  column. Persistent support occupies eight or more bins. Mid-only observations
  lack both upper and lower outer pairs of bins. Bracketed columns have returns
  in both end regions. Interruption counts empty bins between first and last
  returns. These indicate potential clutter and visibility gaps. Openings,
  sampling and sensor position also cause gaps. Neither proxy measures true
  ray occlusion or ground-truth furniture.

Compare distributions per property and scanner family before pooling. Retain
failed conversions in calibration. Never use predicted semantic labels as
independent ground truth.
