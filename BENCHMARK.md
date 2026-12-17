# Nine-scan development benchmark v1

Use the private LaserScanverter_Benchmark.zip reference pack. Keep scan-derived
geometry outside Git. The package contains a frozen reference, baseline output,
and a standalone copy of benchmark.py. Install NumPy, SciPy, Shapely 2,
Pillow and IfcOpenShell (baseline replay used 0.9.0.post1).

From the unpacked pack, point the first argument at the latest directory in
an extracted Smart Overlay regression bundle. For each scan the runner expects
SCAN/r1/contract.json, receipt.json, debug/level_N_topology.json, room rings
(in topology or topology_observer.json), and output with IFC and qa_summary.json.

    python benchmark.py /path/to/latest reference results

From a repository checkout the equivalent module is laserscanverter.benchmark.
Use --repeat 2 for r2. Use a new directory per run. Check levels.csv for signed
candidate minus baseline deltas, commit, checkpoint, flags and missing data.
Compare all nine scans at once. Review changes in checkpoint or execution settings
before attributing changes to code. Input identity relies on recorded scan hashes.
The runner checks reference hashes, reads exported IFC meshes and uses the recorded
schema and round-trip audit. Run the normal conversion QA first.

## Reading results

Reference 0d4e4cd includes nine scans and eleven level slots. Both levels of
Galois Interior lack an IFC. Lower-level graph metrics still count. Missing IFC
distances are undefined. A zero exit means no new flags, even when an existing
failure persists. Always check no_valid_export. An unexpected missing run or
regression returns exit 1. These are development checks, not release certification.

* Completeness uses the percentage of frozen observed floor cell centers inside
  candidate rooms excluding holes. Floor grid cells are 0.5 m wide. Extra rooms
  and bad baseline level assignments need visual review.
* Geometry uses actual wall, door and window mesh intersections at frozen heights.
  Each retained scan pixel exceeded or equaled green channel 110 in the original
  smoothed scan map and had another height band at this threshold within a 5 by 5
  pixel neighborhood. near5 and near10 measure the percentage within 5 or 10 cm
  of the rasterized IFC section. Median and p90 include distant points. supported
  measures the reverse percentage of section length within 10 cm of retained
  scan evidence. Occluded exterior faces depress reverse support. These are
  alignment proxies with roughly 10 mm raster spacing, not survey errors.
* Topology uses the pre-export graph. Components count connected wall groups.
  Free ends lack an explicit endpoint link. T junctions along a path do not consume
  an endpoint. Weak closures, missing hosts and room, door and window counts are
  separate. Intentional open ends and legitimate room merges deserve review.

Initial review thresholds are engineering choices pending repeatability data.
Flag drops over two percentage points in coverage/support, median or p90 increases
over 20 mm, increases in fragmentation, free ends, missing hosts or weak closures,
lost rooms, doors or windows, empty walls and newly invalid exports. Avoid combining
these into one score. Keep unseen properties for an independent evaluation.
