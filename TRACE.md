# Locating lost wall and room evidence

Run conversion with the existing --debug-dir option in a fresh directory per attempt.
From the checkout, replay a single debug directory or a tree of attempts with

    python -m laserscanverter.trace /path/to/latest /path/to/new-report

Use a fresh output directory. No model, GPU or IFC reader is needed for replay.
The CLI writes summary.csv, errors.json and one trace JSON per level. Incomplete
levels with a topology file produce a nonzero exit and an error entry. Attempts
without topology files are outside replay scope. Compare against the input inventory.

## Interpreting a gap

Each observed floor grid cell contributes its grid area at its center. Membership
uses local XY metres, with the floor grid increasing northward and BEV rows southward.
These are coarse sampling proxies. Boundary cells, furniture, exterior pavement and
incorrect level estimates may all generate gaps. No ground truth is assumed.
Each center receives one label, giving precedence to the furthest surviving stage.

* covered falls inside a final room excluding holes.
* no_room reached cleanup but lies outside final rooms.
* cleanup_off belonged to a selected cell removed during cleanup.
* solver_off lies in a candidate cell left inactive by optimization.
* no_cell lies outside every candidate cell. Check the floor estimate, wall evidence,
  endpoint extensions and enclosure before tuning solver weights.

Each gap lists four-connected sample centers and corresponding semantic IDs.
Minus one denotes an out-of-frame point. See SEM_CLASSES_8 in contracts.py.
Compare height_m, seen_px and wall_px to detect possible level or perception issues.
A failed export may still have valid pre-export room records.

## Following walls

Inspect wall_regions_no_face_10cm for clusters of wall-class pixels farther than
10 cm from any fitted face segment. Wall thickness, openings and arcs affect this
heuristic. Inspect face_paths to follow every fitted face through its linked edges,
solver choice, cleanup and final wall IDs. Multiple faces may share a wall. A surviving
ID does not prove full length survived. Missing lineage after merges is inconclusive.
Edges with both cell IDs negative bound no candidate cell.

New debug runs include level_N_gates.npz. In BEV row order, vertical counts in-frame
vertical planar voxels in the level, semantic_gate counts those passing pooled
structural probability, and after_rescue includes the ceiling rescue. Inspect these
rasters at a suspected wall before attributing loss to segmentation. The selection
JSON includes fitted faces, consolidated segments, extended geometry and cell rings.
An empty arrangement has no solver selection. Gate maps do not measure raw points
discarded before voxelization. Omitted levels need an independent floor inventory.

Legacy 0d4e4cd smart overlay runs require topology_observer.json. Replay checks
reconstructed polygons against logged area and assumes the original 20 mm raster
with 0.5 m padding. Gate and segment counts unavailable in older runs stay blank
or null. Use original unmodified debug files from the same attempt.
