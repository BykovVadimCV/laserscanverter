# Experimental paired reconstruction

Default conversion still uses the neural checkpoint. For the comparison, run each
command in a fresh output directory with the same E57, chunk size and thread count.

    python -m laserscanverter.cli convert input.e57 --perception neural --checkpoint best_wall.pt --out-dir A/output --debug-dir A/debug --strict-qa
    python -m laserscanverter.cli convert input.e57 --perception geometry --out-dir B/output --debug-dir B/debug --strict-qa

Geometry bypasses checkpoint loading and neural inference. It uses a 2 cm grid with
14 measured channels. A 4 cm neighborhood combines separated height bands,
ceiling contact, vertical continuity, planarity and axial normal coherence.
Components shorter than 30 cm by bounding-box diagonal are suppressed. Scores
are heuristic and uncalibrated. Nearby observed floor returns supply room
support within the level hull. The raw seen mask is saved separately from the
solver support mask. Geometry provides no learned door, window or stair scores.
Physical opening checks remain active. Stair voids depending on class 7 are
unavailable in this mode.

Both modes share level estimation, reflection filtering, HYSAC, arrangement,
MILP, opening profiling and IFC export. The experiment compares perception
systems, including their evidence gates. Shared upstream failures can persist.
Never treat higher room count alone as recovery. Compare floor coverage, reverse
support, distance tails, free ends, openings and visual overlays together.
