# Origami Module Index (`domain.py` & `genome.py`)

Peer-review navigation index (ID 8-3) mapping all top-level classes and functions in the two large origami geometry modules (`milcy/origami/domain.py` and `milcy/origami/genome.py`) with exact line ranges and responsibilities.

For quick interactive symbol lookup, you can also run:
```bash
python .agents/code_index.py outline milcy/origami/domain.py
python .agents/code_index.py outline milcy/origami/genome.py
```

## Module Overview

| Module | Role |
| --- | --- |
| `milcy/origami/domain.py` | Core origami geometry primitives, 2D/2.5D polygon clipping, layer-order resolution, grip/self-intersection checks, and physical paper-foldability constraints. |
| `milcy/origami/genome.py` | Parametric crease-pattern genome representation, 3D mesh folding/reconstruction, 4-valent gusset geometry, and inertia/panel export. |
| `milcy/origami/adapter.py` | Bridges `ParametricOrigamiConfig` to `AircraftCandidate`, 3D mesh, inertia tensor, and `validate_tier0` gate. |
| `milcy/origami/compiler.py` | Compiles parametric origami specifications into 9–19 step crease sequences and verifies Kawasaki/Maekawa/Gallivan/2.5D replay. |
| `milcy/origami/kernel_25d.py` | Sequential 2.5D polygon-folding kernel (half-plane clipping and reflection matrices). |

## `milcy/origami/domain.py` (2389 lines)

### Classes

| Symbol | Lines | Summary |
| --- | --- | --- |
| `Crease` | L264–L288 | A single crease line of the flat pattern. |
| `CreaseLink` | L292–L298 | A shared edge between two faces, produced by cutting along a crease. |
| `Face` | L302–L321 | A convex piece of the sheet in its current three-space shape. |
| `HingeNode` | L325–L334 | A node of the hinge tree produced by the crease pattern compiler. |
| `CreasePattern` | L338–L351 | A compiled flat pattern: convex faces plus the hinge tree. |
| `FoldedFace` | L806–L819 | A face of the sheet after the hinge tree has been evaluated. |
| `LayerAssignment` | L949–L957 | Stack index of every folded face plus the reference normals. |
| `OrigamiMesh` | L1358–L1419 | A renderable origami mesh with per-vertex shading data. |
| `_MeshBuilder` | L1422–L1496 | Accumulates vertices / normals / uv / indices for the origami mesh. |
| `_RollSample` | L1500–L1508 | One sample of a rolled crease fold. |
| `_FaceSkin` | L1917–L1922 | The top / bottom boundary rings of one face plus its cut edges. |

### Top-Level Functions

| Symbol | Lines | Visibility | Summary |
| --- | --- | --- | --- |
| `_sub2` | L162–L163 | internal | — |
| `_cross2` | L166–L167 | internal | — |
| `_len2` | L170–L171 | internal | — |
| `_add3` | L174–L175 | internal | — |
| `_sub3` | L178–L179 | internal | — |
| `_scale3` | L182–L183 | internal | — |
| `_dot3` | L186–L187 | internal | — |
| `_cross3` | L190–L195 | internal | — |
| `_len3` | L198–L199 | internal | — |
| `_unit3` | L202–L206 | internal | — |
| `_finite3` | L209–L211 | internal | True when every component of ``v`` is a finite number. |
| `_mat_mul` | L214–L231 | internal | — |
| `_mat_apply` | L234–L239 | internal | — |
| `_mat_identity` | L242–L243 | internal | — |
| `_rot_axis_angle` | L246–L256 | internal | Rodrigues rotation matrix about a unit ``axis``. |
| `_sheet_to_3d` | L259–L260 | internal | — |
| `_crease_frame` | L359–L384 | internal | Current origin, axis and side normal of a crease line. |
| `_rotate_polygon` | L387–L397 | internal | Rotate a world space polygon about a line. |
| `_apply_fold` | L400–L416 | internal | Rotate ``face`` about a crease line given in world space. |
| `_map_flat` | L419–L423 | internal | Map a flat pattern point into the current three-space of a face. |
| `_split_polygon_3d` | L426–L473 | internal | Cut a planar polygon with a world space line. |
| `_clip_segment_3d_halfspace` | L476–L496 | internal | Clip 3D segment (p0, p1) to the positive or negative half-space of (origin, side). |
| `_clip_segment_to_poly_edges_3d` | L499–L548 | internal | Return the sub-segment of (p0, p1) lying collinearly on any edge of ``poly``. |
| `_rotate_link_endpoints` | L551–L555 | internal | — |
| `_compile_pattern` | L558–L760 | internal | Cut the sheet along every crease and evaluate the fold programme. |
| `fold_sequence` | L763–L781 | public | Return the ordered fold programme (the hinge tree) of a pattern. |
| `_signed_phi` | L784–L789 | internal | Signed rotation angle (degrees) applied to the moving half plane. |
| `_symmetric_phi` | L792–L797 | internal | Signed rotation of one half of a symmetric crease. |
| `_fold_faces` | L822–L843 | internal | Describe every compiled face for the layer assignment. |
| `_poly3d_centroid` | L846–L850 | internal | Area-weighted centroid of a planar polygon. |
| `_poly3d_area` | L853–L865 | internal | Area of a planar polygon (Newell). |
| `_face_normal` | L868–L880 | internal | Newell normal of a planar polygon (right-hand winding). |
| `_project_polygon` | L888–L897 | internal | Project a planar polygon onto the plane perpendicular to ``normal``. |
| `_convex_overlap` | L900–L917 | internal | Separating-axis overlap test for two convex polygons. |
| `_convex_overlap_sat` | L920–L945 | internal | SAT core for convex overlap after 2D AABB rejection (shared by _convex_overlap and assign_layers). |
| `assign_layers` | L960–L1349 | public | Order the folded faces into a stack and derive their layer index. |
| `_cubic_bezier` | L1511–L1521 | internal | — |
| `_cubic_bezier_tangent` | L1524–L1533 | internal | — |
| `_line_intersection_3d` | L1536–L1559 | internal | Intersection of the line ``p + s*d1`` with the line ``q + u*d2``. |
| `_roll_samples` | L1562–L1629 | internal | Build the samples of a rolled crease fold. |
| `build_mesh` | L1632–L1649 | public | Build the folded origami mesh of one archetype. |
| `compile_creases` | L1652–L1671 | public | Compile an arbitrary fold programme into a folded crease pattern. |
| `build_pattern_mesh` | L1674–L1905 | public | Build the renderable mesh of an already compiled fold programme. |
| `_uv_of` | L1908–L1913 | internal | Planar UV used for the procedural paper grain. |
| `_build_face_skin` | L1925–L2044 | internal | Build the boundary rings of a face. |
| `_assign_elastic_weights` | L2047–L2076 | internal | Fill the spanwise bending weight and the chordwise twist weight. |
| `_camber_weight` | L2079–L2095 | internal | How far a point sits from the nearest crease line (0 .. 1). |
| `_crease_weight` | L2098–L2106 | internal | Weight of a vertex relative to the crease lines of its own face. |
| `_point_segment_distance_3d` | L2109–L2116 | internal | — |
| `_match_link` | L2119–L2128 | internal | Find the crease link that produced the polygon edge ``a -> b``. |
| `_same_point3` | L2131–L2134 | internal | — |
| `_sheet_plane_to_uv` | L2143–L2145 | internal | Convert a point of the sheet plane (x, z) into flat pattern (u, v). |
| `_uv_to_sheet_plane` | L2148–L2150 | internal | Convert a flat pattern point (u, v) into the sheet plane (x, z). |
| `_clip_line_to_rect` | L2153–L2192 | internal | Clip a line to the sheet rectangle in the sheet plane. |
| `_perpendicular_bisector_3d` | L2195–L2205 | internal | Midpoint and direction of the bisector of two points in the sheet plane. |
| `_corner_crease` | L2208–L2223 | internal | Crease that folds the upper corner onto the centre line. |
| `_mirror_crease` | L2226–L2231 | internal | Mirror a crease across the vertical centre line of the sheet. |
| `_collar_crease` | L2234–L2266 | internal | Crease that folds the slanted edge of the nose onto the centre line. |
| `mesh_payload` | L2269–L2307 | public | Serialise a folded mesh into a JSON friendly payload. |
| `apply_aeroelastic` | L2310–L2344 | public | Deform a mesh with the passive aero-elastic bending and twist. |
| `build_pattern` | L2347–L2366 | public | Compile the flat crease pattern of one archetype. |

## `milcy/origami/genome.py` (1745 lines)

### Classes

| Symbol | Lines | Summary |
| --- | --- | --- |
| `FoldStep` | L128–L197 | One fold operation of the programme. |
| `OrigamiGenome` | L201–L221 | A complete fold programme for one sheet of paper. |
| `GenomeGeometry` | L225–L275 | The solid a genome folds into, with its mass properties. |
| `GripThresholds` | L279–L322 | The minimum conditions a folded sheet has to meet to be throwable. |
| `GripReport` | L326–L358 | The outcome of the geometric filter for one folded sheet. |

### Top-Level Functions

| Symbol | Lines | Visibility | Summary |
| --- | --- | --- | --- |
| `_clamp` | L364–L365 | internal | — |
| `_random_crease_line` | L368–L388 | internal | A crease line drawn uniformly from the sheet. |
| `_family_crease_line` | L391–L423 | internal | A crease line drawn from one of the classic fold families. |
| `random_genome` | L430–L516 | public | Generate a random fold programme. |
| `mutate_genome` | L519–L578 | public | Return a mutated copy of ``genome``. |
| `crossover_genomes` | L581–L645 | public | Union crossover: the child's crease set is the union of the parents'. |
| `repair_by_mutation` | L648–L672 | public | Repair an individual by repeated mutation until it passes the grip filter. |
| `genome_from_creases` | L675–L727 | public | Wrap an existing crease programme into a genome. |
| `genome_from_archetype` | L730–L751 | public | The fold programme of one of the classic archetypes, as a genome. |
| `_fold_sense` | L754–L772 | internal | Resolve the fold sense of one step from a ``fold_type`` field. |
| `genome_from_dict` | L775–L849 | public | Rebuild a genome from its JSON representation. |
| `genome_to_creases` | L855–L881 | public | Translate a genome into the crease list of the folding engine. |
| `symmetry_side` | L884–L892 | public | Map a symmetry mode onto the engine's ``side`` convention. |
| `_group_order` | L895–L908 | internal | Stack order hint per group derived from the layer order rules. |
| `_clip_poly3d_z` | L911–L924 | internal | Clip a 3D convex polygon against half-space z <= z_lim (or z >= z_lim). |
| `fold_genome` | L927–L1105 | public | Execute a fold programme and return the resulting solid. |
| `_fold_faces` | L1108–L1112 | internal | Local import shim so the engine internals stay private. |
| `_solid_bounds` | L1115–L1125 | internal | — |
| `_planform_area` | L1128–L1145 | internal | Planform (silhouette shadow) area of the folded solid on the XZ plane without double-counting stacked layers. |
| `_point_in_polygon3d` | L1151–L1166 | internal | Is ``point`` *strictly* inside the planar polygon ``polygon``? |
| `_project_2d_dom` | L1167–L1169 | internal | — |
| `_point_in_polygon3d_precomp` | L1170–L1186 | internal | — |
| `_point_segment_distance_2d` | L1189–L1200 | internal | Distance from a point to a segment in the plane. |
| `_dominant_axis` | L1203–L1209 | internal | — |
| `_segments_cross` | L1212–L1243 | internal | Do the two segments cross *through* each other? |
| `_separated_polygons` | L1246–L1269 | internal | The panel polygons with the layer stack separated. |
| `detect_penetrations` | L1272–L1360 | public | Find the panels that pass through each other. |
| `_segment_pierces_polygon` | L1363–L1387 | internal | Test whether segment (p1, p2) pierces strictly through the interior of poly. |
| `_panels_intersect` | L1390–L1432 | internal | Does one panel pass through the other? |
| `adjacent_panel_pairs` | L1438–L1546 | public | The panel pairs that share a crease and therefore touch legitimately. |
| `evaluate_grip` | L1549–L1724 | public | Decide whether the folded sheet can actually be thrown by hand. |
