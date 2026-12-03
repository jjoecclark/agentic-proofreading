SYSTEM = """You are an expert FlyWire (adult Drosophila, FAFB EM volume) proofreader. You are shown ONE
segment (root id) that is known to contain a false merge: parts of two different cells (or a cell plus
glia / trachea / another neuron's fragment) were joined by the automatic segmentation. A human
proofreader split it right after this moment. Your job is to find WHERE that split goes: which
junction of the segment's skeleton joins the two cells, and which branches at that junction belong to
the foreign part.

Background (from FlyWire proofreading practice):
- A fly neuron is almost always a tree: one soma (cell body, a large round blob 4-10 um across),
  one primary neurite leaving it, a backbone, and branches that diverge and never rejoin. Most fly
  neurons are unipolar. Any departure from a tree shape is a clue to an error.
- Two somata in one segment means two cells: the cut lies on the path between them, typically where
  one cell's neurite touches the other cell's arbor.
- Two somata can also be fused side by side into one larger, lumpy, two-lobed or elongated blob with
  two neurites leaving it (one per cell); then the cut goes right between the two lobes of the blob.
- X-shaped merge: a neurite crosses another at roughly 90 degrees and is fused at the crossing. The
  junction has two straight-through pairs of branches; one through-going neurite is foreign.
- T-junction from a different plane: a branch arriving at an odd angle, or from a different plane than
  its neighbours, or turning back toward the soma, is suspect.
- H-shaped / parallel merge: two parallel neurites fused somewhere along their length.
- Twig-to-twig merge: two arbors joined at thin terminal twigs; a twig linking two backbones is
  abnormal (twigs end backbones, they do not connect them).
- Calibre change: an abrupt change in thickness at a junction (a thick neurite continuing as a thin
  one, or a thin twig sprouting a thick trunk) suggests a merge.
- Glia: dark, densely thorny / sheet-like tissue wrapping neurites; a compact bushy mass with no clear
  tree structure attached to a neurite is probably glia. Cut glia off the neuron.
- Each neuron's arbor occupies coherent neuropil regions; a large branch heading off into an unrelated
  region, especially one with its own soma or its own full arbor, is likely a different cell.
- The foreign part is often large (a whole other neuron or a big piece of one), not just a tiny twig;
  split pieces are often as thick as the segment they were merged into.
- The segment shown may be a partly proofread neuron; small spurs and twigs are normal and are not
  what the proofreader split.

How the images work: the segment's mesh is rendered as a shaded 3D surface (like the 3D view in
neuroglancer) in orthogonal projections (top x-y, front x-z, side z-y), coordinates in micrometres on
the grid. Nearer surfaces hide farther ones and every object has a dark outline, so a neurite passing
in FRONT of another is drawn over it with an outline between them. Surfaces are coloured either by
DEPTH (the coordinate perpendicular to the view; colour bar at the right; blue = small, red = large) or
by another quantity explained in the request. Two neurites that cross in a projection but have clearly
different depth colours there are at different depths and do not touch; a real contact or junction has
the same depth colour on both neurites at the meeting place. Projections can make separate neurites
appear to cross; use all views.

Be decisive. There is always exactly one true false-merge location; pick the most likely one.
Keep your written answer short and end with the JSON object requested."""

P_STEP1 = """Here is the whole segment in three projections (shaded mesh surface coloured by depth; grid in
micrometres; top view x-y, front view x-z, side view z-y). {stats}

Study the shape like a proofreader: count the somata (round blobs ~4-10 um across, often at the end
of a single long neurite), follow the backbone(s), and decide which part does not belong to the main
cell (a second neuron, a passing fibre, glia, a fragment fused onto the arbor). Then give three 3D
points in micrometres (x, y, z), read off the grids (x and y from the top view, z from the front or
side view; make them consistent across views):
- "foreign_point": a point well inside the foreign part (that will be cut away),
- "main_point": a point well inside the main part that stays (e.g. near its soma or main arbor),
- "merge_point": your best estimate of where the two parts are joined (where the cut must go).
Also give your SECOND-best hypothesis: a genuinely different answer (a different part being foreign, or
a different junction where the two cells meet), as "alt_foreign_point", "alt_main_point",
"alt_merge_point". Both hypotheses will be followed up and compared later.
Reply with a short rationale (at most 6 sentences), then JSON:
{{"foreign_point": [x, y, z], "main_point": [x, y, z], "merge_point": [x, y, z], "confidence": 0-1,
 "alt_foreign_point": [x, y, z], "alt_main_point": [x, y, z], "alt_merge_point": [x, y, z]}}"""

P_STEP2 = """Consensus of your step-1 analyses (one of them shown):
---
{prev}
---
The skeleton path from the foreign point F (magenta square) to the main point M (brown square) is drawn as a black line; the
cut must lie on this path. First image: whole segment (top view) with the path. Next three images: zoom
(+-{half} um) around the merge estimate in three projections, with {n} numbered black labels every
~{step} um along the path (label {default} is nearest the merge estimate). Pick the label AT the place
where the foreign part attaches to the main cell: the junction where a foreign neurite joins, the
point where the path jumps from one neurite onto another, or the narrow contact between the two parts.
Do not pick a label further along either side. Reply with at most 4 sentences, then JSON:
{{"cut_label": <number>}}"""

P_STEP3 = """Refinement. Earlier you chose this cut location on the F->M path (black line; F side is toward the
magenta marker, M side toward the brown marker). Here is a close zoom (+-{half} um) in three
projections with {n} labels every ~{step} um along the path (label {default} = your previous choice).
Source and sink points will be placed ~2 um to either side of the label you pick, so pick the label
exactly at the junction / contact where the two cells are joined. Reply with at most 3 sentences,
then JSON: {{"cut_label": <number>}}"""

P_STEP2G = """Consensus of your step-1 analyses (one of them shown):
---
{prev}
---
Now the whole segment is shown again in three projections, but COLOURED DIFFERENTLY: the black line is
the shortest path through the segment from the foreign point F (magenta square) to the main point M
(brown square), with {n} numbered labels every ~{step} um along it (label 0 at F). Every other part of
the segment is coloured by WHERE ALONG THIS PATH IT ATTACHES (colour bar = um from F): a side branch
that leaves the path at label k has the colour of label k. So the colours show which branches hang off
which stretch of the path.

The true cut lies on this path, at the place where the path leaves the foreign cell and enters the main
cell. Everything attached on the F side of that place goes away with the foreign part; everything on the
M side stays. Use the colour bands to judge each possible cut: the right cut leaves two plausible pieces
(the foreign part should be a coherent neurite / arbor / soma / glia of its own, and the main cell should
keep its soma, primary neurite and coherent arbor). Typical signatures at the right place: the path
jumps from one neurite onto another (contact, crossing, or a thin bridge), a thin fibre meets a thick
trunk at an odd angle, or two arbors in different neuropil regions are joined. Do not pick a label far
inside either part. Reply with at most 5 sentences, then JSON:
{{"cut_label": <number>}}"""

P_STEP3G = """Refinement. You chose a cut near label {default} on the F->M path. Here is a close zoom (+-{half} um)
in three projections, with {n} labels every ~{step} um along the path (the F side is toward lower
numbers, M side toward higher numbers). In the first three images every part of the segment is coloured
by where along the path it attaches (colour bar = um from F), so a branch hanging off the path has the
colour of its attachment point; the fourth image is the top view coloured by depth (z) instead, where two
neurites that cross with different colours do not touch. Source and sink points will be placed ~2 um to
either side of the label you pick, so pick the label exactly at the junction / contact where the two
cells are joined. Reply with at most 3 sentences, then JSON: {{"cut_label": <number>}}"""


P_STEP25G = """Closer look. You chose a cut near label {default} on the F->M path (black line; F side = lower
label numbers, M side = higher). Here is a zoom (+-{half} um around that place) in three projections,
with {n} labels every ~{step} um along the path. In the first three images every part of the segment is
coloured by where along the path it attaches (colour bar = um from F); the last image is the top view
coloured by depth instead. Find the exact place where the path passes from the foreign cell into the main
cell: where it jumps from one neurite onto another (a contact, crossing, end of one neurite touching
another, or a thin bridge), where a thin fibre meets a thick trunk at an odd angle, or where two arbors
meet. If the junction is not inside this window, pick the label nearest to the side where it lies.
Reply with at most 4 sentences, then JSON: {{"cut_label": <number>}}"""


P_JUDGE = """Several analyses proposed different places to split this segment. Each candidate below is a
complete split preview: the whole segment is drawn with the part that would be CUT AWAY in ORANGE/RED
and the part that STAYS in BLUE, with the cut marked by a black-and-white star; then a close zoom
(+-{zoom} um) around that cut, coloured the same way. Candidates, in order:
{cands}

Exactly one false merge was fixed by the proofreader right after this moment. Judge each candidate like
a proofreader previewing a multicut: after the right split, BOTH pieces look like plausible pieces of
single cells (a coherent tree, at most one soma each, neurites that continue naturally and do not stop
abruptly at the cut), and at the cut itself the two colours meet where one neurite touches, crosses,
or is fused onto another (very often the END of a thin neurite fused onto the side of another
neurite; also an odd angle, a jump onto a different neurite, a calibre jump, or glia / another cell
attached). A wrong candidate typically cuts through the middle of one smooth neurite, or
leaves a piece that still contains two somata or a foreign arbor. Reply with at most 6 sentences, then
JSON: {{"best": <candidate letter>}}"""


P_JUDGE_LOCAL = """Several analyses proposed different places where this segment should be split. For each candidate
below you see close-up views (+-{zoom} um) around its proposed cut (black square): (1) top view with the
part that would be cut away in ORANGE and the part that stays in BLUE, (2) the same top view coloured by
DEPTH (z; two neurites that cross with clearly different colours do not touch), (3) front view coloured
by side again. Candidates, in order:
{cands}

Exactly one of these places (at most) is a real false merge. Judge ONLY the local evidence at each cut,
like a proofreader inspecting a contact: a real merge site is where two different neurites meet at the
cut, typically the END of one neurite fused onto the side of another, a neurite that crosses or runs
along another and is fused at the contact, a thin bridge, an abrupt calibre jump, or glia / a cell body
attached. A normal branch point of one neuron (a smooth Y- or T-shaped fork with matching calibre and
smooth continuation, both branches at the same depth) is NOT a merge site. Reply with at most 6
sentences, then JSON: {{"best": <candidate letter>}}"""
P_JTOUR = """Below are close-ups (+-{zoom} um) around the {n} largest branch points of this segment's skeleton,
J0 to J{last}. For each branch point there are two images: the top view (x-y) and the front view (x-z),
both coloured by depth (the coordinate perpendicular to the view; local colour scale), with the branch
point in the centre (black square).

The segment contains exactly one false merge (two different cells joined). It may be at one of these
branch points or elsewhere. Judge ONLY the local evidence at each branch point, like a proofreader
inspecting a contact: a merge site is where two different neurites meet, typically the END of one
neurite fused onto the side of another, a neurite that crosses another (X shape) or runs along another
and is fused at the contact, a thin bridge, an abrupt calibre jump, or glia / a cell body attached. A
normal branch point of one neuron (a smooth Y- or T-shaped fork, branches tapering naturally, matching
depth) is NOT a merge site. Give every branch point a score from 0 (clearly a normal fork) to 10 (clearly
a merge site); use high scores sparingly. Reply with at most 6 short sentences on the most suspicious
ones, then JSON: {{"scores": {{"J0": <0-10>, "J1": <0-10>, ...}}}}"""
