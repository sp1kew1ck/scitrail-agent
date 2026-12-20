# Benchmark inputs

The 12 formal cases cover three source families and four case types. Two separate cases are for development. See the case manifest for target commands and the gold manifest for the manually specified focus values. The scorer extends that manifest with family-level labels.

- nanoGPT, MIT, commit 3adf61e154c3fe3fca428ad6bc3818b27a3b8291. Snapshot includes the training entry, character data preparation, configurator, model and target config.
- PyTorch examples, BSD-3-Clause, commit acc295dc7b90714f1bf47f06004fc19a7fe235c4. Snapshot comprises the word_language_model subproject.
- PyTorch Geometric, MIT, commit 767ddba738b9203640c7b94279afaf7cfe210e1e. Snapshot includes the GCN example and relevant operators and transforms.

Each upstream license is included alongside its snapshot. Paper method cards are original summaries with links in the runner. Stale README snippets are explicit benchmark perturbations, separate from upstream files.

The probe rebuilds literal CLI declarations or config assignments from the pinned code. The resume case supplies an explicit small checkpoint metadata fixture. The nanoGPT Block probe reads the actual comprehension and evaluates its range using the effective layer count. PyG uses an extracted controlled source snapshot and a configuration probe. These observations establish configuration behavior. Full PyTorch or PyG forward passes and training are outside this experiment.

Three review cases are nano-resume (metadata overrides a CLI layer count), wlm-tied (recurrent weight sharing), and pyg-gdc (GDC changes where graph normalization occurs).

## Course v2 · unified evaluation

The [public input](course-v2.json) and [scoring rubric](course-v2-gold.json) list the same 15 cases. Twelve retain the prior targets; they informed predecessor development. Three further cases use pinned snapshots of Lightning Hydra Template (MIT), TorchVision (BSD-3-Clause), and scikit-learn (BSD-3-Clause). Source and upstream licenses are in sources/hydra, sources/vision, and sources/sklearn. The same scorer and denominator cover the full set.

A public row contains an ID, a snapshot path relative to bench, and a task. The task contains revision, cwd, ordered argv, focus, question, paper (an array of supplied method statements), and named observations if available. An observation should give source, verification level, the exact cwd and argv it applies to, and results as metadata or assertions. Observation assertions describe the executed probe or fixture. They are visible input evidence. The rubric separately defines accepted values, source anchors, document references, graph relation types and the first scored checkpoint. A formal run binds the runtime, manifests and source snapshots to course-v2.freeze.

The new observations cover offline Hydra composition, the TorchVision test-only branch with recording stand-ins, and synthetic scikit-learn data with a fixed seed. scripts/observe_course_v2.py records their exact scope. They do not require model weights or training datasets. No evaluator is imported by the public analyze entry point.

## Course v3

The same 15 target invocations and revisions are specified in course-v3.json. Every case has one or more explicit runtime questions under claims, with a public answer type and checkpoint. Historical documentation is tagged reference. Probe results that disclose the target behavior are retained in the separate rubric for inspection. A checkpoint fixture may still supply data whose consumption must be traced.

The isolated rubric checks typed values, source lines and selected paths. The method array is scored item by item. For example, the TorchVision test-only EMA claim requires both the test-only guard and the EMA call within that branch. A training-loop EMA call does not qualify. Graph scoring binds directed endpoints to active facts and checks a reference supporting the relation. It does not semantically grade arbitrary prose or graph edge labels.

The runner verifies a freeze digest for the public inputs, snapshots and runtime. The scorer verifies the rubric digest independently. Use python -m scitrail.course_v3 score --out runs/course-v3. A partial archive is for engineering inspection; a complete comparison has 15 finished traces per group.

## Course v4 · primary behavior and document delivery

The unified set retains the 15 pinned invocations from course-v3.json. The [v4 rubric](course-v4-primary.json) assigns one to three primary behaviors to each case by its experiment objective. These are evaluator-side annotations. The entry is checked against the actual script path and pinned snapshot. Each primary behavior requires the correct typed value and one sufficient source proof from the active fact. A proof can combine several source lines, and multiple sufficient paths are allowed. Only numbered excerpts matching the pinned source can satisfy a proof. When two allowed representations answer the same behavior, a conflicting active answer prevents success.

Core task success requires all primary behaviors of a case and the correct entry. Document completion, document delivery with required references and graph relations, and the intersection of core task success with document delivery are reported alongside it. Supplemental facts and methods still contribute to the v3 atom diagnostics and checkpoint F1. There is no global percentage cutoff.

To re-score all 45 archived Kimi trajectories with the new protocol, run:

~~~powershell
uv run --no-sync python -m scripts.prepare_course_v4_rubric
uv run --no-sync python -m scripts.score_course_v4
~~~

The v4 directory is a retrospective re-score. The v3 freeze, original scores, and inputs remain available. A future confirmation run should freeze the primary behaviors and rubric before collecting its trajectories and use the same definitions for every mode.
