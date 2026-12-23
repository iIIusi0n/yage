# Profiling scripts

Analysis of Synapse profiler traces and TPC assembly. Findings are in `docs/STATUS.md` and `docs/GAUDI2.md`.

Capture a trace of the step recipes on the Gaudi host (`M` is the checkpoint directory, `P` a trace directory):

```sh
hl-prof-config --gaudi2 -s steps -o "$P" -g 1-128 --invoc json
HABANA_PROFILE=1 ./target/release/examples/profile_steps "$M" 16
cd "$P"
```

Recipes: `step_b1_t1_l1024`, `step_b16_t1_l1024`, `section_<hash>` for the 512-token prompt, `verify_t3_l1024`, `draft_b1_t3_l1024`,
`follow_b16_t1_l1024`. Node names are `<guid>_<index>.<first output>` (hpu::Graph), so a regex on the output
picks a block's nodes in monolithic recipes. Reusable sections use local tensor numbers and repeat across blocks.

| Script | Shows |
|---|---|
| `trace_by_recipe.py` | device time per op type, per recipe |
| `timeline.py RECIPE` | MME/TPC busy, overlap and idle gaps of one launch |
| `layer.py RECIPE "block\.5\."` | a block's nodes in time order |
| `mme_nodes.py RECIPE` | GEMMs by output name with bandwidth |
| `engines.py RECIPE NODE [LAUNCH]` | each TPC's busy time for a node (load balance) |
| `synapse_trace.py` | the trace reader the five scripts above share |
| `bundles.py FILE.s START END` | VLIW bundles and ops per slot between two labels of `tpc-clang -S` output |
| `activity.py FILE.json ... --top 10` | per-invocation TPC and MME activity, overlap, time alone and average active TPC count |

**Block 5 alone.** `HABANA_PROFILE=1 ./target/release/examples/bench_block "$M"` captures seven invocations: one
sequence of 1, 2, 3 and 4 tokens, batches of 16 and 32 single tokens, then one sequence of 512. Without profiling
the same example reports the median of five device timing samples and a checksum of the final BF16 residuals
(synthetic residual inputs, checkpoint weights). Compare checksums only within the same toolchain and inputs.

**Activity.** `python3 scripts/profile/activity.py "$P"/*.json`, from the repository root, streams separate
SynapseAI 1.24 invocation files and pairs TPC/MME begin and end events.

- It counts the union of active intervals, excluding gaps between slices of one node.
- The span runs from the first engine start to the last engine end; idle time counts gaps with both engines
  inactive.
- An op's time alone excludes overlap with the other engine type.
- Average active TPCs divides summed core time by wall time while that op is active. It measures concurrency, not
  how many instruction slots each TPC filled.
- Check the unmatched event count before using the totals, and use untraced runs for throughput.
