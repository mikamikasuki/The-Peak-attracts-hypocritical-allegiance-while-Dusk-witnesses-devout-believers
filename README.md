# The Peak Attracts Hypocritical Allegiance, While Dusk Witnesses Devout Believers

###### 《巅峰产生虚伪的拥护，黄昏见证虔诚的信徒》

[https://zenodo.org/records/25214329](https://zenodo.org/records/25214329)

[![CI](https://github.com/mikamikasuki/The-Peak-attracts-hypocritical-allegiance-while-Dusk-witnesses-devout-believers/workflows/CI/badge.svg)](https://github.com/mikamikasuki/The-Peak-attracts-hypocritical-allegiance-while-Dusk-witnesses-devout-believers/actions/workflows/ci.yml) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25214329.svg)](https://doi.org/10.5281/zenodo.25214329)

Reproduction code, numerical experiment records and frozen protocols for the paper. The study uses frozen general-purpose LLMs that issue numerical robot commands directly. From the same candidate menus, it measures what search selects, how the robot and its contact environment respond, and what the robot must measure to decide whether extra search is worth its cost. **KUN** uses admissible response sets to certify a budget or abstain.

## Quick start

Use Python 3.12. The replay runs offline after dependency installation.

```sh
python -m pip install -r requirements.txt
python reproduce.py
```

The replay checks the release hashes and recomputes the following from the numerical records.

- **Peak and Dusk.** Twenty-four Peak scenes, the sparse and restored verifier curves at budgets 1 and 16, and the four-arm success patterns of 256 insertion commands.
- **Staged spring.** Frozen critical-ratio predictions, eight observed sign reversals, and five certified reversals.
- **Held-out cam.** Both integration grids and the certification comparison. Onset-first and plateau-first certify the same 104 natural-menu cases with 112 and 212 reads, respectively, and zero wrong certificates.
- **Random fixtures.** Forecast intervals and probe decisions across 96 fixtures, with all six forecast exchanges observed. Rank-aware and rank-blind policies make 360 and 348 correct decisions, respectively, with zero wrong calls.
- **Two-provider confirmation.** Independent energy-window labels and exact subset scores for 765 menus and 12,240 command–receiver outcomes. The replay checks 74 certified reversals among 80 observed and 1,437 exact budget certificates among 1,530 budget decisions under the confirmatory procedure. It also checks the selected cell of the separately defined KUN precision–price frontier.

## Records and protocols

| Paper evidence | Records | Frozen design |
| --- | --- | --- |
| Peak verifier and Dusk factorials | `processed_data/natural_contact_expanded`, `b57_compensation_confirmation`, and `braking_natural_holdout` under `processed_data` | [Peak](preregistrations/sol_medium_contact_expansion.md), [insertion](preregistrations/b57_compensation_confirmation.md), [stopping](preregistrations/braking_natural_holdout.md) |
| Winner-invariant spring and matched damping | `progressive_contact_switch`, `dissipative_contact_transfer`, `spatial_dissipation_crossover` | [spring](preregistrations/progressive_contact_switch.md), [matched dampers](preregistrations/spatial_dissipation_crossover.md) |
| Onset sensing and random fixture prediction | `cam_budget_transfer`, `random_fixture_prospective` | [cam](preregistrations/cam_budget_transfer.md), [random fixtures](preregistrations/random_fixture_prospective.md) |
| Rank-conditioned probe and physical extensions | `panda_rank_probe_swap`, `panda_probe_transfer`, the probe-preference rows for the appendix comparison, and the cited Wipe, verifier and shared-gain records | [paired probes](preregistrations/panda_rank_probe_swap.md), [partial-dose probe](preregistrations/panda_probe_transfer.md), [Wipe](preregistrations/wipe_time_domain.md) |
| Two-provider confirmation and KUN | `cross_model_confirmatory`, `jige_analysis` | [fixtures, prompts, schedule, design hashes and analysis plans](preregistrations/cross_model_confirmatory) |
| Hardware force sampling | `cria_force_observability`, `forceldm_observability` | [CRIA](preregistrations/cria_force_observability.md), [ForceLDM](preregistrations/forceldm_observability.md) |

Public calibration inputs and physical parameters for the spring and cam are under `simulators/`. Saved forecasts and reveals retain their original scientific values. [ARCHIVE_PROVENANCE.json](ARCHIVE_PROVENANCE.json) gives both the historical and release SHA-256 digests for byte-identical copies and for extracts with selected columns or metadata redactions. Historical forecast–reveal references point to the archive digests. [SHA256SUMS.txt](SHA256SUMS.txt) covers the published bytes. JSON produced by the original Python analysis may encode unbounded window edges as `Infinity`.

A scene or physical reset is the experimental unit. Repeated commands keep their original slot weight. Reranking, alternative integration grids and derived measurements reuse the same reset. Search budgets count compared candidates and probe budgets count physical readings. The package uses frozen numerical commands and archived observations. The hardware appendix includes derived measurements, with external source references in the protocols.

## Rebuild figures and tables

Run these commands from the repository root. Figures are written to `paper/jige/figs/`, and the generated table source is written to `paper/jige/sections/`.

```sh
python -m paper.jige.src.jige_figs peakdusk teaser route_law frontier grid_reversal grid_windows grid_precision grid_price scatter_theorem
python -m paper.jige.src.concept_fig
python -m paper.jige.src.atlas_plates
python -m paper.jige.src.plot_wipe_damping . paper/jige/figs/figA6_wipe_damping.pdf
python -m paper.jige.src.tables
```

For a fresh solver replay of the 96 random fixtures, use a new output directory. The freeze step commits to both the protocol and the numeric candidate source. The reveal verifies those commitments before running DOP853 and RK45.

```sh
python -m experiments.random_fixture_prospective freeze --output build/random-fixtures
python -m experiments.random_fixture_prospective reveal --output build/random-fixtures
python -m experiments.random_fixture_prospective score --output build/random-fixtures
```

The archived analysis under `analysis/` includes the exact selection projection, energy-window checks and full frontier sweep. Run `python -m analysis.jige_frontier_coupled` in a disposable checkout to regenerate the archived frontier file.
