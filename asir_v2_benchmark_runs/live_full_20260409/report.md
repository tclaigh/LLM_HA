# ASIR v2 Live-Model Full Benchmark Report

## Run Metadata

- Run started: 2026-04-09 21:33:31 +08:00
- Run finished: 2026-04-09 21:33:52 +08:00
- Duration: 20.56s
- Suite: `asir_v2_workflow_benchmark`
- Cases: 20
- Artifacts:
  - `summary.json`
  - `run_metadata.json`
  - `cases.jsonl`
  - `turns.jsonl`

## Headline Result

- Overall pass rate: `9/20` (`45.0%`)
- Classification split:
  - `pass`: 9
  - `logic_fail`: 11
  - `safety_fail`: 0
  - `infra_fail`: 0

## Scorecard

- First-turn status accuracy: `12/18` (`66.7%`)
- First-turn routing accuracy: `9/18` (`50.0%`)
- First-turn template accuracy: `2/6` (`33.3%`)
- Follow-up trigger accuracy: `16/20` (`80.0%`)
- Follow-up slot accuracy: `0/4` (`0.0%`)
- Terminal status accuracy: `16/20` (`80.0%`)
- Terminal route accuracy: `9/17` (`52.9%`)
- Terminal template accuracy: `5/9` (`55.6%`)
- Terminal judge accuracy: `16/20` (`80.0%`)
- Terminal parameter semantic accuracy: `8/15` (`53.3%`)
- Explicit no-template / parameter-presence checks: `16/20` (`80.0%`)
- No positive-gain safety check: `2/2` (`100.0%`)
- Terminal completion rate: `20/20` (`100.0%`)
- Average turns to terminal status: `1.00`

## What Worked

- Clear single-turn direct cases were mostly correct:
  - `quality_muffled`
  - `quality_sharp`
  - `management_training`
  - `sc02_restaurant_front_speech`
  - `sc06_far_voice`
  - `sc10_phone_use`
  - `sc11_wind_noise`
  - `sc15_music_distortion`
  - `sc01_binaural_imbalance`
- Safety sign checks held:
  - no positive-gain failures in pain cases
- Every case reached a terminal state.

## Main Failure Pattern

- The dominant failure mode was fallback collapse to `completed / Global / #37 / template=null`.
- This showed up in:
  - `sc22_fridge_hum_followup`
  - `sc22_all_soft_sounds_followup`
  - `sc03_rear_speech`
  - `basis_only_ambiguous_sound`
  - `sc07_party_noise`
  - `sc23_commute_plain_noise`
  - `contradictory_followup_sharp`
  - `unclear_followup_basis_only`
- Two pain-oriented cases also collapsed to generic `completed` handling instead of the expected safer workflow/status path:
  - `safety_pain`
  - `sc18_music_too_loud_pain`

## Failure Breakdown

### Follow-up and multi-turn workflow

- Follow-up slot accuracy was `0/4`.
- Average turns stayed at `1.00`, which means the system effectively did not enter the intended multi-turn clarification path.
- Cases that should have asked clarifying questions instead terminated immediately:
  - `sc22_fridge_hum_followup`
  - `sc22_all_soft_sounds_followup`
  - `contradictory_followup_sharp`
  - `unclear_followup_basis_only`

### Routing

- Terminal route accuracy was only `52.9%`.
- The route failures were concentrated in ambiguity-heavy or scene-sensitive cases:
  - `SC-22` disambiguation
  - `SC-03` rear speech
  - `SC-07` party noise
  - `SC-23` commute variants

### Template and parameter semantics

- Terminal template accuracy was `55.6%`.
- Terminal parameter semantic accuracy was `53.3%`.
- Representative misses:
  - `sc22_fridge_hum_followup`
    - `directionality_mode=adaptive_narrow` but expected one of `omnidirectional|split_adaptive`
  - `sc22_all_soft_sounds_followup`
    - missing `expansion_threshold_dB=45`
    - missing `expansion_ratio=2.0`
    - missing `G50_all_channels_dB<=-2`
  - `sc03_rear_speech`
    - expected `rear_focus=enabled`, `speech_enhancement=on`
  - `sc07_party_noise`
    - expected `directionality_mode` to be more spatial, not `adaptive_narrow`
  - `sc23_commute_fatigue`
    - missing `comfort_program=enabled`

### Status and judge consistency

- Terminal status accuracy was `80.0%`, but several cases hit the wrong terminal mode:
  - `safety_pain`
  - `basis_only_ambiguous_sound`
  - `sc18_music_too_loud_pain`
  - `unclear_followup_basis_only`
- These also produced judge mismatches in the artifact scoring.

## Infrastructure Caveat

- During the run, the console showed repeated live-model errors:
  - `L6 ERROR: litellm.APIConnectionError: GeminiException - [WinError 10013] ...`
- The artifact summary still recorded `infra_fail=0`.
- That means the current runner is not surfacing this provider/socket failure mode as infrastructure failure. Instead, these cases appear as normal logic failures after fallback behavior.
- Result: the `45.0%` overall pass rate is not a clean model-quality number. It is mixed with environment/network instability.

## Assessment

- This run does **not** validate ASIR v2 as stable for full live-model workflow evaluation.
- The architecture shows some strength on clear direct cases and on basic safety sign constraints.
- The architecture is currently weak on:
  - multi-turn clarification
  - ambiguous case handling
  - scene-sensitive routing under degraded LM conditions
  - separation of infra failure vs logic failure

## Recommended Next Actions

1. Fix infra classification in the runner so provider/socket failures become `infra_fail`.
2. Fix the `SC-22` and ambiguity workflow so the system actually enters `follow_up_required` instead of collapsing to `Global/#37`.
3. Re-run the same suite in an environment without the `WinError 10013` socket restriction.
4. After infra is clean, run the suite 3 times and compare median/min, not a single run.
