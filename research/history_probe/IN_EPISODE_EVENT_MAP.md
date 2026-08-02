# ButtonUnmask episode 0 in-episode event map

> Calibration trajectory only. Physical event labels remain unresolved unless deterministic trace evidence exists.

## Trace-supported chain

The selected frame at timestep 0 already changes call-1 grounding under full versus recent-only, but that is memory sensitivity, not selected-keyframe specificity or utility. The first deterministic semantic-stage transition is the call that changes from pressing the button to picking up the container; its selected evidence frame is the traceable selected-event-drop target for GPU replay.

## Events

| Event | timestep | type | selected representative | first later useful call | label status |
|---|---:|---|---:|---:|---|
| ButtonUnmask-ep0-frame-0-candidate | 0 | candidate_keyframe_write | 0 | 1 | unresolved |
| ButtonUnmask-ep0-frame-38-candidate | 38 | candidate_keyframe_write | 38 | 4 | unresolved |
| ButtonUnmask-ep0-frame-56-candidate | 56 | candidate_keyframe_write | 56 | 5 | unresolved |
| ButtonUnmask-ep0-frame-96-candidate | 96 | candidate_keyframe_write | 96 | 7 | unresolved |
| ButtonUnmask-ep0-first-pick-stage-transition | 120 | policy_subgoal_transition_evidence | 120 | 9 | deterministic_trace_only |
| ButtonUnmask-ep0-frame-146-candidate | 146 | candidate_keyframe_write | 146 | 11 | unresolved |
| ButtonUnmask-ep0-frame-168-candidate | 168 | candidate_keyframe_write | 168 | 12 | unresolved |
| ButtonUnmask-ep0-frame-184-candidate | 184 | candidate_keyframe_write | 184 | 13 | unresolved |
| ButtonUnmask-ep0-frame-216-candidate | 216 | candidate_keyframe_write | 216 | 15 | unresolved |
| ButtonUnmask-ep0-output-repetition-0-7 | 0 | repeated_policy_behavior | None | 8 | deterministic_trace_only |
| ButtonUnmask-ep0-output-repetition-8-15 | 128 | repeated_policy_behavior | None | None | deterministic_trace_only |

## Limits

- Decision-event links: 82.
- No external VLM/LLM was used for event labels.
- Button press success, grasp success, and state progress require new ExperienceRecords or human review; they are not inferred from language alone.
- matched_random semantic evidence equivalence remains unresolved.
- training_performed=false; benchmark_reproduced=false.
