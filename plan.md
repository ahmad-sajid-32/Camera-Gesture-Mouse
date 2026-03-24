## Gesture Stabilization Pass Status

This file is now a status-and-next-work plan, not a pre-implementation draft.

The originally planned stabilization pass has been implemented in code. What remains is validation, tuning, and any follow-up fixes discovered during real webcam use.

---

## Implemented

### Pointer stabilization

The following are now implemented:

- right click moved from **thumb + ring** to **thumb + pinky**
- ring is retained only as a comparison/reference lane
- dominant-channel gating was added before left and right actions are accepted
- left click still commits on release, but only after stronger validity checks
- drag now stays active through brief release noise
- `drag_release_grace_ms` is now used by gesture logic
- click and drag branching is kept strict so drag does not also emit a left click first

### Keyboard command channel

The following are now implemented:

- keyboard open is a separate **closed palm** gesture
- keyboard command requires dwell time
- keyboard command has cooldown protection
- keyboard command is separate from pointer actions
- keyboard command emits `open_keyboard`
- keyboard launch is handled by a dedicated `system_controller`
- Windows keyboard launch uses `osk.exe`

### Runtime state and debug visibility

The following are now implemented:

- pinky-based right-click state
- ring reference distance storage
- dominant-channel debug state
- drag release-grace state
- keyboard candidate / dwell / cooldown state
- last keyboard trigger timestamp
- overlay updates for pinky lane, dominance, drag persistence, and keyboard state

### Tests added

Automated unit coverage now exists for:

- pinky-based right click
- ring pinch no longer triggering right click
- release-based left click
- drag release grace
- closed-palm keyboard dwell trigger
- keyboard cooldown blocking repeated triggers

---

## Files Updated

Implemented changes exist in these files:

- `src/config/settings.py`
- `src/core/state.py`
- `src/core/gesture_engine.py`
- `src/core/system_controller.py`
- `src/ui/overlay.py`
- `src/main.py`
- `tests/test_gesture_engine.py`

---

## Verified

The following checks have already passed:

- `python -m compileall src tests`
- `python -m unittest tests.test_gesture_engine -v`

At the unit-test level, the current implementation is internally consistent.

---

## Remaining Work

The remaining work is now operational validation and tuning, not core feature implementation.

### 1. Manual webcam validation

Run the live app and verify all of the following with a real camera feed:

- right click works reliably with **thumb + pinky**
- thumb + ring no longer behaves like right click
- left click still feels intentional and does not become harder to trigger
- drag starts only after sustained thumb-middle hold
- drag survives brief pinch noise
- drag releases cleanly once and does not restart incorrectly
- closed palm opens the keyboard deliberately
- keyboard does not open during normal cursor movement or click gestures
- keyboard cooldown prevents repeated opens
- hand loss during drag still releases safely

### 2. Threshold tuning after live validation

If manual testing shows instability, tune only these settings first:

- `left_dominance_margin`
- `right_dominance_margin`
- `drag_active_release_threshold`
- `drag_release_grace_ms`
- keyboard dwell and cooldown settings

Do not add new architecture unless testing proves the current model is insufficient.

### 3. Add higher-value edge-case tests

Current tests cover core transitions, but the following are still worth adding:

- ambiguity blocking when left and right channels are too close
- drag start vs click boundary timing
- keyboard command blocked while pinch lanes are active
- keyboard command blocked by cooldown after a successful trigger
- hand-loss release behavior during active drag

### 4. Optional cleanup

If the live behavior is acceptable, clean up stale wording and comments where needed so the codebase documentation fully matches the new model everywhere.

---

## Acceptance Criteria For Closing This Pass

This pass should be considered complete only when all of the following are true:

### Pointer behavior

- right click works through **thumb + pinky**
- right-click interference with the middle-finger lane is materially reduced
- left click remains reliable
- drag is sticky during brief noise
- drag release is deliberate and single-fire

### Keyboard behavior

- closed palm opens `osk.exe`
- keyboard does not open accidentally during pointer work
- cooldown works under repeated attempts

### Safety and stability

- no stuck left-button state remains after drag or shutdown
- hand-loss recovery still behaves safely
- no regressions appear in the current unit tests

---

## Current Execution Order

Use this order for the remaining work:

1. live manual validation
2. threshold tuning if needed
3. add any missing edge-case tests
4. do final cleanup only after behavior is confirmed
