# Windows GUI Validation

**Result:** `WINDOW_RENDER_VALIDATION=PASS` for the synthetic interface only.

The final Tk build was launched on Windows with the registered `torch` Conda interpreter. A real task window was rendered, showing two procedural generated images side by side. The capture contains only that synthetic annotation window; it is stored under ignored `outputs/research_d6/p1a_ii_feedback/run_20261218_01/gui_validation_03/` and is not committed.

## Checks performed

- The single-image step exposed the four attribute states, confidence, point role, optional point, note and per-item save/progress controls.
- The pair step hid single-image answers, item/group IDs, filenames, source categories and repeat identity. Each side had independent visibility, point, fit, 1:1 and zoom/pan state.
- Both generated image canvases rendered in the real Tk window. Source aspect ratio was preserved.
- A synthetic point on each side mapped independently. A zoom/coordinate round trip had a maximum error of 0 source pixels; panning/zooming one side did not change the other side's view state.
- The comparison controls remained disabled until the prediction seal succeeded. The test then saved a synthetic `left_stronger` answer (`q=+1`) and confirmed the persistent state changed.
- Single-image and pair answers restored after closing and reopening the app in a new Tk root. A blind repeat presented with a blank answer and no prior explanation.
- The correction action is fully visible on the final layout; it is on a separate row beneath the feedback save action.

The validation harness filled disposable synthetic records to exercise persistence. They are not human research labels. The screenshot and full per-record results remain local-only. This check establishes that Tk rendered and that the controls and storage path functioned; it does not establish human usability or real-image annotation validity.

Run the interactive synthetic GUI from the repository root with:

```powershell
& 'D:\anaconda3\envs\torch\python.exe' scripts\research_d6\p1a_ii_feedback\demo.py --gui --run-dir outputs\research_d6\p1a_ii_feedback\interactive_demo_20261218_01
```

That command creates or reuses only procedural synthetic images in the specified ignored directory. It may run the frozen local DINOv2 inference if that directory has no feature cache yet; it does not contact a model server.
