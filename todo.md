# ACMXVK timeline roadmap

Work through the checklist in order. Check off one feature at a time after verifying it in the editor. Keep the live Session workflow available throughout.

## Version 3 — Playback and audio

- [x] **Synchronized audio playback** — Play the soundtrack in sync with the source monitor and processed previews. Respect trims, cuts, mute and external soundtrack settings.
- [x] **Audio waveforms** — Draw the soundtrack under each clip so cuts and effects can be aligned to the sound.
- [x] **Background preview rendering and caching** — Reuse rendered sections for playback, refresh stale sections after edits and keep the editor responsive.
- [x] **Independent audio tracks** — Arrange, trim, mix and fade audio clips and select the track that drives reactivity.
- [x] **Beat detection** — Create timeline markers from detected beats and audio peaks.

## Version 4 — Effects and animation

- [x] **Deep Dream per clip** — Choose a model, layer, iterations, strength and temporal feedback for each section.
- [x] **Keyframe animation** — Animate shader uniforms, effect strength, audio sensitivity and shader speed.
- [x] **Shader automation lanes** — Edit parameter curves directly on the timeline.
- [x] **Effect presets** — Save and reuse shader chains, DNN settings and processing options.
- [x] **Transitions** — Add crossfades, wipes, dissolves and GPU shader transitions between clips.
- [x] **Shader morphing** — Blend gradually between two shader chains.
- [x] **Random effect generator** — Generate shader chains for selected timeline regions.
- [x] **Shader thumbnail browser** — Preview shaders on the current video frame.

## Version 5 — Multitrack editing

- [x] **Multiple video tracks** — Stack and arrange video clips on separate tracks.
- [x] **Compositing and blending** — Control track opacity and blend modes.
- [x] **Effect adjustment layers** — Apply effects to multiple clips on underlying tracks.
- [x] **Masks and transparency** — Limit effects and compositing to selected regions.
- [x] **Live performance recording** — Capture shader changes, MIDI movements and uniform adjustments as editable timeline events.

## Editing, project management and export

- [x] **Drag-to-trim and snapping** — Drag clip edges and snap to adjacent clips or markers.
- [x] **Autosave and crash recovery** — Restore unsaved edits after interruption.
- [x] **Missing media and relinking** — Locate missing assets and reconnect them without losing edits.
- [x] **Markers and named regions** — Mark points and label ranges of the edit.
- [x] **Render selected region** — Export an in/out range without changing the project.
- [ ] **Playback speed and reverse video** — Retime clips and play them backwards.
- [ ] **Freeze frames and still images** — Hold a frame or insert an image for a chosen duration.
- [ ] **Render queue** — Queue multiple jobs and report estimated completion times.
- [ ] **Dockable panels** — Rearrange and save the workspace layout.
- [ ] **Editing shortcuts** — Support familiar Kdenlive-style keyboard controls.
