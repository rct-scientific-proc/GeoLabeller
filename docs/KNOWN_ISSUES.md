# Known issues in 2.11.6

Seven issues in the Python app as released in 2.11.6, none fixed yet. Each
was confirmed by reading the code on `master`. Issues 1 and 3 were also
reproduced (the snippets are below). The fixes given are suggestions, not
decisions.

| # | Where | What goes wrong | Does a user meet it? |
|---|---|---|---|
| 1 | `app/history.py` | Undoing a coalesced removal puts labels back in the wrong order | Not through any action found in 2.11.6 (latent) |
| 2 | `app/reseat.py` | The status bar promises Ctrl+Z for a change that has no undo step | Yes |
| 3 | `app/orientation_math.py` | A heading turned into a pixel angle is half a turn out near 180° | Yes, near the meridian only |
| 4 | `app/axis_ruler.py` | The ruler ticks are one frame-width off | Yes, by a pixel or two |
| 5 | `app/main_window.py` | The "Projects Combined" duplicates line reads wrongly | Yes |
| 6 | `app/main_window.py` | A cancelled Sub-images export reports as complete | Yes |
| 7 | `app/labels.py` | Combine Projects doubles the waypoints both projects hold | Yes |

## 1. Undoing a coalesced removal puts labels back in the wrong order

`EditHistory.edit(..., coalesce=token)` joins edits made in one turn of the
event loop into one step (`_merge`). Each removal records its label's place
in the image's list as the list stood at that moment, so a later removal's
place is counted after the earlier removals have gone. `_apply` treats
every recorded place as a place in the list as it was before the step.

Labels A B C D on one image. A is removed, then C, in one coalesced step:
C is recorded at place 1, its place once A had gone. Undo gives A C B D.
Removing neighbours, or the later one first, comes back right.

```python
history = EditHistory()
for removed in (id_a, id_c):            # A, then C: not neighbours
    with history.edit(project, "Remove label", labels=[removed], coalesce=1):
        project.remove_label(removed)
history.undo(project)                   # the image's labels: A C B D
```

In the app, `_on_label_removed` records "Remove label" with
`coalesce=True`, but every Remove Label comes from its own right-click
menu or Delete key, and so lands in a turn of its own. No action in 2.11.6
was found that removes two labels in one turn by that path. (Clean Close
Labels' Remove both records one step from the list as it stood, which is
right.) It will bite the first edit that does.

Fix: when `_merge` takes a later label's state, translate its place back
to the list at the start of the step: add the labels of the same image the
step had already removed from in front of it. Or record each touched
image's label order once, when the step starts.

## 2. Re-seat says "Ctrl+Z takes it back" when there is nothing to take back

`reseat.summary()` ends with "Ctrl+Z takes it back" whenever any image
changed. Since 2.9.15 a re-seat that only brings the records of
unlabelled images up to date is deliberately not an undo step (audit
2026-10-28 M7, in `MainWindow`'s re-seat). The status bar then promises an
undo that does not exist, and Ctrl+Z undoes the user's previous edit
instead.

Fix: add the sentence only when labels were moved (`if labelled:`), which
is when a step is recorded.

## 3. A heading turned into a pixel angle is half a turn out near 180°

`orientation_math.pixel_angle_from_heading()` walks 10 m from the label
along the heading and maps both ends into the image's pixels. `Geod.fwd`
returns the far end's longitude within -180..180. On an image whose CRS is
in degrees and which runs across the 180° meridian, a walk that crosses
the meridian ends at -179.99...: hundreds of thousands of pixels to the
west, and the angle comes out reversed.

Reproduced on an EPSG:4326 image from 179.995° to 180.005°, latitude 10°.
A heading of 90° (east) at 179.99° gives a pixel angle of 0°, which is
right. At 179.99995°, 5 m west of the meridian, it gives -180°.

```python
affine = Affine(1e-5, 0, 179.995, 0, -1e-5, 10.0)
pixel_angle_from_heading(90.0, 179.99995, 9.999, affine,
                         CRS.from_epsg(4326))          # -pi, should be 0
```

Used where a label's orientation is kept on another image: moving a label
onto another image (`MainWindow`), and the Snippet Editor's orientation
section sharing a heading with linked labels.

Fix: for a CRS in degrees, put the far end's longitude on the same side
of the meridian as the start (add or subtract 360 when the two are more
than 180 apart) before the transform. Check as well a label east of 180°
whose stored longitude is -179.x. A projected CRS should not be affected,
as the transform is continuous there, but that was not tested.

## 4. The ruler ticks are one frame-width off

`MapCanvasWithAxes` lays the rulers out against the edges of the canvas
widget. `AxisRuler` and `MeterRuler` place their ticks with
`canvas.mapFromScene()`, which gives viewport coordinates. The viewport
sits inside the `QGraphicsView`'s frame (the canvas keeps Qt's default
frame), so every tick is drawn that far left of its true place on the top
rulers and that far above it on the left ones. The rulers are also as long
as the whole canvas widget, scroll bars included, not the viewport.

Fix: offset the ticks by the viewport's place in the canvas
(`canvas.viewport().mapTo(canvas, point)`) and measure the rulers against
the viewport. Or give the canvas no frame
(`setFrameShape(QFrame.NoFrame)`).

## 5. The "Projects Combined" duplicates line reads wrongly

`_combine_projects` writes `f"• Duplicates{duplicates_text}"`, and
`duplicates.describe()` returns a clause that starts with "; ", written
for the end of a status-bar sentence. The message box shows:

    • Waypoints: 2
    • Description presets: 3
    • Duplicates; 3 duplicates dropped, keeping the labels already here

Fix: strip the leading "; " and write `• Duplicates: ...`, as the lines
above it are written.

## 6. A cancelled Sub-images export reports as complete

`_export_subimages` breaks out of its loop when the progress window's
Cancel is pressed, then says "Exported N sub-images to <folder>" in a box
titled "Export Complete", the same as for a finished export.

Fix: remember that it was cancelled, and say so: how many of how many were
written before it stopped.

## 7. Combine Projects doubles the waypoints both projects hold

`labels.combine_projects()` adds every waypoint of both projects through
`add_waypoint`, renumbering them. A waypoint the two projects share -
every one of them, when the two are copies of one project that two people
worked on - ends up in the combined project twice, and the report counts
both. Import Waypoints leaves out a waypoint already there.

Fix: skip the second project's waypoints that the first has already, by
Import Waypoints' rule (`waypoint_io.plan_import`): at the same place
(`same_place()`, within `SAME_PLACE_DEG`, 1e-7°) and with the same name,
case and padding aside. Then say in the report how many were left out.
