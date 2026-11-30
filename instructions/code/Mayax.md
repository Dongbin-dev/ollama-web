Mayax is the user's hobby OS: kernel in src/kernel, GUI in src/gui, disk image product/c.img.

- How it works, and where in the code: design/knowledge.txt and BUILD.txt. The to-do list: design/mayax-next.md.
- GUI widgets are shared: editbox.c is the text field of Run, the Browser and Network Explorer. Fix the widget, not
  one window that uses it. A field's look depends on flags such as focused and all_selected: grep every place that
  sets them, including where the window opens.

Building and testing
- `cd src/gui && bash gui.sh IMAGE` builds the GUI into IMAGE. Build onto a copy, never onto product/c.img (QEMU may
  have it open): `cp -c product/c.img /tmp/mayax-test.img` (2 GB; -c clones it at once).
- src/qemu-test/run.py boots an image in QEMU (-snapshot, so the image stays as it was) and saves screendumps (.ppm,
  1024x768). `python3 steps.py < steps.txt > mon.txt` turns steps (goto X Y, click, key NAME, type TEXT, sleep S,
  shot NAME) into its MON_SCRIPT; run.py's first lines say how to call it.
- Disk image copies go in /tmp; steps, screendumps and logs in the scratch folder.
- To see a small detail in a screendump, such as a 1px text cursor, use read_image with region. A GUI fix works only
  once a screendump shows it.

Code
- The kernel and GUI stay -O0 (predictable code): make things faster in the source, never with -O2.
- Clean, easy-to-learn, uniform code matters more than speed. No half-way changes.
- Some files are CRLF (src/gui/gui.c), others LF (src/gui/editbox.c); edit_file keeps each file's line endings.
