.. _resumable-analysis:

Resumable analysis
==================

When you analyze a directory of audio files, BirdNET-Analyzer keeps a crash-safe
journal of its progress. If the run is interrupted (by a crash, a power loss, a closed
window, or the **Pause** button in the GUI), you can continue it later instead of
starting over: files that were already analyzed are skipped, and their stored
detections are combined with the fresh results as if the run had never stopped.

How to resume a run
-------------------

Progress is stored in a hidden ``.birdnet-resume`` folder inside the output
directory (or inside the input directory, if no separate output directory was
chosen). To continue an interrupted run, simply start the same analysis again:

* **CLI**: re-run the same ``birdnet_analyzer.analyze`` command with the same
  arguments and output folder.
* **GUI**: in the batch analysis tab, select the same input and output folders. A
  status line shows how many files were already completed and the start button
  changes to **Continue analysis**.

Files that were already analyzed are skipped, the remaining files are processed, and
the output files are written for the complete set. After a successful run the
journal folder is deleted, so a finished analysis leaves nothing behind.

The output files are written at the end of the run, from the stored detections. A
combined table gets its name only when it is complete.

Which settings have to match
----------------------------

The journal records a fingerprint of every setting that affects *which detections
are produced*: the input directory, the model and its version, a custom classifier,
minimum confidence, top-N, sensitivity, overlap, the bandpass frequencies, audio
speed, latitude/longitude/week and the location model, a custom species list, the species filter threshold,
and the species-name language. For an analysis on a GPU, the device and the batch size
count too, because they change the scores there (see :ref:`gpu-analysis`).

A run only continues if all of these match the interrupted run. If any of them
differs, the analysis starts from the beginning, and a warning names the settings
that differ and the values they had — results produced with different settings are
never mixed.

The progress of the interrupted run is kept meanwhile, in a
``.birdnet-resume-other-settings`` folder next to the journal folder. An analysis that
is started with the earlier settings continues with it. Both folders are deleted when
an analysis in the output directory finishes.

.. attention::

   The GUI does not restore the settings of the interrupted run when you click
   **Continue analysis** — it uses whatever is currently set in the interface. If
   you changed one of the settings listed above in the meantime, the analysis starts
   over and a message names the settings that differ. To continue the interrupted run
   instead, pause the analysis, set the earlier values and start it again.

Settings that only affect how results are *formatted* may change freely between the
interrupted run and its resume: the output formats, additional columns, table
splitting, merging of consecutive detections, the batch size of a CPU analysis, and
the number of workers and producers. The journal stores raw detections, so the outputs are always written
with the settings of the resuming run.

Changed and added files
-----------------------

Each stored result is keyed on the input file's path *and* its size and modification
time. A file that changed on disk since it was first analyzed — edited, regenerated,
or merely touched — is re-analyzed instead of reusing the stale result. Files added
to the input directory are picked up and analyzed; stored results for files that no
longer exist are ignored.

How it works internally
-----------------------

The implementation lives in ``birdnet_analyzer/analyze/resume.py``. The journal
directory contains:

* ``manifest.json`` — the parameter fingerprint (a hash over the detection-relevant
  settings), a human-readable snapshot of those settings, the total file count, and
  the model metadata needed to write outputs when a resume finds no work left.
* ``results-<number>.pack`` — the detections of the completed input files, one
  result appended after the other. Each result begins with the key of its input file,
  which hashes the path plus its size and modification time, and with the length and
  a checksum of the detections that follow. Files the inference library reported as
  unprocessable are stored without detections, so a resume does not retry them. A
  pack that reaches 1 GiB is followed by the next one.
* ``results/<key>.parquet`` — where version 3.0.0 stored the detections, one file
  per input file. An analysis that 3.0.0 left unfinished continues with them, and its
  new results go to a pack. One limited to a location starts from the beginning instead.

While an analysis runs, the ``birdnet`` library invokes an ``on_file_complete``
callback after each finished file, off the inference hot path. The callback appends
the file's detections to the current pack. A result counts as stored once all of it
is in the pack: one that a crash cut off is left out, and the results that follow go
to a new pack, so a resume never trusts a half-written result. One file for the
results of many input files keeps the journal quick where every new file costs time,
as on network drives and under a virus scanner. If a result cannot be stored (a
full disk, say), the callback raises and the analysis stops with an error that names
the file and the cause: the outputs are written from the journal, so a result that is
not stored would be missing from them. What is stored stays, and the next run
continues from it.

On the next run, ``analyze()`` opens the journal before inference starts. A journal
of other settings is moved to ``.birdnet-resume-other-settings/<fingerprint>/`` and a
new one is started; a journal of the current settings that waits there is moved back.
The completed files are then removed from the inference input and the remaining
files are analyzed and journaled the same way. If every file was already completed,
no inference happens at all.

The outputs are written from the journal alone, with the model metadata saved in the
manifest: file by file in input order, about 100,000 detections at a time and never
less than a whole file, so the memory this takes does not grow with the number of
files. Outputs that accumulate offsets across files, like the combined Raven table,
come out exactly as they would from an uninterrupted run. Each output is written
under a temporary name and renamed when it is complete. A stored result that
does not fit its checksum or holds no table is taken back and the run ends with an
error; the next run analyzes its file again. A pack that cannot be opened ends the
run before the inference starts, because its results are not lost. Once the outputs
are written, the journal is deleted.

The GUI builds on the same mechanism: **Pause** cancels the running inference
session while leaving the journal in place, and selecting the input/output folders
calls ``ResumeJournal.inspect()`` to display the paused progress and relabel the
start button.
