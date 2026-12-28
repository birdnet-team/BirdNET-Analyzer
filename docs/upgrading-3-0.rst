.. _upgrading-3-0:

Upgrading from 3.0
==================

Version 3.1 analyzes recordings with the same models as version 3.0; only the species of
a location come from a new model. Some other changes since version 3.0.0 affect your
results and your files as well. This page lists them in plain words, the ones that
concern most users first. Each point says what changed and, where you have to act, what
to do.

If you come from version 2.4 or earlier, read :ref:`upgrading` as well.

.. contents:: On this page
   :local:
   :depth: 2


For everyone
------------

.. _upgrade-3-0-location-model:

A location gives other species lists
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The species of a location now come from the BirdNET location model 4.0, in the lists of
the :guilabel:`Species` tab and when an analysis with BirdNET 3.0, Perch or a classifier
trained on BirdNET 3.0 is limited to a location. Version 3.0.0 used the location model
3.0.4. The lists were shorter at all three places we compared: for Chemnitz, Germany, in
week 20, the :guilabel:`Species` tab lists 369 species instead of 470, and an analysis
with BirdNET 3.0 limited to that place can report 239 species instead of 317. An
analysis with BirdNET 2.4 or a classifier trained on it keeps its own location model.

**What to do:** For a project you analyze with a location, finish it with version 3.0.0
before you update, or analyze all of its recordings again with version 3.1.
:ref:`species-by-location` describes the new model.

.. _upgrade-3-0-non-event:

Results limited to a location include engines, sirens and other sounds
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An analysis limited to a location now reports the :ref:`non-event classes
<faq-non-event-classes>`, such as *Motor vehicle*, *Engine* and *Siren*, and with Perch
its sound classes, as an analysis without a location does. Version 3.0.0 removed them.
With :guilabel:`Use top N species`, such a row can take the place of a species.

**What to do:** To analyze species only, save the list of the location in the
:guilabel:`Species` tab and select it as :guilabel:`Custom species list`. With BirdNET
2.4, remove the rows of these classes from the results instead.

.. _upgrade-3-0-resume:

Unfinished analyses continue, except those limited to a location
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Version 3.1 continues a folder analysis that version 3.0.0 left unfinished
(:guilabel:`Continue analysis` in the GUI). One that was limited to a location starts
from the beginning, because a location now gives other results. A message says that its
earlier results are kept for an analysis with the earlier settings, but no version
continues with them. Version 3.0.0 cannot continue an analysis that version 3.1 began,
and cannot store its own progress in that output folder. :ref:`resumable-analysis`
describes how an analysis continues.

**What to do:** Finish an analysis limited to a location with version 3.0.0 before you
update. To go back to version 3.0.0 with an analysis that version 3.1 began, start it in
a new output folder.

.. _upgrade-3-0-mp3:

MP3 recordings with a low bitrate get other results
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

This concerns MP3 recordings with a low bitrate, such as 32 kbit/s at 44.1 kHz or
16 kbit/s at 16 kHz. In many such recordings, version 3.0.0 decoded parts of the audio
after the first segment incorrectly, as silence or distorted sound; without an overlap,
these parts lay at the start of segments. Version 3.1
decodes them correctly. In a 2-minute recording at 32 kbit/s and 44.1 kHz, analyzed with
BirdNET 3.0 at a minimum confidence of 0.25, 41 of the 42 detections that both versions
found got another confidence, by up to 0.21; one detection disappeared and two were
added. At 128 and 192 kbit/s, the detections stayed the same and the confidences
changed by less than 0.0001. Clips of such recordings in the :guilabel:`Search` and
:guilabel:`Single analysis` tabs, and those a search exports, start with the right audio
as well, and so do segments cut from stereo recordings at 8 kbit/s and 22.05 or 24 kHz.

**What to do:** Analyze such recordings again. If version 3.0.0 left such an analysis
unfinished, start it anew in an empty output folder, or the recordings it had finished
keep their old results. If you use clips that version 3.0.0 exported from a search of
such recordings, or segments it cut from the stereo recordings named above, export and
cut them again. For embeddings databases, see :ref:`upgrade-3-0-embeddings-mp3`.

.. _upgrade-3-0-mp3-length:

MP3 recordings with a wrong length no longer stop the analysis
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Some MP3 files announce more audio than they hold, for example copies that were cut
short; in a test, 85 of 178 MP3 files from xeno-canto at 16 to 24 kHz did so. With such
a file, version 3.0.0 stretched the last segment to the announced length, and it could
stop the whole analysis with ``ValueError: invalid number of data points (0) specified``.
Version 3.1 analyzes such a file up to where its audio ends, so a detection in its last
segment can change.

**What to do:** Run an analysis that stopped with this error again.

.. _upgrade-3-0-formats:

Training, segments and review read the same formats as the analysis
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The analysis now reads AIFF recordings with the suffix ``.aif``, which version 3.0.0 left
out of a folder and refused on their own. Training, the :guilabel:`Review` tab, the
folder previews, the file dialog of the :guilabel:`Single analysis` tab and segments cut
from one result table per recording (:guilabel:`Split tables by input file`) now take
every format the analysis reads, such as OPUS. Version 3.0.0 took only WAV, FLAC, MP3,
OGG and AIFF files there, and segments and training left other recordings out without a
message. Segments, training, search and the :guilabel:`Review` tab now read recordings as
the analysis does. In the installed program and in pip installations with the ``gui`` or
``embeddings`` extra, or on Python 3.11, some files that version 3.0.0 could still read
there now give an error, such as broken WAV and AIFF files, damaged FLAC and MP3 files
and, with ffmpeg installed, M4A and WMA files.

**What to do:** Convert such files to WAV or FLAC. For a FLAC recording,
see :ref:`recover-flac` for a way to check the converted audio.

.. _upgrade-3-0-split-species:

Some newly split species count in species lists
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Some species that were split off after the model was trained now count for the class
they were :ref:`split from <split-species>` when a :guilabel:`Custom species list` names
them by their scientific name, and the results name that class: *Cistothorus
paludicola*, the Western Marsh Wren, matches the Eastern Marsh Wren of BirdNET 3.0.
Version 3.0.0 skipped such an entry with a warning, or stopped if no other entry matched.

.. _upgrade-3-0-overlap-speed:

Some overlaps and audio speeds give other scores
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

This concerns an :guilabel:`Overlap (s)` or an :guilabel:`Audio speed modification` at
which the segments do not start a whole number of samples apart, such as an overlap of
1.5 s or a speed of 0.5 in a recording at 11,025 Hz. Version 3.0.0 cut such segments
away from their times, by 109 ms after an hour at an overlap of 1.5 s and 11,025 Hz, and
could end a recording with a detection of length zero. Some analyses at a speed below 1
stopped with ``ValueError: zip() argument 2 is longer than argument 1``. Version 3.1
cuts every segment at its time. In a 2-minute recording at 11,025 Hz, analyzed with
BirdNET 3.0, every confidence changed, by up to 0.10 at an overlap of 1.5 s and by up
to 0.23 at a speed of 0.5, and a few detections appeared or disappeared; at 48 kHz, an
overlap of 0.7 s and a speed of 0.5 changed nothing.

**What to do:** If you use such a setting, finish a running project with version 3.0.0
before you update, or analyze all of its recordings again.

.. _upgrade-3-0-review:

The Review tab marks thresholds only on a rising curve
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

When the wrong detections of a species had higher confidences than the right ones, the
:guilabel:`Review` tab of version 3.0.0 still drew its threshold lines and their legend,
such as ``p=0.85 threshold>=0.28``, pointing the wrong way. Version 3.1 draws them only
for a curve that rises with the confidence.

**What to do:** If you chose a minimum confidence from such a plot, choose it again.

.. _upgrade-3-0-times:

Times and row order in result tables
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* A detection in the last segment of a recording ends at the length of the recording,
  such as 14.98 s (14.979999542236328 in a table of merged detections), and embeddings
  databases store that length as well. Version 3.0.0 could round it, for example to
  14.9765625 s, and for recordings longer than 512 s to the half or the whole second,
  down to a last detection of length zero, from 600.0 to 600.0 s in a recording of
  600.2 s.
* The times of a combined Raven selection table no longer drift in long analyses. In
  version 3.0.0, with recordings of 900.013 s each, they were about 0.7 s off after
  4 days of audio and about 8 s after 10 days.
* A table with merged detections lists the recordings in the same order as a table
  without merging. Version 3.0.0 sorted them by their path as text, which can give
  another order.

**What to do:** If you use the times of a combined Raven selection table that version
3.0.0 wrote for days of audio, analyze the recordings again.


If you train your own classifiers
---------------------------------

.. _upgrade-3-0-training-results:

Training results list classes that could not be evaluated
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

After a training with test data, a class without test recordings, or one that is in
every test recording, keeps its row in the result table and in
``<classifier>_evaluation.csv``, without scores and with the reason in a new column
``Note``. The overall values average the scored classes only. In version 3.0.0 such a
class was missing from the result or had no AUROC, and it made the overall AUROC ``nan``
and skewed the other averages.

**What to do:** Do not compare the overall values of such a training with those of
version 3.0.0.


If you use embeddings and search
--------------------------------

.. _upgrade-3-0-embeddings-mp3:

Databases of low-bitrate MP3 recordings keep their old embeddings
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The embeddings of many such recordings change with the decoding described under
:ref:`upgrade-3-0-mp3`. In a database of a recording at 32 kbit/s and 44.1 kHz, the new
embeddings had a cosine similarity of 0.92 on average with the old ones, and of 0.81 at
the least. Adding the recordings again does not replace embeddings that a database
already holds.

**What to do:** Create such databases anew.

.. _upgrade-3-0-embeddings-speed:

Databases made with a changed audio speed hold wrong times
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A database that version 3.0.0 made, or added recordings to, with an
:guilabel:`Audio speed modification` other than 1 holds the times of the audio at the
changed speed instead of those of the recording, so its search results point to the
wrong place.

**What to do:** Create such databases anew; :doc:`best-practices/embeddings` says which.


If you use the command line or scripts
--------------------------------------

Some things changed for scripts, such as what ``analyze()`` returns for a folder, the
message for a fault in the program and the lines of the parameters file. The
:ref:`technical list of breaking changes <breaking-changes-3-0>` covers each of them.


What carries over
-----------------

* The settings of the program and the folders you used last.
* Custom classifiers trained with version 3.0.0.
* Species lists, with the split species described above.
* Embeddings databases, except those described above.
* Settings files of 3.0.0 analyses and trainings, which you can load in the
  :guilabel:`Presets` section of the :guilabel:`Batch analysis` and :guilabel:`Train`
  tabs.
* Unfinished folder analyses, except those described above.
