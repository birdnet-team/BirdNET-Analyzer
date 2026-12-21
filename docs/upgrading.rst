.. _upgrading:

Upgrading from 2.4
==================

BirdNET-Analyzer 3.0 analyzes recordings with the new BirdNET 3.0 model. Most of what you
did with version 2.4.0 works as before, but some changes affect your results and your
files. This page lists them in plain words, the ones that concern everyone first. Each
point says what changed and what to do about it.

If you run BirdNET-Analyzer from the command line or from your own scripts, the
:doc:`technical list of breaking changes <breaking-changes>` has every change in detail.

.. contents:: On this page
   :local:
   :depth: 2


For everyone
------------

.. _upgrade-new-model:

Do not mix results of BirdNET 3.0 and BirdNET 2.4
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

BirdNET 3.0 is a new model. It gives other confidence scores for the same sound than
BirdNET 2.4, so a :guilabel:`Minimum confidence` you chose for BirdNET 2.4 may not suit
BirdNET 3.0.

**What to do:** Analyze all recordings of a project with the same model. For a project
you started with 2.4.0, either choose :guilabel:`BirdNET 2.4` under :guilabel:`Model selection`, where it is
still offered, or analyze all of the project's recordings again with BirdNET 3.0.

.. _upgrade-2-4-scores:

BirdNET 2.4 scores some recordings differently than in 2.4.0
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For recordings with a sample rate of 44.1 kHz or more, BirdNET 2.4 finds the same
detections as in 2.4.0. It scores differently in each of these cases:

* the recordings have a lower sample rate, such as 32 or 24 kHz;
* you use the :guilabel:`Audio speed modification`;
* you use a *Minimum bandpass frequency*, or, to a small degree, a *Maximum bandpass
  frequency*.

On twenty field recordings at 32 kHz, about one detection in six above a confidence of
0.25 was found by only one of the two versions.
In every version, 2.4.0 included, detections of BirdNET 2.4 near the minimum confidence
can appear or disappear when the audio is shifted by a single sample.
:ref:`The Models page <birdnet-2-4-shift>` explains why.

**What to do:** If your recordings fall under one of these cases, finish a running
project with 2.4.0 before you update, or analyze all of it again with the new version.

.. _upgrade-other-animals:

Results include insects, amphibians, mammals and other animals
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

BirdNET 3.0 recognizes 11,725 species and sounds, BirdNET 2.4 recognized 6,522. Besides
9,788 birds, BirdNET 3.0 knows 802 insects, 649 amphibians, 419 mammals, 35 fish and
15 reptiles, and these appear in your results too.

**What to do:** If you need birds only, use a :guilabel:`Custom species list` with the species
you want, or remove the other groups from the results afterwards.

.. _upgrade-human-voices:

BirdNET 3.0 has one class for people
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

BirdNET 2.4 has the classes *Human vocal*, *Human whistle* and *Human non-vocal*, which
some projects use to find recordings with people in them. BirdNET 3.0 has one class
instead: *Human* (*Homo sapiens*), a species among the mammals. Its 16 classes for other
sounds are engines, aircraft, sirens and similar noises (see
:ref:`the FAQ <faq-non-event-classes>`). The dog is a species of its own, *Domestic Dog*.

**What to do:** Look for *Human* where you looked for the three classes. A script, filter
or species list that names the old classes does not find it. To keep the three classes,
analyze with BirdNET 2.4.

.. _upgrade-names:

Some species have new names
^^^^^^^^^^^^^^^^^^^^^^^^^^^

BirdNET 3.0 follows an updated taxonomy. Some common and scientific names changed: Rock
Pigeon is now Rock Dove, European Starling is Common Starling, and Cooper's Hawk is
*Astur cooperii* instead of *Accipiter cooperii*. Some species were split in two. *Larus
argentatus*, the Herring Gull, is now the European Herring Gull only; the American
Herring Gull is *Larus smithsonianus*.

**What to do:** Check the names when you compare new results with older ones, or when a
spreadsheet or script picks species by name. :ref:`species-names-2-4-3-0` has a table of
all names of BirdNET 2.4 with their names in BirdNET 3.0.

.. _upgrade-species-lists:

Custom species lists are matched to the new names
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A species list made for BirdNET 2.4 works with BirdNET 3.0 as well: each entry is
matched by its scientific name, or else by its common name. When you select a list, the
GUI warns about species the chosen model does not have, and the analysis skips them.
For a species that was split, only the part that kept the scientific name is used, and
without a warning: a list with *Herring Gull* no longer finds the American Herring Gull.
Yellow Warbler, Barn Owl, Warbling Vireo and Cory's Shearwater are other examples.

**What to do:** Look through your lists for species that were split, and add the new
species you mean.

.. _upgrade-combined-table:

One result table for all recordings
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The :guilabel:`Batch analysis` tab writes one result table for all recordings of a folder.
Version 2.4.0 wrote one table per recording, and a combined one only if you checked
:guilabel:`Combine selection tables`.

In the Raven selection table for all recordings, ``Begin Time (s)`` counts on from the
first recording to the last; the time within a recording is in ``File Offset (s)``. A
table per recording, as 2.4.0 wrote it by default, has the time within the recording in
both.

**What to do:** For one table per recording, check :guilabel:`Split tables by input file`.
Analyze into a new, empty output folder, so that old and new tables do not get mixed. If
a script or spreadsheet of yours reads the times, see :ref:`gui-result-files`.

.. _upgrade-table-columns:

Result tables look a little different
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* Raven selection tables have an additional *Scientific Name* column, and their columns
  are in a different order.
* Confidences are written with all their digits, such as 0.81405586 instead of 0.8141.
* The settings of an analysis are saved as ``birdnet.analyze-params.csv`` instead of
  ``BirdNET_analysis_params.csv``.
* Tables in the Kaleidoscope format have fewer columns.

**What to do:** Spreadsheets and scripts that find columns by their name keep working.
Those that count columns, or look for the old file names, need updating.

.. _upgrade-languages:

Species names are available in fewer languages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

BirdNET 3.0 gives common names in 29 languages and BirdNET 2.4 now in 27; version 2.4.0
offered 38. Afrikaans, Arabic, British English, Hungarian, Italian, Korean, Romanian,
Slovenian and Thai are only available with BirdNET 2.4. Greek, Hebrew, Icelandic,
Indonesian and Malayalam are no longer available. The language of the program itself is
a separate setting and is not affected.

**What to do:** The GUI offers the languages of the selected model only. For a language
that only BirdNET 2.4 has, analyze with BirdNET 2.4.

.. _upgrade-audio-formats:

m4a and wma files are no longer read
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

BirdNET-Analyzer reads wav, flac, mp3, ogg, opus and aiff files and less common formats
such as caf, au and w64. It no longer reads m4a and wma files. Version 2.4.0 read them
only on computers with ffmpeg installed, and m4a files also on a Mac. Some damaged or
unusual files that version 2.4.0 could still read now give an error as well.

**What to do:** Convert such files to wav or flac before you analyze them.

.. _upgrade-model-download:

BirdNET 2.4 may need a download before its first use
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The installers contain BirdNET 3.0 and its model for species by location, so analyses
with the default model work without an internet connection. BirdNET 2.4 (77 MB) is
downloaded the first time you use it, and so is its own model for species by location
(46 MB). The Mac app already contains BirdNET 2.4, and the Windows installer keeps
the BirdNET 2.4 model of a 2.4.0 installation it replaces; the model for species by
location of BirdNET 2.4 is downloaded in both cases. The :guilabel:`Settings` tab lists
every model and whether it is on your computer.

**What to do:** For a computer that will be offline, for example in the field, run one
analysis with each model you need while it is still online. See
:ref:`Computers without internet access <install-offline>` for details.

.. _upgrade-speed:

A folder of many recordings can take longer
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

BirdNET 3.0 is a larger model than BirdNET 2.4 and needs more time per recording. The
program itself got faster, and it now processes a long recording in parallel. With the
same model, a single long recording is therefore analyzed faster than before; with
BirdNET 3.0, a 60-minute recording was faster than in 2.4.0 on two of three test
computers and slower on the third (see :doc:`whats-new`). A folder of many recordings
can take longer. One hour of audio in six files, on a Mac laptop with Apple M1: 31 seconds in
2.4.0, 22 seconds with BirdNET 2.4 in the new version, 62 seconds with BirdNET 3.0.

**What to do:** Plan more time for large datasets.

.. _upgrade-gui-settings:

Some settings moved or were removed
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* :guilabel:`Batch analysis`: :guilabel:`Skip existing results` is gone. Instead, an interrupted analysis
  continues where it stopped, with the :guilabel:`Pause` and :guilabel:`Continue analysis` buttons; a
  finished analysis runs again from the start. :guilabel:`Threads` became :guilabel:`Workers`, which the
  program sets by itself unless you uncheck :guilabel:`Automatic worker count`.
* :guilabel:`Species`: lists are sorted alphabetically; sorting by frequency is gone. Lists for a
  location come from the BirdNET location model 4.0 and can include insects and other
  groups.
* :guilabel:`Train`: learning rate, epochs, autotune and the other training settings are no longer
  in the tab. It trains with settings chosen for the base model. They remain available
  on the command line.


If you train your own classifiers
---------------------------------

.. _upgrade-classifier-base:

A classifier works only with the model it was trained on
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Classifiers trained with 2.4.0 keep working: they run on BirdNET 2.4 and give the scores
they gave before, except in the cases described under
:ref:`upgrade-2-4-scores`. A new training uses BirdNET 3.0 unless you choose :guilabel:`BirdNET 2.4`
as the :guilabel:`Base model` in the :guilabel:`Train` tab.

**What to do:** To use a classifier with BirdNET 3.0, train it again on BirdNET 3.0.

.. _upgrade-training-results:

The same training data give a different classifier
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Training uses new default settings and keeps whole files apart for validation, so
segments of one file no longer test each other. Clips that were cut from one recording
before the training count as separate files. A training therefore gives another,
usually better classifier than in 2.4.0, with other confidence scores, and reports other
validation scores, which cannot be compared with those of 2.4.0.

**What to do:** Check the :guilabel:`Minimum confidence` you use with a retrained classifier.
Compare validation scores only between trainings of the new version.

.. _upgrade-raven-classifier:

Raven model folders cannot be used as classifiers
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**What to do:** Select the classifier's ``.tflite`` file instead.


If you use embeddings and search
--------------------------------

.. _upgrade-embeddings:

Databases of 2.4.0 are converted when you open them
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A database made with 2.4.0 is converted to a new format the first time you open it. The
previous file is kept beside it as ``hoplite.sqlite.v2-backup``. The database stays on
BirdNET 2.4 for searching and for adding recordings; new databases use BirdNET 3.0.
Search scores of the two kinds of database cannot be compared.

**What to do:** Nothing. To open the database with 2.4.0 again, rename the backup to
``hoplite.sqlite``.


If you evaluate detections against annotations
----------------------------------------------

.. _upgrade-evaluation:

The evaluation reports other numbers
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The :guilabel:`Evaluation` tab now shows AUROC, precision, recall, F1 score and average precision
by default, instead of accuracy, precision and recall. It also counts recordings
differently: a recording with annotations but no detections is scored, and a recording
with detections but no annotations is left out. A table without a confidence column is
reported as an error instead of being scored as zero.

**What to do:** Compare evaluation results only between runs of the same version.


If you use the command line or scripts
--------------------------------------

Some options were removed or renamed, ``-1`` no longer means "no location", ``--top_n``
keeps only detections above ``--min_conf`` (in the GUI, :guilabel:`Use top N species` still
replaces the minimum confidence), and errors are reported differently. The
:doc:`technical list of breaking changes <breaking-changes>` covers each of them, and
what to do. It also has a section for those coming from version 1.x.


What carries over
-----------------

* The language and the theme of the program, and the folders you used last.
* Classifiers trained with 2.4.0, as described above.
* Species lists, matched to the new names.
* Embedding databases, converted on first use.
* Settings files of 2.4.0 analyses and trainings, which you can load in the :guilabel:`Presets`
  section of the :guilabel:`Batch analysis` and :guilabel:`Train` tabs.
* Result tables of 2.4.0, which the :guilabel:`Segments` and :guilabel:`Evaluation` tabs still read.
