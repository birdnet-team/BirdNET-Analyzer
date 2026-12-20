Using the GUI
=============

The GUI is the BirdNET-Analyzer application: a window with one tab for each task. It runs
on your computer, and your recordings stay there. After the :ref:`installation
<installation>`, start it from the Start menu on Windows or from the Applications folder on
macOS; for Linux, the installation page says how to start each package.

.. image:: ../_static/gui.png
    :alt: The Single analysis tab of the GUI after the analysis of a recording
    :align: center

Every tab except :guilabel:`Settings` begins with an :guilabel:`Info` box. Click it to read
what the tab does, step by step. Most settings have a short explanation below their name.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Tab
     - What it is for
   * - :guilabel:`Single analysis`
     - Analyze one recording and see the detections right away. See `Analyze one recording`_.
   * - :guilabel:`Batch analysis`
     - Analyze all recordings of a folder and save the detections as result files. See
       `Analyze a folder of recordings`_.
   * - :guilabel:`Train`
     - Train a classifier for species or sounds BirdNET does not know, also from annotated
       recordings. See :doc:`../best-practices/training`.
   * - :guilabel:`Segments`
     - Cut short clips of the detections out of your recordings. See
       :doc:`../best-practices/segment-review`.
   * - :guilabel:`Review`
     - Listen to these clips, mark them as correct or wrong and find a confidence threshold
       for a species. See :doc:`../best-practices/segment-review`.
   * - :guilabel:`Species`
     - Make a list of the species expected at a location. See
       :doc:`../best-practices/species-lists`.
   * - :guilabel:`Embeddings` and :guilabel:`Search`
     - Find sounds that are similar to an example. See :doc:`../best-practices/embeddings`.
   * - :guilabel:`Evaluation`
     - Compare detections with your own annotations. See
       :doc:`../best-practices/evaluation-tool`.
   * - :guilabel:`Settings`
     - Language and theme of the program, the models on your computer and the folder they
       are kept in, the look of the spectrograms, and the error log.

Analyze one recording
---------------------

Use the :guilabel:`Single analysis` tab to get to know your recordings and to try out settings
on a few files before you analyze whole folders.

1. Click :guilabel:`Select Audio File` and choose a recording. Tick
   :guilabel:`Show spectrogram` to see it as a spectrogram that you can zoom and play.
2. Change the settings if you need to, see `Settings of an analysis`_.
3. Click :guilabel:`Analyze`. Each row of the table that appears is one detection: a species
   in one segment of the recording, 3 seconds long with the BirdNET models, with its
   confidence score. Click ▶ in a row to listen to it. Where the names of many detections
   would not fit in the spectrogram, one strip stands for them: point at it for the list of
   species, and click a species to hear it.
4. Save the detections with the download buttons, as a Raven selection table, a CSV file
   or a Kaleidoscope table. :guilabel:`Download selected clip` saves the sound of the
   detection you clicked in the table.

The table shows at most the 50 detections with the highest scores; the downloaded files
hold all of them.

The confidence of a detection is a score, not the probability that the detection is
correct, and the score a reliable detection needs differs from species to species.
:doc:`../best-practices/segment-review` describes how to find a threshold for a species.

Analyze a folder of recordings
------------------------------

1. In the :guilabel:`Batch analysis` tab, click :guilabel:`Select input directory (recursive)`
   and choose the folder with your recordings. Recordings in its subfolders are included,
   and the tab lists what it found.
2. Click :guilabel:`Select output directory` to choose where the result files are saved.
   Without it, they are saved in the input folder.
3. Set the settings, see `Settings of an analysis`_. They are not taken over from the
   :guilabel:`Single analysis` tab.
4. Under :guilabel:`Output settings`, choose the formats of the result files, see
   `Result files`_.
5. Click :guilabel:`Analyze`.

When the analysis is done, a box says how many detections of how many species it found and
in which folder the result files are; :guilabel:`Open folder` opens that folder. Recordings
that could not be read are listed below the box.

.. _gui-settings:

Settings of an analysis
-----------------------

Both tabs offer the same settings, but each keeps its own values: what you set in one tab
does not change the other. The program remembers the values between sessions.

Under :guilabel:`Inference settings`:

:guilabel:`Minimum confidence` (default 0.25)
    Detections with a lower confidence score are left out.

:guilabel:`Minimum confidence per species` (default off)
    A file of minimum confidences per species, as for the :ref:`Segments tab
    <segment-review-species-min-conf>`. Each species it names gets its own minimum
    instead of the one above, and has to be in the model.

:guilabel:`Use top N species` (default off)
    Keeps the N species with the highest scores in each segment, whatever their scores
    are. The minimum confidence is not applied then.

:guilabel:`Sensitivity` (default 1)
    Shifts the confidence scores: a value above 1 gives higher scores, and so more
    detections above the minimum confidence; a value below 1 gives lower scores. Not
    available with Perch v2.

:guilabel:`Overlap (s)` (default 0)
    With 0, a recording is cut into segments one after the other: 3 seconds long with the
    BirdNET models, 5 seconds with Perch v2. With an overlap of 1.5 and segments of 3
    seconds, a new segment starts every 1.5 seconds, so a call at the border of two
    segments lies whole in one of them. The analysis takes longer with an overlap.

:guilabel:`Merge consecutive detections` (default 1, not merged)
    Detections of one species in up to this many segments in a row become one
    detection, with the mean of their scores.

:guilabel:`Audio speed modification` (default 0, unchanged)
    Slows the recording down (negative values) or speeds it up (positive values) before
    the analysis.

:guilabel:`Minimum bandpass frequency (Hz)` and :guilabel:`Maximum bandpass frequency (Hz)` (default 0 and 15000)
    Only sound between the two frequencies is analyzed.

Under :guilabel:`Species selection`:

:guilabel:`All species` (default)
    Every species and sound of the model can be detected.

:guilabel:`Custom species list`
    Only the species of a text file that you select. See
    :doc:`../best-practices/species-lists`.

:guilabel:`Species by location`
    Only the species expected at the :guilabel:`Latitude` and :guilabel:`Longitude` you enter,
    for one :guilabel:`Week` or :guilabel:`Year-round`, and the sounds without a range, such as
    engines and sirens. The :guilabel:`Location filter threshold`
    (default 0.03) sets how likely a species has to be there. Not offered with Perch v2.
    :ref:`species-by-location` explains the weeks and the threshold.

Under :guilabel:`Model selection` you choose between BirdNET 3.0 (the default), BirdNET 2.4,
a custom classifier you trained and Perch v2; :doc:`../models` describes them.
:guilabel:`Locale` sets the language of the common names in the results.

The :guilabel:`Batch analysis` tab also has :guilabel:`Batch size`, :guilabel:`Producers` and
:guilabel:`Automatic worker count`. They change how fast the analysis runs, not what it finds;
leave them as they are unless you know that your computer needs other values.

.. _gui-result-files:

Result files
------------

A batch analysis writes one file for each result type you tick under :guilabel:`Output
settings`, with the detections of all recordings. With :guilabel:`Split tables by input
file`, it writes one file for each recording instead.

:guilabel:`Raven selection table` (default)
    ``BirdNET_SelectionTable.txt``, or ``<recording>.BirdNET.selection.table.txt`` for
    each recording.

:guilabel:`CSV`
    ``BirdNET_CombinedTable.csv``, or ``<recording>.BirdNET.results.csv`` for each
    recording.

:guilabel:`Parquet`
    ``BirdNET_CombinedTable.parquet``, or ``<recording>.BirdNET.results.parquet`` for each
    recording.

:guilabel:`Kaleidoscope`
    ``BirdNET_Kaleidoscope.csv``, or ``<recording>.BirdNET.results.kaleidoscope.csv`` for
    each recording.

:guilabel:`Audacity`
    ``BirdNET_AudacityLabels.txt``, or ``<recording>.BirdNET.results.txt`` for each
    recording.

Each row of a table is one detection. A segment in which several species were found has
several rows.

**For R, Excel and other programs, tick CSV.** Its columns are ``Start (s)`` and
``End (s)``, counted in seconds from the start of the recording, ``Scientific name``,
``Common name``, ``Confidence`` and ``File``, the recording the detection is in.
:guilabel:`Additional columns for CSV` adds the settings of the analysis, such as the
location or the minimum confidence, as further columns. In R, read the file with
``read.csv("BirdNET_CombinedTable.csv", check.names = FALSE)``, which keeps the column
names as they are; :doc:`../birdnetr` lists R packages for BirdNET results.

The file is separated by commas, has a decimal point and is encoded in UTF-8. Where Excel
uses a decimal comma, as with German settings, it shows such a file in a single column
when you open it by double-click. Import it instead, and choose the comma as separator and
the point as decimal separator.

**The Raven selection table is made for Raven Pro.** Its columns are ``Selection``,
``Begin Time (s)``, ``End Time (s)``, ``Common Name``, ``Scientific Name``,
``Species Code``, ``Confidence``, ``View``, ``Channel``, ``File Offset (s)``,
``Low Freq (Hz)``, ``High Freq (Hz)`` and ``Begin Path``.

.. warning::

   In the table for all recordings, ``Begin Time (s)`` and ``End Time (s)`` count on from
   the first recording to the last: they are not times within a recording. The time
   within a recording is in ``File Offset (s)``, and ``Begin Path`` names the recording.
   Use these two columns, or the CSV file, when you work with the times yourself.

The settings of every run are saved next to the results as
``birdnet.analyze-params.csv``. Under :guilabel:`Presets` you can load that file to repeat an
analysis with the same settings, and save settings that you use often. The file names the
model, but not the version of the program: that is shown at the bottom of the window as
:guilabel:`GUI version`.

Pausing and resuming a batch analysis
-------------------------------------

A running batch analysis can be interrupted with the :guilabel:`Pause` button; the progress
made so far is kept in the output folder. To continue later, even after closing the
program, select the same input and output folders again: a status line shows how many
files were already analyzed and the start button changes to :guilabel:`Continue analysis`.
The same happens after a crash or a power cut, since progress is saved continuously while
the analysis runs.

Continuing uses the settings that are set in the window at that moment, not the ones the
interrupted run started with. Settings that affect the detections, such as the model, the
minimum confidence and the species list, must therefore be left unchanged. If one of them
differs, the analysis starts over and a message names the settings that differ and the
values they had. The saved progress is kept until an analysis in the folder is finished: to
continue with it, pause the analysis, set the earlier values and start it again. Output
settings such as the result type or additional columns may be changed freely. See
:ref:`resumable-analysis` for the details.

.. _log-files:

Log files
---------

The installed application keeps two files that help to find the cause of a problem. Please attach them when you
:doc:`report one <../report-a-problem>`.

- ``error_log.txt`` holds the errors, which the **Settings** tab shows as well.
- ``logs.txt`` holds everything else the application prints. On Linux it is written when the application was started
  from the applications menu or a file manager; started from a terminal, the application prints there instead.

Both are in ``%APPDATA%\BirdNET-Analyzer-GUI`` on Windows, ``~/Library/Application Support/BirdNET-Analyzer-GUI`` on
macOS and ``~/.local/share/BirdNET-Analyzer-GUI`` on Linux. On Windows, type the path with the percent signs into the
address bar of the Explorer to open the folder. A file that has grown too large is continued in a new one,
and the previous one is kept with ``.1`` added to its name.

GUI Language
------------

The default language of the GUI is English, but you can change it to German, Finnish, French, Indonesian, Brazilian Portuguese, Russian, Swedish, Simplified Chinese or Traditional Chinese in the Settings tab of the GUI.
If you want to contribute a translation to another language, use the files inside the lang folder as a template.
You can then send us the translated files or create a pull request.
To check your translation, place your file inside the ``lang`` folder and start the GUI, your language should now be available in the **Settings** tab.
After selecting your language, you should restart the GUI to apply the changes.

Starting the GUI from a Python installation
-------------------------------------------

If you installed BirdNET-Analyzer as a Python package instead of using an installer, add
the ``gui`` extra, ``pip install "birdnet_analyzer[gui]"``, and start the window with
``birdnet-gui`` or ``python -m birdnet_analyzer.gui``. On Linux, :ref:`installation` lists
the system libraries the window may need.
