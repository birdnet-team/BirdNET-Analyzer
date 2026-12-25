Segment review
==============

Segment review means listening to a sample of the detections of a species and marking each one as correct or wrong.
It shows how reliable the detections are at each confidence score and helps you to choose a threshold for your recordings.
The work has two steps: extract short audio segments from the results of an analysis, then label them in the "Review" tab.

Prepare Audio and Result Files
------------------------------

The segments tool reads the result tables of a batch analysis: Raven selection tables, CSV files and Kaleidoscope tables (``table``, ``csv`` and ``kaleidoscope`` on the command line).
To obtain them, run the analysis in the :guilabel:`Batch analysis` tab of the GUI or on the :ref:`command line <cli-docs>`; :ref:`gui-result-files` describes the files.

.. warning::

    Audacity labels name no audio file, so the segments tool reads them only as the results per recording of an analysis with :guilabel:`Split tables by input file` (``--split_tables``), not the combined ``BirdNET_AudacityLabels.txt``. Use a Raven selection table, CSV or Kaleidoscope for combined results.

    The segments tool does not read Parquet results, neither ``BirdNET_CombinedTable.parquet`` nor the ones per recording. Also write a Raven selection table, CSV or Kaleidoscope results when you want to extract segments.

A combined result table names each recording where it was during the analysis. If the recordings have moved since, for example because the drive got another letter or the folder was copied to another computer, select the folder that holds them now as the audio folder: the segments tool looks there for a recording it does not find, by its file name and the folders it is in. A recording that two files there match equally well is skipped.

Using the "Segments" Tool in the GUI or Command Line
-----------------------------------------------------

The BirdNET Analyzer provides the "segments" tool to extract short audio segments from the result files and place them into separate species-specific folders.
This tool is available in the graphical user interface (GUI) under the "segments" tab or via the :ref:`birdnet_analyzer.segments <cli-segments>` script in the command line.

Setting Parameters
------------------

The GUI and command line tool allow you to set various parameters to customize the segment extraction process:

* **Species** (``slist``): Extract segments only of the chosen species, or of all species if you choose none. In the GUI, choose them from the species of the selected results; on the command line, give a species list file with one species per line, as for the analysis. A species is named as described in `Naming a species`_.
* **Minimum Confidence** (``min_conf``): Set a minimum confidence value for predictions to be considered.
* **Minimum Confidence per Species** (``species_min_conf``): A file with a minimum confidence for single species, which replaces the minimum confidence for the species it lists, see `Minimum confidence per species`_.
* **Maximum Confidence** (``max_conf``): Set a maximum confidence value for predictions to be considered.
* **Maximum Number of Segments** (``max_segments``): Specify how many segments per species should be extracted.
* **Percentage of Detections** (``percent``): Instead of a fixed number, extract a percentage of each species' detections within its confidence range, rounded up so every species keeps at least one. For example, 25 extracts 3 segments of a species with 10 detections. Not available in the balanced collection mode.
* **Audio Speed** (``audio_speed``): Adjust the playback speed. Extracted segments will be saved with the adjusted speed (e.g., to listen to ultrasonic calls).
* **Segment Length** (``seg_length``): Define how long the extracted audio segments should be. If you set to more than 3 seconds, each segment will be padded with audio from the source recording. For example, for 5-second segment length, 1 second of audio before and after each extracted segment will be included. For 7 seconds, 2 seconds will be included, and so on. The first and last segment of each audio file might be shorter than the specified length.
* **Segment Collection Mode** (``collection_mode``): Choose how segments are selected. Following options are available:
    
    * **random**: Select segments randomly.
    * **confidence**: Select segments based on confidence values, starting with the highest confidence scores.
    * **balanced**: Select segments equally distributed across confidence values. The confidence range is divided into a number of bins (``n_bins``, 10 by default), and each bin gets at most the maximum number of segments divided by the number of bins, rounded down, so the maximum has to be at least the number of bins.
    * :doc:`More details on segment collection modes <../implementation-details/segment-collection-mode>`

.. _segment-review-species-min-conf:

Minimum confidence per species
------------------------------

The file is UTF-8 text (in a spreadsheet program, save it as "CSV UTF-8") and holds one species on each line: the species, a comma, semicolon or tab, and its minimum confidence, a number from 0 to below 1 with a decimal point or a decimal comma. A species in double quotes may contain the separator. Blank lines are skipped. A line without a minimum confidence, a header line too, is refused with its number, and so is a species that the file names twice with different minimums. For example:

.. code-block:: text

    Turdus merula,0.7
    Erithacus rubecula_European Robin;0,55
    Rotkehlchen,0.6

A species of the file gets its own minimum confidence instead of the general one; the maximum confidence stays the same for all and has to be above each minimum. The percentage and the bins of the balanced collection mode count the detections of a species from its own minimum on.

Naming a species
----------------

A species list or the file of minimum confidences names a species by its ``Scientific name_Common name`` label, as in the species lists of the analysis, by its scientific name or by its common name, regardless of case. An entry names the species whose name or label it is in the results. Failing that, it names the species with its scientific name and, failing that, those with its common name, so a label written in English also finds the species in results written in German. The segments tool takes the names of a species from all result files it reads:

* CSV files and Audacity labels hold the scientific name, and so do Raven selection tables written since version 3.0 and the Kaleidoscope tables of version 2.x. There a scientific name matches whatever the language of the analysis.
* Raven selection tables of version 2.x hold the common name and the eBird species code, by which the scientific name is found. In tables of version 2.0 and earlier, a few species have codes that have changed since; name these by their common name.
* Kaleidoscope tables written since version 3.0 hold only the common name, in the language of the analysis. Name a species there by that common name, unless the same results also hold another table type that gives its scientific name.

A species that matches no species of the results is listed in a warning: it gets no segments, or its minimum confidence is not used. If none of the species of a list or of the file matches, nothing is extracted and an error lists them, and so does a species of the results that the file names twice with different minimums. A species you named that has no detections in its confidence range is listed as well.

Extracting Segments
-------------------

After setting all parameters, start the extraction process. BirdNET will create subfolders for each identified species and save audio clips of the corresponding recordings.
The progress of the process will be displayed.
The resulting audio segments will be saved in the following format:

.. code-block::

    {c}_{i}_{fname}_{start}s_{end}s.wav

where:

* ``{c}``: confidence value of the prediction (e.g., 0.835)
* ``{i}``: index of the segment inside the file
* ``{fname}``: name of the original audio file without the extension
* ``{start}``: start time of the segment inside the file in seconds
* ``{end}``: end time of the segment inside the file in seconds


Using the Review Tab in the GUI
----------------------------------

The resulting audio segments can be manually reviewed to assess the accuracy of the predictions.
It is important to note that BirdNET *confidence values are not probabilities* but a measure of the algorithm's prediction reliability.

The review tab in the GUI allows you to systematically review and label the extracted segments.
It provides tools for visualizing spectrograms, listening to audio segments, and categorizing them as positive or negative detections.
The review tab can generate a logistic regression plot to visualize the relationship between confidence values and the likelihood of correct detections.

In the GUI select the "Review" tab and select the segments directory you want to review.
You can now either select the parent directory containing all the different species subfolders or a specific species subfolder to review.
If you select the parent directory, the GUI will automatically select the first species subfolder, but you can switch between species via a dropdown menu.

The segments of a species are played one after the other, starting with the highest confidence.
Each segment will be displayed with an audio player and its spectrogram.
After listening to a segment, you can either mark it as a positive detection (if you hear the species) or a negative detection (if you do not hear the species).
The BirdNET Analyzer will create two directories: one for positive detections and one for negative detections, and move the marked segments accordingly.
The "Undo" button allows you to revert the last action if needed.

.. note::

    You can also use the up (positive) and down (negative) arrow keys to assign labels. The left arrow key will undo the last action and the right arrow key will skip to the next segment without labeling it.

All of the plots including the spectrogram can be downloaded as PNG files for further analysis or documentation.

Use :guilabel:`Download CSV` to save the manual review results as a separate UTF-8 CSV file. Choose a new filename: the export never replaces an existing file.
If you opened a parent directory, the export includes the labels for every species in it, not only the species currently shown.
Each row contains the review folder name, the segment filename, its confidence (blank when no valid confidence can be read from the filename), and its validation status (``Positive`` or ``Negative``).
Unreviewed and skipped segments have no label yet and are not included; undoing a label removes it from the next export.
The original analysis results and the segment files are not changed.
An export before any segments have been labelled contains only the column headers.

.. note::

    The review tab can be used on any directory containing audio files, not just those created by the segments tool. This allows you to review any set of audio files, including those from other sources.

Finding a threshold
-------------------

A threshold is the confidence above which you accept the detections of a species. The review gives you one in three steps:

1. **Extract segments from the whole confidence range.** In the :guilabel:`Segments` tab, choose the :guilabel:`Collection mode` ``balanced`` or ``random``, not ``confidence``: with only the highest-scoring segments, the review cannot show where the detections start to be wrong.
2. **Review all segments of the species.** The tab plays them from the highest confidence down, so a review that stops early has only covered the high-scoring segments. As soon as a species has positive and negative segments, the :guilabel:`Regression` plot shows how the share of correct detections rises with the confidence: the curve is a logistic regression through your answers.
3. **Read the threshold from the plot.** Its legend marks the confidence at which a detection of this species is correct with a probability of 85, 90, 95 or 99 %, for example ``p=0.90 threshold>=0.62``: a detection with a confidence of 0.62 is expected to be correct with a probability of 90 %, and one with a higher confidence more often. A probability that is not reached at any confidence has no entry.

Use the value you choose as :guilabel:`Minimum confidence` when you analyze for this species. The slider moves in steps of 0.05 up to 0.95: take the next higher step, or analyze with a lower value and remove the detections below your threshold from the results. The thresholds of several species can go into a file of `Minimum confidence per species`_, with which the segments tool extracts a sample of the detections above each species' own threshold.

A threshold holds for one species, one model, one set of analysis settings and recordings like the ones you reviewed. Determine it again for another species, after a change of the model or of a setting that changes the scores, such as :guilabel:`Sensitivity` and :guilabel:`Merge consecutive detections`, and for recordings from other places and recorders.

`Wood and Kahl (2024) <https://doi.org/10.1007/s10336-024-02144-5>`_ describe the method and what to consider when you apply it. For R, :doc:`../birdnetr` names packages that support the same workflow.

Alternative Approaches
----------------------

- | **Raven Pro**: BirdNET result tables can be imported into Raven Pro and reviewed using the selection review function.
- | **Converting Confidence Values to Probabilities**: Another approach is converting confidence values to probabilities using logistic regression in R. However, this still requires manual evaluation of predictions.

Important Notes
---------------

- | **Non-Transferability of Confidence Values**: BirdNET confidence values are not easily transferable between species.
- | **Audio Quality**: The accuracy of results heavily depends on the quality of audio recordings, such as sample rate and microphone quality.
- | **Environmental Factors**: Results can be influenced by the recording environment, such as wind or rain.
- | **Standardized Test Data**: Using standardized test data for evaluation is important to make results comparable.

This guide summarizes the best practices for using the "segments" function of BirdNET-Analyzer and emphasizes the need for careful interpretation of the results.