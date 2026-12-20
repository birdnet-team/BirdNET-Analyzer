Command line interface
======================

.. _cli-docs:

birdnet_analyzer.analyze
------------------------

.. argparse::
   :ref: birdnet_analyzer.cli.analyzer_parser
   :prog: birdnet_analyzer.analyze

   Run ``birdnet_analyzer.analyze`` to analyze an audio file or a directory containing audio files.
   You need to set paths for the audio file and selection table output. Here is an example:

   .. code:: bash

      python -m birdnet_analyzer.analyze /path/to/audio/folder -o /path/to/output/folder

   Here are two more example commands:

   .. code:: bash

      python -m birdnet_analyzer.analyze /path/to/audio/folder --slist /path/to/species_list.txt --min_conf 0.5 --n_workers 4

      python -m birdnet_analyzer.analyze /path/to/audio/folder --lat 42.5 --lon -76.45 --week 4 --sensitivity 1.0

   ``--species_min_conf`` takes a file of minimum confidences per species, in the
   format of the :ref:`Segments tab <segment-review-species-min-conf>`. Each species it
   names gets its own minimum instead of ``--min_conf``, higher or lower, and has to be
   in the model:

   .. code:: bash

      python -m birdnet_analyzer.analyze /path/to/audio/folder --min_conf 0.25 --species_min_conf /path/to/min_confs.csv

   Directory analyses are resumable: progress is saved continuously to a
   ``.birdnet-resume`` folder in the output directory, so an interrupted run (crash,
   power loss, Ctrl+C) can be continued by re-running the same command — files that
   were already analyzed are skipped. The settings that affect the detections have to
   match the interrupted run, otherwise the analysis starts over; see
   :ref:`resumable-analysis` for details.

birdnet_analyzer.embeddings
---------------------------

.. argparse::
   :ref: birdnet_analyzer.cli.embeddings_parser
   :prog: birdnet_analyzer.embeddings

   Run ``birdnet_analyzer.embeddings`` to extract feature embeddings instead of class predictions.
   The embedding of each 3-second segment is stored in a database folder, which :ref:`birdnet_analyzer.search <cli-search>` and the Search tab of the GUI search; ``--file_output`` also writes all embeddings of the database to a CSV file.
   Embeddings can be used for clustering or similarity analysis. Here is an example:

   .. code:: bash

      python -m birdnet_analyzer.embeddings -i /path/to/audio/folder -db /path/to/database --batch_size 16

   A new database is filled with the embeddings of BirdNET 3.0, or of the version named with ``--birdnet``.
   An existing database keeps the version it was created with, and ``birdnet_analyzer.search`` uses that version for the query.

.. _cli-search:

birdnet_analyzer.search
-----------------------

.. argparse::
   :ref: birdnet_analyzer.cli.search_parser
   :prog: birdnet_analyzer.search

   Run ``birdnet_analyzer.search``, installed as the ``birdnet-search`` command and part of the ``embeddings`` extra, to find the segments of an embeddings database that sound most like a query file.
   ``--audio_root`` is the folder that held the input folder of ``birdnet_analyzer.embeddings``. Here is an example for the database above:

   .. code:: bash

      python -m birdnet_analyzer.search -db /path/to/database -q /path/to/query.wav -o /path/to/results --audio_root /path/to/audio

   :doc:`../best-practices/embeddings` describes the search in the GUI, where you can listen to the results and export them.

.. _cli-evaluation:

birdnet_analyzer.evaluation
---------------------------

.. argparse::
   :ref: birdnet_analyzer.evaluation.evaluation_parser
   :prog: birdnet_analyzer.evaluation

   Run ``birdnet_analyzer.evaluation``, installed as the ``birdnet-evaluate`` command, to compare the result tables of an analysis with your annotations of the same recordings, as the Evaluation tab of the GUI does.
   :doc:`../best-practices/evaluation-tool` explains how the recordings are cut into windows (``--sample_duration``), how tables and classes are paired and what the metrics mean.

   The columns are detected from the tables' headers, so BirdNET's result tables, and Raven selection tables with a class column such as ``Class`` or ``Species``, need no column options. Here is an example:

   .. code:: bash

      python -m birdnet_analyzer.evaluation --annotation_path annotations/ --prediction_path results/ --class_wise --output_dir evaluation/ --plot_metrics_all_thresholds

   For tables with other column names, name the columns in a JSON object, for example ``--columns_annotations '{"Start Time": "onset", "End Time": "offset", "Class": "species"}'``, and likewise with ``--columns_predictions``, which also takes a ``"Confidence"`` column.
   The fields an object leaves out are still detected, and ``null`` means no column, such as ``{"Recording": null}`` to pair by file names only.
   The prediction class column detected is the common name; if your annotations use scientific names, pass ``--columns_predictions '{"Class": "Scientific Name"}'`` (``"Scientific name"`` in CSV files).

   With a file instead of a folder for both paths, the two files are compared as one recording if each holds one recording, whatever their names.
   A combined result table holds several recordings: then only the one named like the annotation file is scored.

   Unlike the GUI, the command does not read the analysis' parameters file: pass ``--sample_duration 5`` for Perch results.
   Without ``--selected_classes``, every class of both sides is scored, and the classes without annotations are left out of the overall score.

.. _cli-segments:

birdnet_analyzer.segments
-------------------------

.. argparse::
   :ref: birdnet_analyzer.cli.segments_parser
   :prog: birdnet_analyzer.segments

   After the analysis, run ``birdnet_analyzer.segments`` to extract short audio segments for species detections to verify results.
   This way, it might be easier to review results instead of loading hundreds of result files manually.

   With ``--annotations``, it cuts training data for a custom classifier out of annotated recordings instead, as described in :ref:`training-annotations`:

   .. code:: bash

      python -m birdnet_analyzer.segments recordings/ --annotations selection_tables/ -o train_data/ --non_event_segments 200
      python -m birdnet_analyzer.train train_data/ -o checkpoints/custom/Custom_Classifier.tflite

.. _cli-species:

birdnet_analyzer.species
-------------------------

.. argparse::
   :ref: birdnet_analyzer.cli.species_parser
   :prog: birdnet_analyzer.species

birdnet_analyzer.train
-------------------------

.. argparse::
   :ref: birdnet_analyzer.cli.train_parser
   :prog: birdnet_analyzer.train

   You can train your own custom classifier on top of BirdNET.
   This is useful if you want to detect species that are not included in the default species list.
   You can also use this to train a classifier for a specific location or season.
   
   All you need is a dataset of labeled audio files, organized in folders by species (we use folder names as labels).
   This also works for non-bird species, as long as you have a dataset of labeled audio files.
   
   Audio files will be resampled to the sample rate of the base model (48 kHz for BirdNET 2.4, 32 kHz for BirdNET 3.0) and converted into 3-second segments (we support different crop segmentation modes for files longer than 3 seconds; we pad with zeros if the file is shorter). We recommend using at least 100 audio files per species (although training also works with less data).

   The classifier is trained on the embeddings of one BirdNET version, chosen with ``--birdnet`` (3.0 by default), and only works with that version.
   
   You can download a sample training data set `here <https://drive.google.com/file/d/16hgka5aJ4U69ane9RQn_quVmgjVY2AY5/edit>`_.

   1. Collect training data and organize in folders based on species names.
   2. Species labels should be in the format ``<scientific name>_<species common name>`` (e.g., ``Poecile atricapillus_Black-capped Chickadee``), but other formats work as well.
   3. It can be helpful to include a non-event class. If you name a folder 'Noise', 'Background', 'Other' or 'Silence', it will be treated as a non-event class.
   4. Run the training script with ``python -m birdnet_analyzer.train <path to training data folder> -o <path to trained classifier model output>``.

   **Training stops early once the validation score (``--autotune_metric``, AUPRC by default) stops improving, and the saved classifier keeps the weights of its best epoch.**

   After training, you can use the custom trained classifier with the ``--classifier`` argument of the ``birdnet_analyzer.analyze`` script.
   If you want to use the custom classifier in Raven, make sure to set ``--model_formats raven``.

   .. note::
      The defaults, including a learning rate chosen for the base model, were chosen by comparing training runs on real recordings; changing the other hyperparameters rarely improved a classifier.
      To experiment anyway, see :doc:`the hyperparameters <../implementation-details/training-hyperparameters>`. ``--autotune`` searches them automatically (it needs the ``train`` extra, ``pip install birdnet_analyzer[train]``, which provides ``optuna``).

   **Example usage** (when downloading and unzipping the sample training data set):

   .. code:: bash

      python -m birdnet_analyzer.train train_data/ -o checkpoints/custom/Custom_Classifier.tflite
      python -m birdnet_analyzer.analyze /path/to/audio/folder --classifier checkpoints/custom/Custom_Classifier.tflite

   .. note::
      Setting a custom classifier will also set the new labels file. The species names come from that file, so ``--locale`` has no effect. A location (``--lat``/``--lon``) keeps the classifier's species that the geo model predicts there or that a predicted species :ref:`counts for <split-species>`, and its classes named like a :ref:`non-event class <faq-non-event-classes>` of the BirdNET version it was trained on, such as ``Engine_Engine``. Classes of its own that the geo model does not know, such as a call type, are removed. If the geo model predicts none of the classifier's species, all classes are kept, with a warning.
   
   **Negative samples**

   You can include negative samples for classes by prefixing the folder names with a '-' (e.g., ``-Poecile atricapillus_Black-capped Chickadee``).
   Do this with samples that definitely do not contain the species.
   Negative samples will only be used for training and not for validation.
   Also keep in mind that negative samples will only be used when a corresponding folder with positive samples exists.
   Negative samples cannot be used for binary classification, instead include these samples in the non-event folder.

   **Multi-label data**

   To train with multi-label data separate the class labels with commas in the folder names (e.g., ``Poecile atricapillus_Black-capped Chickadee,Cardinalis cardinalis_Northern Cardinal``).
   This can also be combined with negative samples as described above.
   A negative sample also counts as not containing any other class, so a recording that does contain another trained species belongs in a combined folder (e.g., ``Cardinalis cardinalis_Northern Cardinal,-Poecile atricapillus_Black-capped Chickadee``).
   The validation split is made per combination of classes, so give each combination at least two files.
   When using multi-label data the upsampling mode will be limited to 'repeat'.

   .. note:: Custom classifiers trained with BirdNET-Analyzer are subject to the license terms of the model they were trained with: the `Apache License 2.0 <https://github.com/birdnet-team/model-converter/blob/main/MODEL_LICENSE.md>`_ with its `acceptable use policy <https://github.com/birdnet-team/model-converter/blob/main/ACCEPTABLE_USE.md>`_ for BirdNET 3.0, the `Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0) <https://creativecommons.org/licenses/by-nc-sa/4.0/>`_ for BirdNET 2.4.