Models
======

BirdNET-Analyzer offers three models. Choose one under :guilabel:`Model selection` in the GUI
or with an option on the command line. A classifier you trained yourself is a further
choice, see :doc:`best-practices/training`.

.. list-table::
   :header-rows: 1
   :stub-columns: 1
   :widths: 22 26 26 26

   * -
     - BirdNET 3.0
     - BirdNET 2.4
     - Perch v2
   * - Command line
     - the default
     - ``--birdnet 2.4``
     - ``--use_perch``
   * - Classes
     - 11,725
     - 6,522
     - 14,795
   * - Species
     - 11,709, of them 9,788 birds
     - 6,511, of them 6,421 birds
     - 14,597
   * - Other sounds
     - 16 classes, such as engines and sirens
     - 11 classes, three of them for human sounds
     - 198 classes
   * - Segment length
     - 3 s
     - 3 s
     - 5 s
   * - Label languages
     - 29
     - 27
     - scientific names only
   * - Sensitivity setting
     - applies
     - applies
     - does not apply
   * - Species by location
     - BirdNET location model 4.0
     - species range model of BirdNET 2.4
     - not offered in the GUI
   * - Training a custom classifier
     - yes
     - yes
     - no
   * - On your computer
     - part of the installers and Linux packages
     - downloaded at first use (77 MB)
     - downloaded at first use (379 MB)

The GUI shows the classes, label languages, segment length and location filter of the
selected model below the choice. In BirdNET 3.0, people are a species among the mammals,
*Human* (*Homo sapiens*).

BirdNET 3.0
-----------

The default model. The BirdNET team publishes it as *BirdNET+ V3.0 Global 12K*;
:doc:`whats-new` compares it with BirdNET 2.4.

* 32 kHz sampling rate and 3-second segments; recordings with another sampling rate are
  resampled
* embedding size of 1280
* runs on ONNX Runtime
* location filters and species lists for a location come from the BirdNET location model
  4.0 (*BirdNET+ Geomodel V4.0*, 17,612 species), which has 11,655 of the 11,709 species
  of the acoustic model and also predicts species the acoustic model does not have

Where it comes from:

* Model files: `Zenodo, DOI 10.5281/zenodo.24362980 <https://doi.org/10.5281/zenodo.24362980>`_.
  BirdNET-Analyzer uses version 3.0.1 of the files.
* Architecture, training, code examples and benchmarks:
  `birdnet-V3.0-dev <https://github.com/birdnet-team/birdnet-V3.0-dev>`_
* Location model: `geomodel <https://github.com/birdnet-team/geomodel>`_, release
  `4.0 <https://github.com/birdnet-team/geomodel/releases/tag/v4.0>`_
* Species names and their IDs:
  `BirdNET+ Taxonomy <https://github.com/birdnet-team/birdnet-taxonomy>`_

BirdNET 2.4
-----------

The model of BirdNET-Analyzer 1.x and 2.x, from June 2023. Use it to continue a project that was
started with it; see :doc:`upgrading`. The Mac app contains it, elsewhere the first use
downloads it.

* 48 kHz sampling rate and 3-second segments; recordings with another sampling rate are
  resampled
* EfficientNetB0-like backbone with an embedding size of 1024
* 0.826 GFLOPs, 50.5 MB as FP32
* runs on TensorFlow Lite
* a location filter uses the species range model V2.4 - V2 of January 2024, which is based
  on eBird data and downloaded at first use (46 MB); :doc:`best-practices/species-lists`
  describes it and its limits

The model computes two mel spectrograms of each segment as its input:

* the first with fmin = 0 Hz and fmax = 3000 Hz; nfft = 2048; hop size = 278; 96 mel bins
* the second with fmin = 500 Hz and fmax = 15 kHz; nfft = 1024; hop size = 280; 96 mel bins

Both have a final resolution of 96x511 pixels. The audio is normalized between -1 and 1
before, and the spectrogram values are scaled non-linearly as described by
`Schlüter 2018 <http://ceur-ws.org/Vol-2125/paper_181.pdf>`_.

.. _birdnet-2-4-shift:

The scores of BirdNET 2.4 depend on the exact start of each segment. The model file
computes the spectrograms from only the real part of the Fourier transform, and the real
part changes when the audio is shifted by a single sample. Every version of
BirdNET-Analyzer is therefore affected. On 155 annotated recordings (18.8 hours), 19 % of
the detections above a confidence of 0.25 were found in only one of two runs, with and
without the first sample. Precision and recall were nearly unchanged. On 45 minutes of
these recordings, the same test gave 10 % with BirdNET 2.4 and 0.8 % with BirdNET 3.0. A
classifier trained on BirdNET 2.4 is affected as well.

Do not rely on a single detection near the minimum confidence, above all with BirdNET 2.4.
Such a detection can appear or disappear when a recording is cut, decoded or resampled in
another way.

Where it comes from:

* Model files: `Zenodo, DOI 10.5281/zenodo.15050749 <https://doi.org/10.5281/zenodo.15050749>`_
* Architecture:
  `this comment <https://github.com/birdnet-team/BirdNET-Analyzer/issues/177#issuecomment-1772538736>`_
* Species range model:
  `this discussion post <https://github.com/birdnet-team/BirdNET-Analyzer/discussions/234>`_

Perch v2
--------

A bioacoustics model by Google, called Perch 2.0 in its paper.

* 32 kHz sampling rate and 5-second segments
* embedding size of 1536
* 14,597 species, named by their scientific name only, and 198 sound classes such as
  Aircraft and Dog
* confidences are softmax probabilities, which add up to 1 over all classes of a
  segment; like the BirdNET scores, they are not the probability that a detection is
  correct. The sensitivity setting does not apply
* runs on TensorFlow
* downloaded the first time it is used (379 MB)

Where it comes from:

* Paper: `Perch 2.0: The Bittern Lesson for Bioacoustics <https://arxiv.org/abs/2508.04665>`_
* Model: `Kaggle <https://www.kaggle.com/models/google/bird-vocalization-classifier>`_
* Code: `perch-hoplite <https://github.com/google-research/perch-hoplite>`_

Licenses
--------

The BirdNET 3.0 models, the acoustic model and its location model, are licensed under the
`Apache License 2.0 <https://github.com/birdnet-team/model-converter/blob/main/MODEL_LICENSE.md>`_
and come with an
`acceptable use policy <https://github.com/birdnet-team/model-converter/blob/main/ACCEPTABLE_USE.md>`_.
The location model's species names in languages other than English are adapted from the
`BirdNET+ Taxonomy <https://birdnet.cornell.edu/taxonomy>`_ v0.6-Dec2026, which is licensed
under `CC BY-SA 4.0 <https://creativecommons.org/licenses/by-sa/4.0/>`_.
BirdNET 2.4 and the older BirdNET models are licensed under the
`Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0) <https://creativecommons.org/licenses/by-nc-sa/4.0/>`_.
Perch v2 has its own license, which its model page states.

To cite BirdNET in a publication, see :ref:`citing`.

Older BirdNET models
--------------------

The models V1.1 to V2.1 and V2.3 can still be used, as a :guilabel:`Custom classifier` in the
GUI or with ``--classifier`` on the command line. V2.2 cannot be loaded, and the App model
has no TFLite file. Download the model and unzip it.

* GUI: Copy the ``*_Labels.txt`` file of the model to the name of the ``*_Model_FP32.tflite`` file with ``_Labels.txt`` in place of ``.tflite``, for example ``BirdNET_GLOBAL_3K_V2.3_Model_FP32_Labels.txt``, then select the ``*_Model_FP32.tflite`` file under :guilabel:`Model selection`, :guilabel:`Custom classifier`. The summary shown below the model choice tells you which BirdNET version the classifier's layout matches, how many classes it has and whether it replaces or extends the official classes, so you can check that the right file was picked.
* CLI: ``python -m birdnet_analyzer.analyze ... --classifier 'path_to_Model_FP32.tflite' --cc_species_list 'path_to_Labels.txt'``

.. list-table::
   :header-rows: 1
   :widths: 12 22 46 20

   * - Version
     - Classes
     - Notes
     - Download
   * - V2.3
     - 3,337 worldwide, incl. 11 non-event classes
     - Embedding size of 1024 instead of 320; 36.4 MB as FP32, 0.698 GFLOPs.
     - `V2.3.zip <https://drive.google.com/file/d/1hhwQBVBngGnEhmqYeDksIW8ZY1FJmwyi>`_
   * - V2.2
     - 3,337 worldwide, incl. 11 non-event classes
     - Smaller and faster than V2.1 (21.3 MB as FP32, 1.31 GFLOPs). Cannot be loaded.
     - `V2.2.zip <https://drive.google.com/file/d/166w8IAkXGKp6ClKb8vaniG1DmOr8Fwem>`_
   * - V2.1
     - 2,434 worldwide, incl. 11 non-event classes
     - Architecture of V2.0, extended 2022 training data.
     - `V2.1.zip <https://drive.google.com/file/d/15cvPiezn_6H2tQs1FGMVrVdqiwLjLRms>`_
   * - V2.0
     - 1,328 worldwide, incl. 11 non-event classes
     - Design of V1.4, but wider; extended 2022 training data.
     - `V2.0.zip <https://drive.google.com/file/d/1h2Tbk_29ghNdK62ynrdRWyxT4H1fpFGs>`_
   * - V1.4
     - 1,133 birds and non-birds, North America and Europe
     - Smaller, deeper and faster, 30 % of the size of V1.3; linear spectrogram and
       EfficientNet blocks; extended 2021 training data.
     - `V1.4.zip <https://drive.google.com/file/d/1h14-Y8dOrPr9XCWfIoUjlWMJ9aWyNkKa>`_
   * - V1.3
     - 1,133 birds and non-birds, North America and Europe
     - Linear frequency scale for the spectrograms; V2 fusion blocks and V1 efficient
       blocks; extended 2021 training data.
     - `V1.3.zip <https://drive.google.com/file/d/1h0nJzPjyJWbkfPyaWpS332xUwzDOygs9>`_
   * - V1.2
     - 1,133 birds and non-birds, North America and Europe
     - Based on EfficientNet V2 blocks; V2 fusion blocks and V1 efficient blocks; extended
       2021 training data.
     - `V1.2.zip <https://drive.google.com/file/d/1h-il_W6t8Tz_XHrRMO1zcp_ThYp9QPLK>`_
   * - V1.1
     - 1,133 birds and non-birds, North America and Europe
     - Based on Wide-ResNet, like the App model; extended 2021 training data.
     - `V1.1.zip <https://drive.google.com/file/d/1gzpwiCAf2HkfcAmlRq1K9Q0KrDsd5nGP>`_
   * - App model
     - about 3,000 species worldwide
     - Based on Wide-ResNet; made for the BirdNET app. No TFLite file.
     - `App-Model.zip <https://drive.google.com/file/d/1gxkxPFlaTYxHFqAODDHYGUX8uEkZDWaL>`_
