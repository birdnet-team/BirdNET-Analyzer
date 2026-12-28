FAQ
===

We will answer frequently asked questions here. If you have a question that is not answered here, please let us know at `ccb-birdnet@cornell.edu <mailto:ccb-birdnet@cornell.edu>`_.

What is BirdNET-Analyzer?
-------------------------

BirdNET-Analyzer is a program for analyzing sound recordings with the BirdNET models. It finds birds and, with BirdNET 3.0, also insects, amphibians, mammals and other animals in recordings, and it has tools for training custom classifiers, extracting segments and reviewing results.

How do I install BirdNET-Analyzer?
----------------------------------

BirdNET-Analyzer can be installed using different methods, including:

- | **Application**: Download the installer for Windows or macOS, or a package for Linux, as described under :ref:`installation`.
- | **Raven Pro**: Follow the instructions provided in the Raven Pro documentation.
- | **Python Package**: Install via pip using `pip install birdnet_analyzer`.
- | **From source**: Clone the repository and install it with pip, as described under :ref:`installation`.
- | **Docker**: Run the analysis and the other tools of the base package in the image described under :doc:`usage/docker`.

.. _recover-flac:

How can I recover a FLAC recording the analysis skips?
------------------------------------------------------

Some recorders write a FLAC file that FFmpeg can decode but the analysis cannot
read. With the Python package and ``ffmpeg`` on your path, try making a new copy
outside the folder you analyzed:

.. code-block:: console

   python -m birdnet_analyzer.recover_flac "recordings/site 1.flac" "site 1.flac"

The command leaves the original alone and refuses to overwrite an existing file.
It checks the entire copy with the reader the analysis uses, including the sample
rate, channels, sample count and decoded audio. It needs a native FLAC with a
known sample count and an output folder that supports hard links. Keep the
original for recorder metadata that may not survive conversion.

Analyze the copy separately. If your source folder includes both files, a folder
analysis may count the same recording twice.

Where do I report a problem?
----------------------------

:doc:`report-a-problem` describes how to report an error or suggest an improvement, on GitHub or by email, and what to include.

.. _faq-same-results:

Does BirdNET 2.4 give the same results in every version of BirdNET-Analyzer?
----------------------------------------------------------------------------

Mostly yes. We compared versions 1.2.0, 1.5.0, 2.4.0 and 3.0.0. They all use the same
BirdNET 2.4 model file. With a sensitivity of 1, no overlap and recordings at 44.1 kHz or
more, they found the same detections in our tests. The scores differed by less than 0.004,
so a detection right at the minimum confidence can appear in one version and not in another.
Version 3.1 was not part of this comparison. It changes some results of BirdNET 2.4 from
those of version 3.0.0, for example for MP3 recordings with a low bitrate, with a location
and with a species list that names a split species; :doc:`upgrading-3-0` describes these
changes.

The results differ in these cases:

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - If you use
     - Changed in
     - What is different
   * - a sensitivity other than 1
     - 2.0
     - The setting works in another way, see :doc:`implementation-details/sensitivity`. You
       can get several times as many detections, or far fewer.
   * - a sensitivity below 0.75 or above 1.25 in the GUI
     - 3.0
     - Version 2.4.0 accepts such a value but uses 0.75 or 1.25 instead. Version 3.0.0 uses
       the value you set.
   * - an overlap
     - 2.1.1
     - Older versions can miss the last segment of a recording. In recordings longer than
       10 minutes, the times they report can be too early. This error can grow every
       10 minutes, each time by up to the length of the overlap.
   * - recordings below 44.1 kHz
     - 3.0
     - The audio is converted to 48 kHz in another way. In our tests, about one detection
       in six above a confidence of 0.25 was found by only one of 2.4.0 and 3.0.0.
   * - a minimum or maximum bandpass frequency, or an audio speed modification
     - 3.0
     - The scores change, see :ref:`upgrade-2-4-scores`.
   * - merged consecutive detections
     - 3.0
     - When more than three segments are merged, the score is the mean of all of them.
       Version 2.4.0 took the mean of the three highest.
   * - recordings whose last piece is shorter than 1 second
     - 3.0
     - That piece is analyzed. Older versions leave it out.

To compare versions, set every value yourself, because the defaults changed. For example,
the minimum confidence in the GUI starts at 0.5 in 1.x and at 0.25 since 2.0.

Analyze all recordings of a project with one version, and name that version when you
publish the results.

What licenses are used in BirdNET-Analyzer?
-------------------------------------------

BirdNET-Analyzer source code is released under the **MIT License**. The BirdNET 3.0 models, the acoustic model and its geolocation model, are licensed under the `Apache License 2.0 <https://github.com/birdnet-team/model-converter/blob/main/MODEL_LICENSE.md>`_ and come with an `acceptable use policy <https://github.com/birdnet-team/model-converter/blob/main/ACCEPTABLE_USE.md>`_. BirdNET 2.4 and the older BirdNET models are licensed under the **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0)**. Please review and adhere to the specific license terms provided with each model.
Custom models trained with BirdNET-Analyzer are subject to the license terms of the model they were trained with.

.. note:: All educational and research purposes are considered non-commercial use, so you may use the BirdNET models freely for them.

Please get in touch if you have any questions or need further assistance. 

How can I contribute training data to BirdNET?
----------------------------------------------

The preferred way to contribute labeled audio recordings is through the `Xeno-Canto <https://www.xeno-canto.org/>`_ platform. We regularly download new recordings from Xeno-Canto to improve the models.

Fully annotated soundscape recordings should be shared on Zenodo or other data repositories - this way, they can be used for training and validation by the BirdNET team and other researchers.

If you have large amounts of validated detections, please get in touch with us at `ccb-birdnet@cornell.edu <mailto:ccb-birdnet@cornell.edu>`_.

.. _faq-non-event-classes:

What are the non-event classes in BirdNET?
------------------------------------------

BirdNET 3.0 has 16 classes for sounds that do not come from animals: Aircraft, Boat, Chainsaw, Engine, Explosion, Fire, Fireworks, Gun, Hammer, Motor vehicle, Music, Power tool, Sawing, Siren, Train and Vehicle horn. People are not among them: they are a species of BirdNET 3.0, *Human* (*Homo sapiens*).

BirdNET 2.4 has 11 non-event classes:

* Human non-vocal_Human non-vocal
* Human vocal_Human vocal
* Human whistle_Human whistle
* Noise_Noise
* Dog_Dog
* Engine_Engine
* Environmental_Environmental
* Fireworks_Fireworks
* Gun_Gun
* Power tools_Power tools
* Siren_Siren

`Noise_Noise` and `Environmental_Environmental` are auxiliary classes used for training and will never be predicted by the model.

An analysis limited to a location (:guilabel:`Species by location`, or ``--lat`` and ``--lon``) keeps these classes, and with Perch its 198 sound classes, such as *Speech*, *Rain* and *Siren*: these sounds have no range, so a location says nothing about them. :ref:`species-by-location` says how to leave them out.
