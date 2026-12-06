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

Where do I report a problem?
----------------------------

:doc:`report-a-problem` describes how to report an error or suggest an improvement, on GitHub or by email, and what to include.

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