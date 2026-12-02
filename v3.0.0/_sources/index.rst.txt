:bn-layout: wide

BirdNET-Analyzer documentation
==============================

.. toctree::
   :hidden:

   whats-new
   get-started
   best-practices
   reference
   faq
   community

.. raw:: html

   <div class="bn-intro">
     <div class="bn-intro-text">
       <p class="bn-label">Documentation</p>
       <p class="bn-display">BirdNET-Analyzer</p>
       <p class="bn-lead">Analyze large collections of sound recordings with BirdNET: find
         birds and other animals in your recordings, check the detections, and train
         classifiers for sounds of your own.</p>
       <div class="bn-buttons">
         <a class="bn-btn bn-btn-primary" href="installation.html"><svg class="bn-icon" aria-hidden="true"><use href="#bi-download"/></svg>Download and install</a>
         <a class="bn-btn bn-btn-outline" href="whats-new.html">What's new in 3.0</a>
       </div>
     </div>
     <div class="bn-media">
       <img src="_static/gui-hero.png" alt="The Single analysis tab after the analysis of a recording: the audio player and the table of detections with species and confidence scores" width="1280" height="1082">
     </div>
   </div>

   <div class="bn-band">
     <div class="bn-band-head">
       <p class="bn-label">Get started</p>
       <h2>Installation and usage</h2>
     </div>
     <div class="bn-grid bn-grid-4">
       <a class="bn-feature" href="installation.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true"><use href="#bi-download"/></svg></span>
         <h3>Installation</h3>
         <p>Installers for Windows, macOS and Linux, the Python package, and computers without internet access.</p>
       </a>
       <a class="bn-feature" href="upgrading.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true"><use href="#bi-layers"/></svg></span>
         <h3>Upgrading from 2.4</h3>
         <p>What changes for your results and files with version 3.0, in plain words.</p>
       </a>
       <a class="bn-feature" href="usage/gui.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true"><use href="#bi-sliders"/></svg></span>
         <h3>Using the GUI</h3>
         <p>Analyze single recordings or whole folders, and pause and continue long analyses.</p>
       </a>
       <a class="bn-feature" href="usage/cli.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true"><use href="#bi-terminal"/></svg></span>
         <h3>Command line</h3>
         <p>Every command and option, for scripts, servers and large pipelines.</p>
       </a>
     </div>
   </div>

   <div class="bn-band">
     <div class="bn-band-head">
       <p class="bn-label">Guides</p>
       <h2>After the analysis</h2>
       <p>Restrict the species, check the detections, train classifiers and measure how well a model works on your recordings.</p>
     </div>
     <div class="bn-grid bn-grid-3">
       <a class="bn-feature" href="best-practices/species-lists.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true"><use href="#bi-globe2"/></svg></span>
         <h3>Species lists</h3>
         <p>Limit an analysis to the species you expect, from your own list or from a location and season.</p>
       </a>
       <a class="bn-feature" href="best-practices/segment-review.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true"><use href="#bi-soundwave"/></svg></span>
         <h3>Segment review</h3>
         <p>Listen to the detections of a species, mark them right or wrong, and choose a threshold.</p>
       </a>
       <a class="bn-feature" href="best-practices/training.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true"><use href="#bi-mortarboard"/></svg></span>
         <h3>Training custom classifiers</h3>
         <p>Teach BirdNET species or sounds it does not know.</p>
       </a>
       <a class="bn-feature" href="best-practices/evaluation-tool.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true"><use href="#bi-bar-chart-line"/></svg></span>
         <h3>Evaluation</h3>
         <p>Compare detections with your own annotations to see how well a model works on your data.</p>
       </a>
       <a class="bn-feature" href="best-practices/embeddings.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true"><use href="#bi-search"/></svg></span>
         <h3>Embeddings and search</h3>
         <p>Find sounds similar to an example in large collections of recordings.</p>
       </a>
       <a class="bn-feature" href="models.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true"><use href="#bi-cpu"/></svg></span>
         <h3>Models</h3>
         <p>BirdNET 3.0, BirdNET 2.4 and Perch v2: what each model covers and how they differ.</p>
       </a>
     </div>
   </div>

About BirdNET-Analyzer
----------------------

BirdNET-Analyzer is developed by the `K. Lisa Yang Center for Conservation Bioacoustics
<https://www.birds.cornell.edu/ccb/>`_ at the `Cornell Lab of Ornithology
<https://www.birds.cornell.edu/home>`_ in collaboration with `Chemnitz University of
Technology <https://www.tu-chemnitz.de/index.html>`_. Go to `birdnet.cornell.edu
<https://birdnet.cornell.edu>`_ to learn more about the project and the other BirdNET
tools.

Want to use BirdNET to analyze a large dataset? Don't hesitate to contact us:
ccb-birdnet@cornell.edu. Questions about using BirdNET-Analyzer are welcome in the
`discussions <https://github.com/birdnet-team/BirdNET-Analyzer/discussions>`_ and on
`Reddit <https://www.reddit.com/r/BirdNET_Analyzer/>`_; problems and feature requests in
the `issue tracker <https://github.com/birdnet-team/BirdNET-Analyzer/issues>`_.

.. _citing:

Citing BirdNET-Analyzer
-----------------------

Feel free to use BirdNET for your acoustic analyses and research. If you do, please cite
as:

.. code-block:: bibtex

   @article{kahl2021birdnet,
     title={BirdNET: A deep learning solution for avian diversity monitoring},
     author={Kahl, Stefan and Wood, Connor M and Eibl, Maximilian and Klinck, Holger},
     journal={Ecological Informatics},
     volume={61},
     pages={101236},
     year={2021},
     publisher={Elsevier}
   }

Please also state the version of BirdNET-Analyzer and the model you used, for example
"BirdNET-Analyzer 3.0.0 with the BirdNET 3.0 model", and the settings that differ from the
defaults. A batch analysis and the command line write them to ``birdnet.analyze-params.csv``
in the output folder.

.. _license:

License
-------

**Source code:** The source code of BirdNET-Analyzer is licensed under the `MIT License
<https://opensource.org/licenses/MIT>`_.

**Models:** The BirdNET 3.0 models, the acoustic model and its geolocation model, are
licensed under the `Apache License 2.0
<https://github.com/birdnet-team/model-converter/blob/main/MODEL_LICENSE.md>`_ and come with
an `acceptable use policy
<https://github.com/birdnet-team/model-converter/blob/main/ACCEPTABLE_USE.md>`_. BirdNET 2.4
and the older BirdNET models are licensed under the `Creative Commons
Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0)
<https://creativecommons.org/licenses/by-nc-sa/4.0/>`_.

Please make sure you review and adhere to the specific license terms provided with each
model. All educational and research purposes are considered non-commercial use, so you may
use the BirdNET models freely for them.

Funding
-------

Our work in the K. Lisa Yang Center for Conservation Bioacoustics is made possible by the
generosity of K. Lisa Yang to advance innovative conservation technologies to inspire and
inform the conservation of wildlife and habitats.

The development of BirdNET is supported by the German Federal Ministry of Research,
Technology and Space (FKZ 01|S22072), the German Federal Ministry for the Environment,
Climate Action, Nature Conservation and Nuclear Safety (FKZ 67KI31040E), the German Federal
Ministry of Economic Affairs and Energy (FKZ 16KN095550), the Deutsche Bundesstiftung Umwelt
(project 39263/01) and the European Social Fund.
