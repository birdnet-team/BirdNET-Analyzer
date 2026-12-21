:bn-layout: wide
:bn-nav-title: What's new
:bn-nav-badge: 3.1

What's new in BirdNET-Analyzer 3.1
==================================

.. raw:: html

   <div class="bn-intro">
     <div class="bn-intro-text">
       <p class="bn-label">Release 3.1.0</p>
       <p class="bn-display">BirdNET-Analyzer 3.1</p>
       <p class="bn-lead">Version 3.1 keeps BirdNET 3.0 as the default model and changes
         some results, for example with a location and for MP3 recordings with a low
         bitrate. After the list of what is new in version 3.1, this page compares version
         3.0.0 with version 2.4.0.</p>
       <div class="bn-buttons">
         <a class="bn-btn bn-btn-primary" href="download.html"><svg class="bn-icon" aria-hidden="true"><use href="#bi-download"/></svg>Download</a>
         <a class="bn-btn bn-btn-outline" href="upgrading-3-0.html">Upgrading from 3.0</a>
         <a class="bn-btn bn-btn-outline" href="upgrading.html">Upgrading from 2.4</a>
       </div>
     </div>
     <figure class="bn-facts">
       <table class="bn-data">
         <thead><tr><th>Version</th><th>2.4.0</th><th>3.0.0 and 3.1.0</th></tr></thead>
         <tbody>
           <tr><td>Default model</td><td>BirdNET 2.4</td><td>BirdNET 3.0</td></tr>
           <tr><td>Classes of the default model</td><td>6,522</td><td>11,725</td></tr>
           <tr><td>Bird species among them</td><td>6,421</td><td>9,788</td></tr>
           <tr><td>Average precision on WABAD</td><td>0.272</td><td>0.552</td></tr>
           <tr><td>Other models</td><td>Perch v2</td><td>BirdNET 2.4, Perch v2</td></tr>
           <tr><td>Custom classifiers are trained on</td><td>BirdNET 2.4</td><td>BirdNET 3.0 or 2.4</td></tr>
           <tr><td>Installers</td><td>Windows, macOS</td><td>Windows, macOS, Linux</td></tr>
         </tbody>
       </table>
       <figcaption class="bn-note">Average precision of the default model on 945 bird
         species at 66 sites, see <a href="#accuracy">Accuracy on the WABAD benchmark</a>.</figcaption>
     </figure>
   </div>

   <div class="bn-band" id="features-3-1">
     <div class="bn-band-head">
       <h2>New in version 3.1</h2>
       <p>Additions since version 3.0.0.</p>
     </div>
     <dl class="bn-points">
       <div><dt><a href="usage/gui.html#settings-of-an-analysis">Minimum confidence per species</a></dt>
         <dd>Analyses and the Segments tab can take the minimum confidence of individual
           species from a file, for example the thresholds found in the Review tab.</dd></div>
       <div><dt><a href="best-practices/segment-review.html#setting-parameters">Segments for review</a></dt>
         <dd>The Segments tab can extract a percentage of each species' detections instead
           of a maximum number, and the detections of chosen species only.</dd></div>
       <div><dt><a href="best-practices/training.html#training-data-from-annotations">Training data from annotations</a></dt>
         <dd>The Train tab cuts recordings annotated in Raven selection tables, or in other
           tables with a begin, an end and a class column, into training data.</dd></div>
       <div><dt><a href="usage/gui.html#analyze-one-recording">Spectrogram player</a></dt>
         <dd>With <span class="guilabel">Show spectrogram</span> ticked, the Single analysis
           tab shows the recording as a spectrogram that you can zoom and play, with the
           detections on it.</dd></div>
       <div><dt><a href="usage/gui.html#analyze-a-folder-of-recordings">Which files a run replaces and writes</a></dt>
         <dd>Before a run, a box says when it would replace earlier files. After a run, the
           tab says what it wrote where, and <span class="guilabel">Open folder</span> opens
           that folder.</dd></div>
       <div><dt>Less memory for large folders</dt>
         <dd>With the default settings and the installers of version 3.0.0, a folder analysis
           needed more than 3 MB for each recording of 2 minutes, so large folders could run
           out of memory.
           In version 3.1 the memory hardly grows with the number of recordings.</dd></div>
       <div><dt><a href="report-a-problem.html">Report a problem</a></dt>
         <dd><span class="guilabel">Report a problem</span> in the Settings tab opens the
           problem form in your browser, with the version and your system filled in.</dd></div>
       <div><dt><a href="usage/gpu.html">NVIDIA graphics cards</a></dt>
         <dd>With BirdNET-Analyzer installed as a Python package, an NVIDIA graphics card
           can run analyses with BirdNET 3.0 and compute the embeddings of a training on
           BirdNET 3.0. The GUI, the installers, the Linux packages and the Docker image
           use the processor only.</dd></div>
     </dl>
     <p class="bn-note"><a href="upgrading-3-0.html">Upgrading from 3.0</a> says what
       changes in results and files. All changes are listed in the
       <a href="https://github.com/birdnet-team/BirdNET-Analyzer/releases/tag/v3.1.0">release notes</a>.</p>
   </div>

   <div class="bn-band" id="classes">
     <div class="bn-split">
       <div>
         <div class="bn-band-head">
           <h2>Classes of BirdNET 3.0 and BirdNET 2.4</h2>
           <p>BirdNET 3.0 has 11,725 classes, BirdNET 2.4 has 6,522. Besides more bird
             species, BirdNET 3.0 covers insects, amphibians, mammals, fish and reptiles, and
             other sounds such as engines and sirens. People are one class, <em>Human</em>,
             where BirdNET 2.4 has three classes for human sounds.</p>
         </div>
         <p class="bn-note">BirdNET 3.0 analyzes 3-second segments at a sample rate of
           32 kHz. BirdNET 2.4 and Perch v2 remain available under
           <span class="guilabel">Model selection</span>. Details on the
           <a href="models.html">Models</a> page.</p>
       </div>
       <figure class="bn-chart">
         <p class="bn-chart-title">Classes per group</p>
         <div class="bn-table-scroll">
         <table class="bn-data bn-data-narrow">
           <thead><tr><th>Group</th><th>BirdNET 2.4</th><th>BirdNET 3.0</th></tr></thead>
           <tbody>
             <tr><td>Birds</td><td>6,421</td><td>9,788</td></tr>
             <tr><td>Insects</td><td>42</td><td>802</td></tr>
             <tr><td>Amphibians</td><td>41</td><td>649</td></tr>
             <tr><td>Mammals</td><td>7</td><td>419</td></tr>
             <tr><td>Fish</td><td>0</td><td>35</td></tr>
             <tr><td>Reptiles</td><td>0</td><td>15</td></tr>
             <tr><td>Arachnids</td><td>0</td><td>1</td></tr>
             <tr><td>Other sounds</td><td>11</td><td>16</td></tr>
             <tr class="bn-total"><td>Total</td><td>6,522</td><td>11,725</td></tr>
           </tbody>
         </table>
         </div>
       </figure>
     </div>
   </div>

   <div class="bn-band" id="accuracy">
     <div class="bn-split">
       <div>
         <div class="bn-band-head">
           <h2>Accuracy on the WABAD benchmark</h2>
           <p>WABAD is a public set of expert-annotated soundscape recordings from 66 sites
             on six continents. On it, BirdNET 3.0 reaches about twice the average precision
             of BirdNET 2.4. The BirdNET team compared five models: the three
             BirdNET-Analyzer offers, BirdCODE and AudioProtoPNet. BirdNET 3.0 has the
             highest average precision overall and in every region except Africa and Asia,
             where BirdCODE is ahead.</p>
         </div>
         <p class="bn-note"><a href="best-practices/evaluation-tool.html#eval-metrics">Average
           precision</a>, computed once over all 3-second windows and species together and
           not as a mean over the species, on the 945 bird species that all compared models
           can predict. Perch v2, called Perch 2.0 in the report, was given 5 seconds of
           audio around each window. The table shows the three models BirdNET-Analyzer
           offers. Africa and Asia have only four and two sites. All models learned from
           public sound archives, so it cannot be ruled out that some were trained on
           recordings from the same places or recordists as WABAD. Method and per-species
           results:
           <a href="https://github.com/birdnet-team/birdnet-V3.0-dev/blob/main/docs/wabad.md">BirdNET 3.0 on WABAD</a>.</p>
       </div>
       <figure class="bn-chart">
         <p class="bn-chart-title">Average precision on WABAD</p>
         <p class="bn-chart-sub">945 bird species, 66 sites; higher is better.</p>
         <div class="bn-group">
           <div class="bn-bar-row" title="BirdNET 3.0: 0.552"><span class="bn-bar-label">BirdNET 3.0</span><span class="bn-bar-track"><span class="bn-bar bn-c-30" style="width:85%"></span><span class="bn-bar-value">0.552</span></span></div>
           <div class="bn-bar-row" title="Perch v2: 0.352"><span class="bn-bar-label">Perch v2</span><span class="bn-bar-track"><span class="bn-bar bn-c-perch" style="width:54.2%"></span><span class="bn-bar-value">0.352</span></span></div>
           <div class="bn-bar-row" title="BirdNET 2.4: 0.272"><span class="bn-bar-label">BirdNET 2.4</span><span class="bn-bar-track"><span class="bn-bar bn-c-24" style="width:41.9%"></span><span class="bn-bar-value">0.272</span></span></div>
         </div>
         <p class="bn-chart-title bn-chart-title-next">Average precision by region</p>
         <div class="bn-table-scroll">
         <table class="bn-data">
           <thead><tr><th>Region</th><th>Sites</th><th>Species</th><th>BirdNET 3.0</th><th>Perch v2</th><th>BirdNET 2.4</th></tr></thead>
           <tbody>
             <tr><td>Europe</td><td>27</td><td>168</td><td>0.645</td><td>0.488</td><td>0.333</td></tr>
             <tr><td>North America</td><td>6</td><td>80</td><td>0.678</td><td>0.515</td><td>0.372</td></tr>
             <tr><td>Central America and Caribbean</td><td>7</td><td>127</td><td>0.624</td><td>0.430</td><td>0.346</td></tr>
             <tr><td>South America</td><td>17</td><td>394</td><td>0.556</td><td>0.358</td><td>0.311</td></tr>
             <tr><td>Africa</td><td>4</td><td>136</td><td>0.452</td><td>0.433</td><td>0.269</td></tr>
             <tr><td>Asia</td><td>2</td><td>66</td><td>0.504</td><td>0.485</td><td>0.413</td></tr>
             <tr><td>Oceania and Pacific</td><td>3</td><td>36</td><td>0.515</td><td>0.229</td><td>0.399</td></tr>
             <tr class="bn-total"><td>All sites</td><td>66</td><td>945</td><td>0.552</td><td>0.352</td><td>0.272</td></tr>
           </tbody>
         </table>
         </div>
       </figure>
     </div>
   </div>

   <div class="bn-band" id="speed">
     <div class="bn-split">
       <div>
         <div class="bn-band-head">
           <h2>Analysis time</h2>
           <p>With the same model, BirdNET 2.4, version 3.0.0 analyzes a long recording
             two to five times as fast as 2.4.0, because it works on several parts of a
             recording at once. BirdNET 3.0 is a larger model and takes two to three times
             as long as BirdNET 2.4. With the default model of each version, a long
             recording was analyzed faster than in 2.4.0 on the Windows and Linux test
             computers and slower on the Mac.</p>
         </div>
         <p class="bn-note">A folder of several recordings gains less: one hour of audio in
           six files took 31 seconds in 2.4.0, 22 seconds with BirdNET 2.4 in 3.0.0 and 62
           seconds with BirdNET 3.0 on the Mac. BirdNET 3.0 also needs more memory, so
           on a computer with little memory the program runs fewer analyses side by side.</p>
       </div>
       <figure class="bn-chart">
         <p class="bn-chart-title">Time to analyze one 60-minute recording</p>
         <p class="bn-chart-sub">Seconds for the fastest of repeated runs; shorter is better.</p>
         <ul class="bn-legend">
           <li><span class="bn-swatch bn-c-240"></span>2.4.0 with BirdNET 2.4</li>
           <li><span class="bn-swatch bn-c-24"></span>3.0.0 with BirdNET 2.4</li>
           <li><span class="bn-swatch bn-c-30"></span>3.0.0 with BirdNET 3.0</li>
         </ul>
         <div class="bn-group">
           <p class="bn-group-label">Windows laptop, installed application</p>
           <div class="bn-bar-row" title="Windows, 2.4.0 with BirdNET 2.4: 103.3 s"><span class="bn-bar-label">2.4.0 · 2.4</span><span class="bn-bar-track"><span class="bn-bar bn-c-240" style="width:85%"></span><span class="bn-bar-value">103 s</span></span></div>
           <div class="bn-bar-row" title="Windows, 3.0.0 with BirdNET 2.4: 20.7 s"><span class="bn-bar-label">3.0.0 · 2.4</span><span class="bn-bar-track"><span class="bn-bar bn-c-24" style="width:17%"></span><span class="bn-bar-value">21 s</span></span></div>
           <div class="bn-bar-row" title="Windows, 3.0.0 with BirdNET 3.0: 39.2 s"><span class="bn-bar-label">3.0.0 · 3.0</span><span class="bn-bar-track"><span class="bn-bar bn-c-30" style="width:32.3%"></span><span class="bn-bar-value">39 s</span></span></div>
         </div>
         <div class="bn-group">
           <p class="bn-group-label">Mac laptop (Apple M1), Python package</p>
           <div class="bn-bar-row" title="macOS, 2.4.0 with BirdNET 2.4: 45.4 s"><span class="bn-bar-label">2.4.0 · 2.4</span><span class="bn-bar-track"><span class="bn-bar bn-c-240" style="width:37.4%"></span><span class="bn-bar-value">45 s</span></span></div>
           <div class="bn-bar-row" title="macOS, 3.0.0 with BirdNET 2.4: 18.8 s"><span class="bn-bar-label">3.0.0 · 2.4</span><span class="bn-bar-track"><span class="bn-bar bn-c-24" style="width:15.5%"></span><span class="bn-bar-value">19 s</span></span></div>
           <div class="bn-bar-row" title="macOS, 3.0.0 with BirdNET 3.0: 54.5 s"><span class="bn-bar-label">3.0.0 · 3.0</span><span class="bn-bar-track"><span class="bn-bar bn-c-30" style="width:44.8%"></span><span class="bn-bar-value">55 s</span></span></div>
         </div>
         <div class="bn-group">
           <p class="bn-group-label">Linux desktop, Python package</p>
           <div class="bn-bar-row" title="Linux, 2.4.0 with BirdNET 2.4: 38.6 s"><span class="bn-bar-label">2.4.0 · 2.4</span><span class="bn-bar-track"><span class="bn-bar bn-c-240" style="width:31.8%"></span><span class="bn-bar-value">39 s</span></span></div>
           <div class="bn-bar-row" title="Linux, 3.0.0 with BirdNET 2.4: 10.3 s"><span class="bn-bar-label">3.0.0 · 2.4</span><span class="bn-bar-track"><span class="bn-bar bn-c-24" style="width:8.5%"></span><span class="bn-bar-value">10 s</span></span></div>
           <div class="bn-bar-row" title="Linux, 3.0.0 with BirdNET 3.0: 20.7 s"><span class="bn-bar-label">3.0.0 · 3.0</span><span class="bn-bar-track"><span class="bn-bar bn-c-30" style="width:17%"></span><span class="bn-bar-value">21 s</span></span></div>
         </div>
         <details class="bn-table-view">
           <summary>Show as a table</summary>
           <div class="bn-table-scroll">
           <table class="bn-data">
             <thead><tr><th>Computer</th><th>2.4.0 with BirdNET 2.4</th><th>3.0.0 with BirdNET 2.4</th><th>3.0.0 with BirdNET 3.0</th></tr></thead>
             <tbody>
               <tr><td>Windows laptop (Intel Core Ultra 7 155U), installed application</td><td>103.3 s</td><td>20.7 s</td><td>39.2 s</td></tr>
               <tr><td>Mac laptop (Apple M1), Python package</td><td>45.4 s</td><td>18.8 s</td><td>54.5 s</td></tr>
               <tr><td>Linux desktop (Intel Core i7-12700F), Python package</td><td>38.6 s</td><td>10.3 s</td><td>20.7 s</td></tr>
             </tbody>
           </table>
           </div>
         </details>
       </figure>
     </div>
   </div>

   <div class="bn-band" id="features">
     <div class="bn-band-head">
       <h2>New in version 3.0</h2>
       <p>The changes to the application itself that matter most in everyday work.</p>
     </div>
     <dl class="bn-points">
       <div><dt><a href="usage/gui.html#pausing-and-resuming-a-batch-analysis">Pause and continue</a></dt>
         <dd>A batch analysis can be paused and continued later. After a crash or a power
           cut it continues where it stopped.</dd></div>
       <div><dt>Settings are kept</dt>
         <dd>The program remembers your settings between sessions, and the settings of an
           earlier analysis can be loaded from its parameters file.</dd></div>
       <div><dt>Clear error messages</dt>
         <dd>A message says what happened and what to do. Recordings that could not be
           read are listed by name.</dd></div>
       <div><dt><a href="installation.html#models-and-the-first-start">Use without internet</a></dt>
         <dd>The installers contain BirdNET 3.0, and the Settings tab shows which other
           models are on the computer.</dd></div>
       <div><dt><a href="best-practices/training.html">Training on BirdNET 3.0</a></dt>
         <dd>Custom classifiers can be trained on BirdNET 3.0 or 2.4. The training settings
           are preset for each.</dd></div>
       <div><dt><a href="best-practices/evaluation-tool.html">Evaluation</a></dt>
         <dd>The Evaluation tab compares detections with your annotations and reports
           precision, recall, F1 score, AUROC and average precision.</dd></div>
       <div><dt><a href="installation.html#linux">Linux</a></dt>
         <dd>An AppImage and a Debian package are available next to the installers for
           Windows and macOS.</dd></div>
     </dl>
     <p class="bn-note">All changes are listed in the
       <a href="https://github.com/birdnet-team/BirdNET-Analyzer/releases/tag/v3.0.0">release notes</a>.</p>
   </div>


.. _release-faq:

Questions and answers
---------------------

.. contents::
   :local:
   :depth: 2

Can I update if I have …
^^^^^^^^^^^^^^^^^^^^^^^^

Short answers for common situations. :doc:`upgrading-3-0` and
:ref:`upgrading` explain every change, and :doc:`breaking-changes` has the technical
details.

.. _faq-update-project:

A project that is only partly analyzed
""""""""""""""""""""""""""""""""""""""

Yes, if you either keep analyzing the project with BirdNET 2.4, which version 3.1 still
offers, or analyze all of its recordings again with BirdNET 3.0. Results of the two models
should not be mixed. There is one exception: BirdNET 2.4 scores differently than it did
in 2.4.0 in each of these cases:

* the recordings have a sample rate below 44.1 kHz, such as 24 or 32 kHz;
* you use an audio speed modification;
* you use a minimum bandpass frequency.

Finish such a project with 2.4.0 before you update. See :ref:`upgrade-2-4-scores`. With a
location, the results now also contain the :ref:`non-event classes <faq-non-event-classes>`,
such as *Engine* and *Dog*, which 2.4.0 removed. For a project started with version 3.0.0,
see :ref:`faq-update-3-0-0`.

.. _faq-update-thresholds:

Confidence thresholds chosen with BirdNET 2.4
"""""""""""""""""""""""""""""""""""""""""""""

Yes, but they remain valid for BirdNET 2.4 only. BirdNET 3.0 gives other confidence scores
for the same sound, so choose the thresholds for BirdNET 3.0 anew, for example by reviewing
a sample of the detections of each species as described in
:doc:`best-practices/segment-review`. A confidence score is not the probability that a
detection is correct; `Wood and Kahl (2024) <https://doi.org/10.1007/s10336-024-02144-5>`_
explain how to work with the scores.

.. _faq-update-birds-only:

A project about birds only
""""""""""""""""""""""""""

Yes. BirdNET 3.0 also reports insects, amphibians, mammals and other animals. If you need
birds only, use a :guilabel:`Custom species list`, or remove the other groups from the
results afterwards. See :ref:`upgrade-other-animals`.

.. _faq-update-human-voices:

A project that looks for human voices
"""""""""""""""""""""""""""""""""""""

Yes. BirdNET 3.0 has one class for people, *Human*, where BirdNET 2.4 has *Human vocal*,
*Human whistle* and *Human non-vocal*; look for the new name, or keep analyzing with
BirdNET 2.4, which version 3.1 still offers. See :ref:`upgrade-human-voices`.

.. _faq-update-classifiers:

Custom classifiers
""""""""""""""""""

Yes. Classifiers trained with 2.4.0 or earlier keep working, and the program runs them
with BirdNET 2.4. To use a classifier with BirdNET 3.0, train it again on BirdNET 3.0 and
check its thresholds afterwards. See :ref:`upgrade-classifier-base`.

.. _faq-update-species-lists:

Species lists
"""""""""""""

Yes. Each entry is matched to the species names of the selected model, and the program
reports the species it cannot find. Check the species that were split in two, such as
Herring Gull. See :ref:`upgrade-species-lists`.

.. _faq-update-embeddings:

An embeddings database
""""""""""""""""""""""

Yes. A database made with 2.4.0 is converted the first time you open it, and the previous
file stays next to it as a backup. The database keeps using BirdNET 2.4. See
:ref:`upgrade-embeddings`.

.. _faq-update-scripts:

Scripts or spreadsheets that read the result tables
"""""""""""""""""""""""""""""""""""""""""""""""""""

Yes, after a check. An analysis of a folder now writes one result table instead of one per
recording (one table per recording remains an option), Raven selection tables have an
additional column and another column order, and some command-line options were removed.
:ref:`upgrading` lists what changed, :doc:`breaking-changes` every detail.

.. _faq-update-3-0-0:

Version 3.0.0 installed
"""""""""""""""""""""""

Yes. On Windows the installer replaces version 3.0.0. On a Mac, open the disk image, drag
BirdNET-Analyzer-GUI onto the Applications folder and choose :guilabel:`Replace` when the
Finder asks. On Linux, install the new Debian package the way you installed the old one,
or replace the AppImage file with the new one. Your settings and the models you downloaded
are kept and stay in use.

Some results change. If a project uses a location, either finish it before you update or
analyze all of its recordings again. Analyze MP3 recordings with a low bitrate again.
:doc:`upgrading-3-0` lists each change and what to do.

.. _faq-update-2-4-0:

Version 2.4.0 installed
"""""""""""""""""""""""

Yes. On Windows the installer replaces version 2.4.0 and keeps its BirdNET 2.4 model. On a
Mac, open the disk image, drag BirdNET-Analyzer-GUI onto the Applications folder and choose
:guilabel:`Replace` when the Finder asks; the Mac app contains BirdNET 2.4. Either way,
analyses with BirdNET 2.4 need no download. The exception is the BirdNET 2.4 model for
species by location (46 MB), which is downloaded the first time you use BirdNET 2.4 with a
location. Your interface language and the theme are kept, and the folder dialogs open in
the folders you used last.

For Linux, version 2.4.0 had no package of its own. If you ran it there as a Python package,
either update that installation (see :ref:`faq-update-pip`) or install the AppImage or the
Debian package (see :ref:`installation`), which leaves the Python installation as it is.
The packages do not read the settings of that installation and start with the default ones;
BirdNET 2.4 is downloaded the first time you use it.

.. _faq-update-macos:

A Mac with macOS 14 or older
""""""""""""""""""""""""""""

Not until you update macOS. The Mac app of version 3.0 and later needs macOS 15 or later
and, like version 2.4.0, a Mac with Apple silicon. Until then, keep using version 2.4.0.

.. _faq-update-1x:

A 1.x version installed
"""""""""""""""""""""""

Yes. The Windows installer keeps the interface language, the folders you used last and the
BirdNET 2.4 model of a 1.x installation. Versions 2.0 to 2.4 changed more than this release
does; :ref:`coming-from-1x` lists what else applies to you.

.. _faq-update-pip:

A Python (pip) installation
"""""""""""""""""""""""""""

Yes, with ``pip install --upgrade birdnet_analyzer`` (add the extras you use, such as
``"birdnet_analyzer[gui]"``) on Python 3.11 to 3.14. After an update from version 2.4.0,
the models are downloaded again the first time they are used; the ones 2.4.0 kept inside
the package folder are no longer read.

.. _faq-update-admin:

No administrator rights
"""""""""""""""""""""""

Yes. The Windows installer installs for your own user account and needs no administrator
rights. If an earlier version was installed for all users of the computer, replacing it
asks for an administrator. On Linux the AppImage runs without installation and needs no
administrator rights; installing the Debian package does (``sudo``).

.. _faq-update-offline:

No internet connection
""""""""""""""""""""""

Yes. The installers contain BirdNET 3.0 and its model for species by location, so analyses
with the default model need no connection. Other models are downloaded the first time they
are used: BirdNET 2.4 (77 MB, already part of the Mac app), its model for species by
location (46 MB) and Perch v2 (379 MB), as well as the model a training needs for some
export formats. To bring them to a computer that stays offline, see :ref:`Computers without internet access <install-offline>`.

About versions 3.0 and 3.1
^^^^^^^^^^^^^^^^^^^^^^^^^^

.. _faq-side-by-side:

Can I keep version 2.4.0 installed next to 3.0?
"""""""""""""""""""""""""""""""""""""""""""""""

On Windows, the installer replaces an installation of 2.4.0. Most people do not need
2.4.0 any more, because version 3.0 includes the BirdNET 2.4 model. If you need 2.4.0
itself, for example to finish a project of recordings below 44.1 kHz, postpone the update
on that computer, or install 2.4.0 as a Python package in an environment of its own
(``pip install birdnet_analyzer==2.4.0``). The installers of earlier versions stay
available on the `releases page <https://github.com/birdnet-team/BirdNET-Analyzer/releases>`_,
and their documentation through the version selector at the top of this page.

On a Mac both versions can stay. When you drag the new app onto the Applications folder
and the Finder asks, choose :guilabel:`Keep Both`: the new app is then named
"BirdNET-Analyzer-GUI 2". The two versions share the interface language, the theme and the
folders you used last, and each uses its own models.

On Linux, where 2.4.0 exists as a Python package only, it can stay next to the AppImage or
the Debian package of 3.0: these do not touch a Python environment, and the two versions
share neither settings nor models. Inside an activated Python environment,
``birdnet-analyze`` remains the command of that environment, also when the Debian package
is installed.

.. _faq-requirements:

What computer do I need?
""""""""""""""""""""""""

* **Windows:** Windows 10 or 11, 64-bit.
* **macOS:** a Mac with Apple silicon (M1 or newer) and macOS 15 or later.
* **Linux:** a 64-bit x86 system with glibc 2.35 or newer, such as Ubuntu 22.04, Debian 12
  or Fedora 36 and later.
* **Python package:** Python 3.11 to 3.14.

BirdNET 3.0 needs more memory and computing time than BirdNET 2.4. The program chooses how
many analyses run side by side from the memory and the processor cores of your computer, so
a computer with less memory takes longer.

.. _faq-other-birdnet-tools:

Does the update change BirdNET-Pi, BirdNET-Go or the BirdNET app?
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

No. They are separate projects with their own releases. This page is about
BirdNET-Analyzer, the program for analyzing recordings on a computer; the :doc:`showroom`
links to the others.

.. _faq-privacy:

Are my recordings sent anywhere?
""""""""""""""""""""""""""""""""

No. The analysis runs on your computer, and recordings and results stay there. The program
connects to the internet to download models, to show the OpenStreetMap map of the location
settings and, when the GUI starts, to check whether a newer version exists. It switches off
the usage statistics that some of the libraries it uses would otherwise send.

.. _faq-free:

Is BirdNET-Analyzer free to use?
""""""""""""""""""""""""""""""""

Yes. The program is open source under the MIT License. The BirdNET 3.0 models are licensed
under the Apache License 2.0 with an acceptable use policy; BirdNET 2.4 and older models
under CC BY-NC-SA 4.0, which allows research and education. See :ref:`license`.

.. _faq-cite:

How do I cite it, and what belongs in a methods section?
""""""""""""""""""""""""""""""""""""""""""""""""""""""""

Cite the BirdNET paper given under :ref:`citing`. In the methods, state the version of the
program and the model, which are two different numbers, for example "BirdNET-Analyzer 3.0.0
with the BirdNET 3.0 model", and the settings that differ from the defaults, such as the
minimum confidence, the overlap and the species list.

.. _faq-help:

Where can I get help?
"""""""""""""""""""""

Ask questions in the `discussions
<https://github.com/birdnet-team/BirdNET-Analyzer/discussions>`_ or on `Reddit
<https://www.reddit.com/r/BirdNET_Analyzer/>`_, and report problems as described under
:doc:`report-a-problem`. For large projects, write to ccb-birdnet@cornell.edu. The
:doc:`faq` answers more general questions about BirdNET.
