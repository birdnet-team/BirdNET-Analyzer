Species lists
=============

By default an analysis reports every species and sound the model knows. There are two ways
to limit it to the species you expect, and an analysis uses one of them, not both:

* a **species list**: a text file that names the species, see `Writing your own list`_;
* a **location**: the model for species by location works out which species to expect at a
  latitude and longitude, see `Species expected at a location`_.

In the GUI you choose between them under :guilabel:`Species selection`; on the command line
with ``--slist`` or with ``--lat`` and ``--lon``.

Writing your own list
---------------------

A species list is a text file with one species per line. An entry can be the label of the
model, which consists of ``scientific name_common name``, the scientific name alone, or
the common name alone::

   Turdus merula_Common Blackbird
   Parus major
   Eurasian Blue Tit

The analysis matches each entry to the labels of the model it uses: by the exact label, then by the scientific name, then by the common name in the language of the analysis or in English.
A list therefore keeps working where a model names a species differently, unless both the scientific and the common name differ; for BirdNET 2.4 and BirdNET 3.0, the table of names below marks these species.
Perch labels are scientific names only, so with Perch an entry matches by its scientific name alone, and a species that Perch names differently is not found.
An entry that matches no label of the model is skipped with a warning, and with ``--strict`` the analysis stops instead; if no entry matches, the analysis stops in any case.
:doc:`../breaking-changes` explains which names changed with BirdNET 3.0 and what happens to an entry for a species that was split.

.. _split-species:

Some species were split after a model was trained, and the model's class for the species they were split from stands for them as well.
An entry with the scientific name of such a species matches that class, and the results name the class: *Cistothorus paludicola*, the Western Marsh Wren, matches BirdNET 3.0's *Cistothorus palustris*, the Eastern Marsh Wren.
The analysis knows 33 such species for 24 classes of BirdNET 3.0, with every model, and 11 more with BirdNET 2.4 and Perch, which BirdNET 3.0 has classes of their own for, such as *Setophaga aestiva*, the American Yellow Warbler.
It does not match other splits.

Save the list as plain text in UTF-8, as Notepad and other text editors do. A list saved
from Excel does not work reliably: *CSV UTF-8* puts an invisible mark in front of the first
line, and an entry there that is a scientific or a common name alone is then not
recognized; *Unicode Text* cannot be read at all. Copy the names from Excel into a text
editor instead.

To use the list in the GUI, choose :guilabel:`Custom species list` under :guilabel:`Species
selection` and click :guilabel:`Select species list`.

On the command line, :ref:`birdnet_analyzer.species <cli-species>` without a location writes
every label of BirdNET 3.0, 11,725 of them, to a file:

.. code-block:: bash

   birdnet-species all_labels.txt

.. _species-names-2-4-3-0:

Names in BirdNET 2.4 and BirdNET 3.0
------------------------------------

BirdNET 3.0 follows an updated taxonomy, so many species have other names than in BirdNET
2.4. :download:`BirdNET_2.4_to_3.0_names.csv <../species-lists/BirdNET_2.4_to_3.0_names.csv>`
lists the 6,522 classes of BirdNET 2.4, each with the class of BirdNET 3.0 that carries its
name on. To bring older results to the new names, join them to the table by the scientific
name. The column ``Change`` says how the names differ:

``same`` (5,128 classes)
    Both names are unchanged.

``common name changed`` (1,075)
    For example *Rock Pigeon* became *Rock Dove*. 160 of them differ only in the spelling
    *Grey* for *Gray*.

``scientific name changed`` (207)
    For example *Accipiter cooperii* became *Astur cooperii*.

``both names changed`` (65)
    For example *Corvus monedula*, the *Eurasian Jackdaw*, became *Coloeus monedula*, the
    *Western Jackdaw*. A species list with the old names does not find these.

``not matched`` (47)
    BirdNET 3.0 has no class with this scientific name, eBird species code or common name.
    The species was merged with another one, split into species with new names, or is not
    part of BirdNET 3.0. Look these up by hand. Five of them are not species: for *Human
    vocal*, *Human non-vocal* and *Human whistle*, BirdNET 3.0 has the one class *Human*;
    for *Noise* and *Environmental* it has none.

The table was made by comparing the labels of the two models: by the scientific name, then
by the common name, then by the eBird species code; two classes for sounds were matched by
hand. It follows names, not species limits, and was not checked species by species. Read a
row as "this name is now that name", and check it where a species may have been split or
merged:

* **Split.** The row leads to the part that kept the name or the code, and the other parts
  are classes of BirdNET 3.0 without a row. *Herring Gull* leads to *European Herring
  Gull*, and BirdNET 3.0 also has *American Herring Gull*; *Northern Goshawk* leads to
  *American Goshawk*, and BirdNET 3.0 also has *Eurasian Goshawk*.
* **Merged.** BirdNET 2.4 has *Common*, *Lesser* and *Hoary Redpoll*, BirdNET 3.0 has
  *Redpoll*: the first is listed with a changed common name, the other two as not matched.

.. _species-by-location:

Species expected at a location
------------------------------

Instead of writing a list, you can let the model for species by location choose the
species:

* In the analysis tabs, :guilabel:`Species by location` under :guilabel:`Species selection`
  filters the results by location without a file. It is not offered with Perch v2; use a
  list from the :guilabel:`Species` tab there.
* The :guilabel:`Species` tab saves such a list as a text file with one species per line,
  which you can check, edit and then use as :guilabel:`Custom species list`. On the command
  line, :ref:`birdnet_analyzer.species <cli-species>` does the same.

Both ask for the :guilabel:`Latitude` and :guilabel:`Longitude` of the recording site and for
the time of the year:

* :guilabel:`Year-round` gives the species of the whole year.
* A :guilabel:`Week` gives the species of that week. Weeks are counted four to a month, from
  1 to 48, so they are not calendar weeks: the third week of May is week 19.
* The :guilabel:`Location filter threshold` sets how likely a species has to be at this
  place and time to be included. A lower value gives a longer list. The default is 0.03.

One analysis uses one week or the whole year. For recordings that span several weeks,
use :guilabel:`Year-round`, or analyze the periods separately.

Such a list comes from the BirdNET location model 4.0, which also predicts species
the acoustic models do not have. A saved list used as :guilabel:`Custom species list`
skips those with a warning, :guilabel:`Species by location` without one. A species that
was :ref:`split from one <split-species>` the acoustic model has a class for counts for
that class: where the location model expects the Western Marsh Wren, BirdNET 3.0 keeps
its Eastern Marsh Wren. :doc:`../models` names the model. Its scores follow how often a
species is reported at a place: a common species scores near 1, a rare visitor near 0.
The default threshold of 0.03 keeps rare visitors as well. The model's authors recommend
0.1 for a list of the species to expect, the score of a species reported on about 0.3 %
of eBird checklists. BirdNET-Analyzer 3.0.0 used the location model 3.0.4, whose lists
are longer at most places, so filter the recordings of one project with one version.

:guilabel:`Species by location` also keeps the classes for sounds that have no range: the
:ref:`non-event classes <faq-non-event-classes>` of BirdNET 3.0 and 2.4, such as *Motor
vehicle* and *Siren*, and with ``--lat`` and ``--lon`` the 198 sound classes of Perch. A
saved list names species only, so as :guilabel:`Custom species list` it leaves these
classes out: use one to analyze only the species of a location. With BirdNET 2.4, whose
location filter uses a location model of its own, remove the rows of these classes from
the results instead.

The location model 4.0 has no label for 54 species of BirdNET 3.0, most of them insects
and amphibians, and for 836 species of Perch. Neither way of filtering by location keeps
them; a list of your own that names them does.

With BirdNET 2.4 and with custom classifiers trained on it, a location
filter uses the location model of BirdNET 2.4, which the next section describes.

The location model of BirdNET 2.4
---------------------------------

The BirdNET Species Range Model V2.4 - V2 uses eBird checklist frequency data to estimate the range of bird species and the probability of their occurrence given latitude, longitude, and week of the year. eBird relies on citizen scientists to collect bird species observations around the world. Due to biases in these data, some regions such as North and South America, Europe, India, and Australia are well represented in the data, while large parts of Africa or Asia are underrepresented.

In cases where eBird does not have enough observations (i.e., checklists), the data "only" contain binary filter data of likely species that could occur in a given location. Therefore, the training data for our biodiversity model is a mixture of actual observations and filter data curated by experts. We included all locations for which at least 10 checklists are available for each week of the year, and randomly added other locations with a 3% probability.

**Limitations**

- **Data Coverage**: The model works well in regions with good eBird data coverage, such as North and South America, Europe, India, and Australia. In other regions, the lack of eBird observations means the resulting species lists may not reflect actual probabilities of occurrence.
- **Binary Filter Data**: In areas with insufficient eBird data, the model relies on binary filter data, which may not be as accurate as actual observations.
- **Seasonal Variations**: The model accounts for seasonal variations in bird presence, but the accuracy depends on the availability of data for each week of the year.

If you know which species to expect in your area, a list of your own can therefore be the better choice.

**Example of Training Data**

Here is an example of what the training data for a given location (Chemnitz) looks like:

.. code:: python

    'gretit1': [72, 90, 98, 93, 96, 88, 95, 94, 99, 99, 93, 92, 90, 96, 85, 97, 89, 78, 67, 68, 48, 39, 35, 40, 49, 49, 49, 51, 48, 55, 55, 73, 60, 64, 62, 63, 72, 72, 72, 67, 66, 80, 63, 74, 67, 76, 88, 70],
    'carcro1': [62, 81, 83, 82, 85, 75, 90, 75, 83, 80, 76, 80, 84, 90, 72, 73, 83, 67, 70, 75, 54, 48, 42, 55, 51, 53, 55, 49, 55, 53, 55, 62, 57, 55, 66, 69, 63, 65, 69, 63, 59, 74, 61, 63, 76, 79, 69, 60],
    'eurbla': [55, 80, 84, 92, 71, 70, 72, 84, 85, 86, 82, 95, 88, 92, 86, 91, 90, 75, 87, 81, 84, 72, 69, 62, 67, 70, 57, 66, 55, 56, 49, 32, 36, 37, 41, 49, 55, 62, 57, 58, 41, 37, 58, 67, 69, 64, 69, 49],
    'blutit': [67, 83, 92, 93, 96, 83, 87, 93, 96, 90, 82, 80, 84, 88, 58, 79, 74, 52, 46, 36, 34, 29, 25, 26, 39, 43, 36, 43, 47, 42, 49, 48, 49, 51, 45, 52, 61, 64, 55, 55, 65, 72, 62, 71, 66, 67, 69, 64],
    'grswoo': [61, 84, 80, 80, 90, 83, 85, 77, 76, 82, 72, 77, 77, 78, 64, 76, 81, 69, 73, 75, 66, 44, 46, 41, 47, 41, 38, 44, 42, 42, 52, 68, 37, 35, 38, 43, 44, 41, 43, 41, 49, 61, 41, 49, 48, 47, 67, 47],
    'cowpig1': [9, 10, 3, 3, 16, 16, 30, 54, 65, 61, 69, 76, 83, 81, 80, 86, 80, 71, 68, 78, 68, 69, 79, 68, 76, 69, 69, 79, 70, 70, 68, 73, 64, 63, 58, 54, 53, 49, 53, 56, 44, 21, 33, 38, 45, 43, 5, 11],
    'eurnut2': [43, 76, 88, 82, 79, 78, 91, 84, 92, 86, 76, 77, 75, 85, 69, 75, 60, 34, 47, 58, 34, 24, 33, 33, 31, 23, 28, 25, 23, 21, 23, 52, 26, 26, 31, 28, 25, 29, 32, 23, 47, 46, 24, 31, 30, 36, 61, 53],
    'comcha': [26, 33, 30, 33, 34, 34, 39, 48, 70, 75, 80, 83, 80, 90, 76, 85, 80, 74, 77, 74, 59, 52, 51, 40, 34, 44, 33, 31, 22, 15, 17, 21, 17, 18, 26, 34, 44, 48, 53, 49, 31, 27, 33, 39, 44, 39, 30, 28]

**Example of Model Predictions**

If we query the trained model for the same location as above, we get these values for great tits:

.. code:: python

    'gretit': [99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 98, 98, 98, 98, 98, 97, 97, 97, 97, 97, 97, 98, 98, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99]

Overall, the model works well in regions with good data coverage. In other regions, the lack of eBird observations means the resulting species lists may not reflect actual probabilities of occurrence. Nevertheless, these lists can be used to filter for species that may or may not occur in these locations.

See this post in the discussion forum for more details: `Species range model details <https://github.com/birdnet-team/BirdNET-Analyzer/discussions/234>`_
