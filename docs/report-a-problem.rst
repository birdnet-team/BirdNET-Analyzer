Report a problem
================

Tell us when BirdNET-Analyzer does not start, stops with an error, or gives a result you
did not expect. Questions about settings, workflows and results are better placed in the
`discussions <https://github.com/birdnet-team/BirdNET-Analyzer/discussions>`_ or on
`Reddit <https://www.reddit.com/r/BirdNET_Analyzer/>`_, where other users answer as well.

On GitHub
---------

Problems are collected on GitHub, where BirdNET-Analyzer is developed. You need a GitHub
account, which is free.

1. In the application, press :guilabel:`Report a problem` in the **Settings** tab, above
   the error log. It opens the report form in your browser with the version and your
   system filled in. Without the application, open the `problem report form
   <https://github.com/birdnet-team/BirdNET-Analyzer/issues/new?template=bug_report.yml>`_.
   Sign in when GitHub asks for it.
2. Fill in what you know. A short report is better than none.
3. Submit the form. With the default settings of an account, GitHub sends you an email when
   someone answers.

For a new feature, or something that should work differently, use the `suggestion form
<https://github.com/birdnet-team/BirdNET-Analyzer/issues/new?template=feature_request.yml>`_.

By email
--------

If you do not use GitHub, write to `ccb-birdnet@cornell.edu
<mailto:ccb-birdnet@cornell.edu>`_ with the information listed below.

What to include
---------------

- What you did, what you expected, and what happened instead. For the application, name
  the tab and the button; for the command line, copy the whole command.
- The version of BirdNET-Analyzer. The application shows it at the bottom left of its
  window; with pip, ``pip show birdnet_analyzer`` prints it.
- Your operating system, and how you installed BirdNET-Analyzer. The **Settings** tab of
  the application shows both, with the version, in one line that you can copy.
- The error log. In the application, the **Settings** tab shows it at the bottom and can
  copy it. The files behind it are described under :ref:`log-files`.
- For an analysis, the file ``birdnet.analyze-params.csv`` from the output folder, which
  holds the settings of the run.
- If the problem depends on a recording, a short one that shows it.

Reports on GitHub can be read by everyone. Log files and screenshots can show folder
names from your computer, and these often contain your user name; remove what you do not
want to share.
