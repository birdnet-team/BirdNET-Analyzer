Segment collection modes
========================

This page describes the different segment collection modes available for the segment-extraction feature in the BirdNET-Analyzer.
In general the segments feature collects all detections from the provided result files according to the specified confidence range, which for a species with a :ref:`minimum confidence of its own <segment-review-species-min-conf>` starts at that minimum.
Then segments are selected for each species up to the specified maximum number segments.
If there are more detections than the maximum for a species, the segment collection mode gives you control over which segments are selected.
The goal of this is to get a more representative set of segments to use in the review feature or to get only high confidence segments to use as training data.

Random
----------------

This mode will select segments randomly from the detections that are within the specified confidence range.
Therefore it will mirror the distribution of the confidence values in the detections.

Confidence
----------------

This mode will select segments based on confidence values, starting with the highest confidence scores.

Balanced
----------------

This mode will select segments equally distributed across the confidence range of each species.
In more detail, we divide that confidence range into a specified number of bins (10 by default) and sort the detections into them.
Then the total number of segments is divided by the number of bins to get the maximum number of segments per bin.
Finally for each bin we randomly select up to the maximum number of segments.
Due to rounding and the distribution of confidence values, the total number of segments might be less than the specified maximum even if there are more segments available.
A maximum below the number of bins would leave every bin empty, so it is refused.
A percentage of detections can't be used in this mode.
