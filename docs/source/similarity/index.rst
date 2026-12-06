Similarity Sketches
===================

.. currentmodule:: datasketches

Similarity sketches estimate how similar two sets are, and find similar sets in a large collection
without a comparison of every pair.

  * :class:`minhash_sketch`: MinHash sketch, a fixed-length signature of a set that estimates the
    `Jaccard similarity <https://en.wikipedia.org/wiki/Jaccard_index>`_ of two sets.
  * :class:`minhash_lsh_index`: an index that finds near-duplicate sets from their MinHash sketches
    with locality-sensitive hashing (LSH) banding.

.. toctree::
  :maxdepth: 1

  minhash
