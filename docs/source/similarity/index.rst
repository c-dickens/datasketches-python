..
   Licensed to the Apache Software Foundation (ASF) under one
   or more contributor license agreements.  See the NOTICE file
   distributed with this work for additional information
   regarding copyright ownership.  The ASF licenses this file
   to you under the Apache License, Version 2.0 (the
   "License"); you may not use this file except in compliance
   with the License.  You may obtain a copy of the License at

     http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing,
   software distributed under the License is distributed on an
   "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
   KIND, either express or implied.  See the License for the
   specific language governing permissions and limitations
   under the License.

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
