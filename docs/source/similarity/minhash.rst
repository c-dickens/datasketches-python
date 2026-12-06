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

MinHash Sketch
--------------

.. currentmodule:: datasketches

A MinHash sketch keeps k slots. Slot i of every sketch uses the same hash function, so the
fraction of equal slots of two sketches estimates the Jaccard similarity of their sets.
The aligned slots also let the LSH index find candidate pairs by banding: it splits the
signature into bands and puts each band in a hash table.

The theta sketch also estimates the Jaccard similarity of two sets (see
:class:`theta_jaccard_similarity`), but its retained values do not align by position,
so banding does not apply to it.

.. autoclass:: minhash_sketch
    :members:
    :undoc-members:
    :exclude-members: deserialize, suggest_num_hashes

    .. rubric:: Static Methods:

    .. automethod:: deserialize
    .. automethod:: suggest_num_hashes

    .. rubric:: Non-static Methods:

    .. automethod:: __init__


.. autoclass:: minhash_lsh_index
    :members:
    :undoc-members:
    :exclude-members: band_keys, get_candidate_probability, suggest_num_bands

    .. rubric:: Static Methods:

    .. automethod:: band_keys
    .. automethod:: get_candidate_probability
    .. automethod:: suggest_num_bands

    .. rubric:: Non-static Methods:

    .. automethod:: __init__
