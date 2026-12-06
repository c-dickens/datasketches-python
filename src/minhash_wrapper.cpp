/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

#include "minhash_sketch.hpp"
#include "minhash_lsh.hpp"
#include "common_defs.hpp"

namespace nb = nanobind;

namespace {

using datasketches::minhash_sketch;

// One function, not nanobind overloads: nanobind tries each overload again with
// implicit conversion, so an int outside [-2^63, 2^64) would reach update(double).
// The order of the checks matters: bool is a subclass of int.
void update_item(minhash_sketch& sk, nb::handle datum) {
  if (nb::isinstance<nb::int_>(datum)) {
    int overflow = 0;
    const long long value = PyLong_AsLongLongAndOverflow(datum.ptr(), &overflow);
    if (overflow == 0) {
      if (value == -1 && PyErr_Occurred()) throw nb::python_error();
      sk.update(static_cast<int64_t>(value));
      return;
    }
    if (overflow > 0) {
      const unsigned long long uvalue = PyLong_AsUnsignedLongLong(datum.ptr());
      if (!PyErr_Occurred()) {
        sk.update(static_cast<uint64_t>(uvalue));
        return;
      }
      PyErr_Clear();
    }
    throw std::overflow_error("int item must be in [-2**63, 2**64)");
  }
  if (nb::isinstance<nb::float_>(datum)) {
    sk.update(nb::cast<double>(datum));
    return;
  }
  if (nb::isinstance<nb::str>(datum)) {
    std::string_view utf8;
    if (!nb::try_cast<std::string_view>(datum, utf8)) {
      throw std::invalid_argument("str item cannot be encoded as UTF-8");
    }
    sk.update(std::string(utf8));
    return;
  }
  if (nb::isinstance<nb::bytes>(datum)) {
    const nb::bytes data = nb::borrow<nb::bytes>(datum);
    sk.update(static_cast<const void*>(data.c_str()), data.size());
    return;
  }
  throw nb::type_error("item must be int, float, str or bytes");
}

template<typename T>
std::vector<uint64_t> to_list(const T& values) {
  return std::vector<uint64_t>(values.begin(), values.end());
}

} // namespace

void init_minhash(nb::module_ &m) {
  using namespace datasketches;

  nb::class_<minhash_sketch>(m, "minhash_sketch",
      "MinHash sketch: a fixed-length signature of a set that supports estimating the Jaccard similarity "
      "between sets and locality-sensitive hashing (LSH) banding.\n\n"
      "The sketch has k slots. Each update hashes the item once with XXH64 and expands that hash into "
      "one value per slot with SplitMix64. Each slot keeps the minimum of (value >> 1). Two sketches with "
      "the same k and seed are aligned slot by slot, and the fraction of equal slots estimates the Jaccard "
      "similarity of the two sets. Unlike most sketches in this library, k may be any value >= 1.")
    .def("__init__",
        [](minhash_sketch* sk, uint16_t k, uint64_t seed) {
          new (sk) minhash_sketch(minhash_sketch::builder().set_k(k).set_seed(seed).build());
        },
        nb::arg("k")=minhash_constants::DEFAULT_K, nb::arg("seed")=DEFAULT_SEED,
        "Creates a minhash_sketch with the given parameters\n\n"
        ":param k: number of hash slots, from 1 to 65535. Any value in that range is valid, not only a power of 2. Default 256.\n"
        ":type k: int, optional\n"
        ":param seed: the seed to use when hashing items. Sketches must have the same seed to be compared or merged.\n"
        ":type seed: int, optional\n"
        ":raises ValueError: if k is 0\n"
        ":raises TypeError: if k is not an int in [0, 65535], or seed is not an int in [0, 2**64)\n"
    )
    .def("__str__", [](const minhash_sketch& sk) { return std::string(sk.to_string()); },
         "Produces a string summary of the sketch")
    .def("update", &update_item, nb::arg("datum"),
         "Updates the sketch with the given item\n\n"
         "The item type decides how the item becomes bytes (minhash/SPEC.md, \"Items become bytes\"):\n\n"
         "* int in [-2**63, 2**63): the signed 64-bit integer.\n"
         "* int in [2**63, 2**64): the unsigned 64-bit integer with the same 64 bits, so 2**63 and -2**63 are the same item.\n"
         "* float: the double. update(1.0) and update(1) are different items, and update(0.0) and update(0) are the same item.\n"
         "* str: its UTF-8 bytes. An empty string is ignored.\n"
         "* bytes: the bytes as given.\n\n"
         "bool is an int, so update(True) is the item int64 1.\n\n"
         ":param datum: the item\n"
         ":type datum: int or float or str or bytes\n"
         ":raises TypeError: if the item has any other type\n"
         ":raises OverflowError: if an int item is outside [-2**63, 2**64)\n"
         ":raises ValueError: if a str item cannot be encoded as UTF-8 (for example, a lone surrogate)\n")
    .def("merge", &minhash_sketch::merge, nb::arg("other"),
         "Merges the given sketch into this one (elementwise minimum of the signatures). "
         "The result is exactly the sketch that the union of the two input streams gives.\n\n"
         ":param other: the sketch to merge into this one\n:type other: minhash_sketch\n"
         ":raises ValueError: if k or seed do not match\n")
    .def("jaccard", &minhash_sketch::jaccard, nb::arg("other"),
         "Estimates the Jaccard similarity of the sets of this sketch and the given sketch "
         "(the fraction of equal signature slots). If both sketches are empty the estimate is 1. "
         "If exactly one is empty the estimate is 0.\n\n"
         ":param other: the sketch to compare this one with\n:type other: minhash_sketch\n"
         ":returns: estimated Jaccard similarity in [0, 1]\n:rtype: float\n"
         ":raises ValueError: if k or seed do not match\n")
    .def("jaccard_bounds",
        [](const minhash_sketch& sk, const minhash_sketch& other, uint8_t num_std_devs) {
          const auto bounds = sk.jaccard_bounds(other, num_std_devs);
          return std::vector<double>(bounds.begin(), bounds.end());
        },
        nb::arg("other"), nb::arg("num_std_devs")=2,
        "Returns [lower bound, estimate, upper bound] of the Jaccard similarity of the sets of this sketch "
        "and the given sketch, with approximate Clopper-Pearson confidence bounds on the proportion of "
        "equal slots. All k slot values of an item come from one 64-bit hash, so the coverage of these "
        "bounds is approximate, not exact. If both sketches are empty the result is [1, 1, 1]. "
        "If exactly one is empty the result is [0, 0, 0].\n\n"
        ":param other: the sketch to compare this one with\n:type other: minhash_sketch\n"
        ":param num_std_devs: number of standard deviations of the confidence interval: 1, 2 or 3. Default 2.\n"
        ":type num_std_devs: int, optional\n"
        ":returns: [lower bound, estimate, upper bound]\n:rtype: list[float]\n"
        ":raises ValueError: if num_std_devs is not 1, 2 or 3, or if k or seed do not match\n"
        ":raises TypeError: if num_std_devs is not an int in [0, 255]\n")
    .def_static("suggest_num_hashes", &minhash_sketch::suggest_num_hashes, nb::arg("target_std_dev"),
         "Suggests the number of slots k for a target standard deviation of the Jaccard estimate: "
         "ceil(0.25 / target_std_dev**2). This is the smallest k for which sqrt(J (1 - J) / k) <= target_std_dev "
         "at the worst case J = 0.5.\n\n"
         ":param target_std_dev: target standard deviation, in (0, 0.5]\n:type target_std_dev: float\n"
         ":returns: the suggested k\n:rtype: int\n"
         ":raises ValueError: if target_std_dev is outside (0, 0.5] or NaN, or if the result is more than 65535\n")
    .def("get_serialized_size_bytes", &minhash_sketch::get_serialized_size_bytes,
         "Returns the size of the serialized sketch in bytes: 8 if the sketch is empty, and 8 + 8k otherwise")
    .def("serialize",
        [](const minhash_sketch& sk) {
          const auto bytes = sk.serialize();
          return nb::bytes(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        },
        "Serializes the sketch into a bytes object, in format version 1 (minhash/SPEC.md)")
    .def_static("deserialize",
        [](const nb::bytes& bytes, uint64_t seed) {
          return minhash_sketch::deserialize(bytes.c_str(), bytes.size(), seed);
        },
        nb::arg("bytes"), nb::arg("seed")=DEFAULT_SEED,
        "Reads a bytes object and returns the corresponding minhash_sketch. Bytes after the end of the sketch "
        "are ignored. An empty sketch gets k slots at the empty marker, so it can be merged.\n\n"
        ":param bytes: the serialized sketch\n:type bytes: bytes\n"
        ":param seed: the seed that was used to create the sketch\n:type seed: int, optional\n"
        ":returns: the sketch\n:rtype: minhash_sketch\n"
        ":raises ValueError: if the bytes are too short, a field of the preamble is invalid, the seed hash "
        "does not match the seed, or a slot value is greater than 2**63 - 1\n")
    .def("get_num_hashes", &minhash_sketch::get_num_hashes, "Returns the number of hash slots k")
    .def("get_seed", &minhash_sketch::get_seed, "Returns the hash seed")
    .def("get_seed_hash", &minhash_sketch::get_seed_hash,
         "Returns the seed hash (16-bit hash of the seed, used for serialization compatibility checks)")
    .def("is_empty", &minhash_sketch::is_empty, "Returns True if the sketch has never been updated, otherwise False")
    .def("get_signature", [](const minhash_sketch& sk) { return to_list(sk.get_signature()); },
         "Returns the signature: the k slot values, as a list of int. Every slot is the empty marker, "
         "2**63 - 1, until the first update.")
  ;

  nb::class_<minhash_lsh_index>(m, "minhash_lsh_index",
      "Locality-sensitive hashing index over MinHash signatures (the classic banding scheme).\n\n"
      "The k signature slots are split into num_bands bands of r = k / num_bands consecutive slots "
      "(num_bands must divide k). Each band is hashed to one 64-bit band key. Two documents are a candidate "
      "pair if any band gives the same key, which happens with probability 1 - (1 - J**r)**b for true "
      "Jaccard similarity J. Candidate pairs are verified against the estimated Jaccard threshold before "
      "they are reported, so chance band collisions between dissimilar documents are removed.\n\n"
      "This index is a single-machine convenience. For distributed pipelines, band_keys() is the primitive: "
      "emit (band index, band key) pairs and group by key.")
    .def(nb::init<uint16_t, double>(), nb::arg("num_bands"), nb::arg("jaccard_threshold"),
         "Creates an empty index\n\n"
         ":param num_bands: number of bands, at least 1. It must divide the k of the added sketches.\n"
         ":type num_bands: int\n"
         ":param jaccard_threshold: verification threshold in (0, 1]. Candidate pairs with an estimated "
         "Jaccard similarity below this value are not reported as duplicates.\n"
         ":type jaccard_threshold: float\n"
         ":raises ValueError: if num_bands is 0 or jaccard_threshold is outside (0, 1]\n"
         ":raises TypeError: if num_bands is not an int in [0, 65535]\n")
    .def("add", &minhash_lsh_index::add, nb::arg("id"), nb::arg("sketch"),
         "Adds a document's sketch to the index with the given id. The first add fixes the expected k and "
         "seed, and later adds must match. If add() raises, the index does not change, so the same id can be "
         "added again.\n\n"
         ":param id: unique document identifier, an int in [0, 2**64)\n:type id: int\n"
         ":param sketch: the document's sketch (the index stores a copy for verification)\n"
         ":type sketch: minhash_sketch\n"
         ":raises ValueError: if the id is already present, the sketch is empty, num_bands does not divide k, "
         "or k or seed do not match earlier adds\n"
         ":raises TypeError: if id is not an int in [0, 2**64)\n")
    .def("query_candidates",
        [](const minhash_lsh_index& index, const minhash_sketch& sketch) {
          return to_list(index.query_candidates(sketch));
        },
        nb::arg("sketch"),
        "Returns the ids of indexed documents that share at least one band key with the given sketch "
        "(candidate pairs, not verified against the threshold).\n\n"
        ":param sketch: the query sketch\n:type sketch: minhash_sketch\n"
        ":returns: sorted ids without repeats (empty if nothing matches)\n:rtype: list[int]\n"
        ":raises ValueError: if the sketch is empty, num_bands does not divide k, or k or seed do not match "
        "the indexed sketches\n")
    .def("query_duplicates",
        [](const minhash_lsh_index& index, const minhash_sketch& sketch) {
          return to_list(index.query_duplicates(sketch));
        },
        nb::arg("sketch"),
        "Returns the ids of indexed documents whose estimated Jaccard similarity with the given sketch is at "
        "least the threshold of the index (verified pairs). An id is kept if "
        "sketch.jaccard(stored sketch) >= threshold, the same rule as in get_duplicate_clusters().\n\n"
        "Only the candidates of query_candidates() are verified, so a true near-copy that the banding did not "
        "make a candidate is missed. A document with true Jaccard similarity J is a candidate with probability "
        "1 - (1 - J**r)**b, for r rows per band and b bands. The estimate is a random value, so an id near the "
        "threshold can be in or out of the result. A sketch that is in the index gives back its own id.\n\n"
        ":param sketch: the query sketch\n:type sketch: minhash_sketch\n"
        ":returns: sorted ids without repeats (empty if nothing verifies)\n:rtype: list[int]\n"
        ":raises ValueError: if the sketch is empty, num_bands does not divide k, or k or seed do not match "
        "the indexed sketches\n")
    .def("get_duplicate_clusters",
        [](const minhash_lsh_index& index) {
          const auto clusters = index.get_duplicate_clusters();
          std::vector<std::vector<uint64_t>> result;
          result.reserve(clusters.size());
          for (const auto& cluster : clusters) result.push_back(to_list(cluster));
          return result;
        },
        "Groups the indexed documents into clusters. Candidate pairs whose estimated Jaccard similarity is at "
        "least the threshold are linked, and the clusters are the connected components of those links "
        "(transitive closures, not cliques: two members of the same cluster may be linked only through "
        "other members).\n\n"
        ":returns: clusters of at least 2 ids. Each cluster is sorted, and the clusters are ordered by their "
        "smallest id.\n:rtype: list[list[int]]\n")
    .def("get_num_documents", &minhash_lsh_index::get_num_documents,
         "Returns the number of documents in the index")
    .def_static("band_keys",
        [](const minhash_sketch& sketch, uint16_t num_bands) {
          return to_list(minhash_lsh_index::band_keys(sketch, num_bands));
        },
        nb::arg("sketch"), nb::arg("num_bands"),
        "Computes one 64-bit band key for each band of the given sketch. Band j covers signature slots "
        "[j * r, (j + 1) * r) with r = k / num_bands. Key j is XXH64 of the band's slot values as 8-byte "
        "little-endian words, with seed = sketch seed + j (unsigned 64-bit, wraps). See minhash/SPEC.md, "
        "\"Band keys\".\n\n"
        ":param sketch: the sketch to compute band keys of\n:type sketch: minhash_sketch\n"
        ":param num_bands: number of bands\n:type num_bands: int\n"
        ":returns: one key for each band, in band order\n:rtype: list[int]\n"
        ":raises ValueError: if num_bands is 0, exceeds k or does not divide k, or if the sketch is empty\n"
        ":raises TypeError: if num_bands is not an int in [0, 65535]\n")
    .def_static("get_candidate_probability", &minhash_lsh_index::get_candidate_probability,
        nb::arg("jaccard"), nb::arg("num_hashes"), nb::arg("num_bands"),
        "Returns the probability that a document with true Jaccard similarity J to the query is a candidate: "
        "1 - (1 - J**r)**b, with b = num_bands and r = num_hashes / num_bands.\n\n"
        ":param jaccard: true Jaccard similarity J, in [0, 1]\n:type jaccard: float\n"
        ":param num_hashes: number of slots k, at least 1\n:type num_hashes: int\n"
        ":param num_bands: number of bands b: at least 1, not more than k, and divides k\n:type num_bands: int\n"
        ":returns: the candidate probability, in [0, 1]\n:rtype: float\n"
        ":raises ValueError: if jaccard is outside [0, 1] or NaN, num_hashes is 0, or num_bands is 0, "
        "exceeds k or does not divide k\n"
        ":raises TypeError: if num_hashes or num_bands is not an int in [0, 65535]\n")
    .def_static("suggest_num_bands", &minhash_lsh_index::suggest_num_bands,
        nb::arg("num_hashes"), nb::arg("jaccard_threshold"), nb::arg("target_probability"),
        "Suggests the number of bands for a given k, threshold and target probability. It tests each b that "
        "divides k, in ascending order, and returns the first b with "
        "get_candidate_probability(jaccard_threshold, num_hashes, b) >= target_probability. This is the "
        "cheapest b that reaches the target: more bands only lower the miss rate and add cost, and the "
        "verification step of the index sets the false-positive rate.\n\n"
        ":param num_hashes: number of slots k, at least 1\n:type num_hashes: int\n"
        ":param jaccard_threshold: the threshold t of the index, in (0, 1]\n:type jaccard_threshold: float\n"
        ":param target_probability: the candidate probability p to reach at J = t, in (0, 1)\n"
        ":type target_probability: float\n"
        ":returns: the smallest b that divides k and reaches p\n:rtype: int\n"
        ":raises ValueError: if an argument is out of range or NaN, or if no b reaches p\n"
        ":raises TypeError: if num_hashes is not an int in [0, 65535]\n")
  ;
}
