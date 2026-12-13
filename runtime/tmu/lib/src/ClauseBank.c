/*

Copyright (c) 2022 Ole-Christoffer Granmo

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

This code implements the Convolutional Tsetlin Machine from paper arXiv:1905.09688
https://arxiv.org/abs/1905.09688

*/

#ifdef _MSC_VER
#  include <intrin.h>
#  define __builtin_popcount __popcnt
#endif

#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include <math.h>
#include <string.h>
#include "fast_rand.h"

#include "ClauseBank.h"

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#  include <immintrin.h>
#  define CB_REGRESSION_AVX2 1
#endif

static inline void cb_initialize_random_streams(unsigned int *feedback_to_ta, int number_of_literals, int number_of_ta_chunks, float s)
{
	// Initialize all bits to zero	
	memset(feedback_to_ta, 0, number_of_ta_chunks*sizeof(unsigned int));

	int n = number_of_literals;
	float p = 1.0 / s;

	int active = normal(n * p, n * p * (1 - p));
	active = active >= n ? n : active;
	active = active < 0 ? 0 : active;
	while (active--) {
		int f = fast_rand() % (number_of_literals);
		while (feedback_to_ta[f / 32] & (1 << (f % 32))) {
			f = fast_rand() % (number_of_literals);
	    }
		feedback_to_ta[f / 32] |= 1 << (f % 32);
	}
}

// Increment the states of each of those 32 Tsetlin Automata flagged in the active bit vector.
static inline void cb_inc(unsigned int *ta_state, unsigned int active, int number_of_state_bits)
{
	unsigned int carry, carry_next;

	carry = active;
	for (int b = 0; b < number_of_state_bits; ++b) {

		carry_next = ta_state[b] & carry; // Sets carry bits (overflow) passing on to next bit
		ta_state[b] = ta_state[b] ^ carry; // Performs increments with XOR
		carry = carry_next;
	}

	if (carry > 0) {
		for (int b = 0; b < number_of_state_bits; ++b) {
			ta_state[b] |= carry;
		}
	} 	
}

// Decrement the states of each of those 32 Tsetlin Automata flagged in the active bit vector.
static inline void cb_dec(
        unsigned int *ta_state,
        unsigned int active,
        int number_of_state_bits
){
	unsigned int carry, carry_next;
    unsigned int ta_val;

	carry = active;
	for (int b = 0; b < number_of_state_bits; ++b) {

        ta_val = ta_state[b];
        carry_next = (~ta_val) & carry; // Sets carry bits (overflow) passing on to next bit
        ta_state[b] = ta_val ^ carry; // Performs increments with XOR
        carry = carry_next;

	}

	if (carry > 0) {
		for (int b = 0; b < number_of_state_bits; ++b) {
			ta_state[b] &= ~carry;
		}
	}
}

/* Calculate the output of each clause using the actions of each Tsetline Automaton. */
static inline void cb_calculate_clause_output_feedback(unsigned int *ta_state, unsigned int *output_one_patches, unsigned int *clause_output, unsigned int *clause_patch, int number_of_ta_chunks, int number_of_state_bits, unsigned int filter, int number_of_patches, unsigned int *literal_active, unsigned int *Xi)
{
	int output_one_patches_count = 0;
	for (int patch = 0; patch < number_of_patches; ++patch) {
		unsigned int output = 1;
		for (int k = 0; k < number_of_ta_chunks-1; k++) {
			unsigned int pos = k*number_of_state_bits + number_of_state_bits-1;
			output = output && (ta_state[pos] & (Xi[patch*number_of_ta_chunks + k] | (~literal_active[k]))) == ta_state[pos];

			if (!output) {
				break;
			}
		}

		unsigned int pos = (number_of_ta_chunks-1)*number_of_state_bits + number_of_state_bits-1;
		output = output &&
			(ta_state[pos] & (Xi[patch*number_of_ta_chunks + number_of_ta_chunks - 1] | (~literal_active[number_of_ta_chunks - 1])) & filter) ==
			(ta_state[pos] & filter);

		if (output) {
			output_one_patches[output_one_patches_count] = patch;
			output_one_patches_count++;
		}
	}

	if (output_one_patches_count > 0) {
		*clause_output = 1;

		int patch_id = fast_rand() % output_one_patches_count;
 		*clause_patch = output_one_patches[patch_id];
	} else {
		*clause_output = 0;
	}
}

/* Calculate the output of each clause using the actions of each Tsetline Automaton. */
static inline int cb_calculate_clause_output_single_false_literal(unsigned int *ta_state, unsigned int *candidate_offending_literals, int number_of_ta_chunks, int number_of_state_bits, unsigned int filter, int number_of_patches, unsigned int *literal_active, unsigned int *Xi)
{
	int offending_literals_count = 0;
	int offending_literal_id = 0;
	for (int patch = 0; patch < number_of_patches; ++patch) {
		unsigned int max_one_offending_literal = 1;
		unsigned int already_one_offending_literal = 0;

		for (int k = 0; k < number_of_ta_chunks-1; k++) {
			unsigned int pos = k*number_of_state_bits + number_of_state_bits-1;
			unsigned int offending_literals = (ta_state[pos] & (Xi[patch*number_of_ta_chunks + k] | (~literal_active[k]))) ^ ta_state[pos];
			if ((offending_literals & (offending_literals - 1)) > 0) {
				max_one_offending_literal = 0;
				break;
			} else if (offending_literals != 0) {
				if (!already_one_offending_literal) {
					already_one_offending_literal = 1;
					offending_literal_id = log2(offending_literals);
				} else {
					max_one_offending_literal = 0;
					break;
				}
			}
		}

		unsigned int pos = (number_of_ta_chunks-1)*number_of_state_bits + number_of_state_bits-1;
		unsigned int offending_literals = (ta_state[pos] & (Xi[patch*number_of_ta_chunks + number_of_ta_chunks - 1] | (~literal_active[number_of_ta_chunks - 1])) & filter) ^ (ta_state[pos] & filter);
		if ((offending_literals & (offending_literals - 1)) > 0) {
			max_one_offending_literal = 0;
			break;
		} else if (offending_literals != 0) {
			if (!already_one_offending_literal) {
				already_one_offending_literal = 1;
				offending_literal_id = log2(offending_literals);
			} else {
				max_one_offending_literal = 0;
				break;
			}
		}

		if (max_one_offending_literal && already_one_offending_literal) {
			candidate_offending_literals[offending_literals_count] = offending_literal_id;
			offending_literals_count++;
		}
	}

	if (offending_literals_count > 0) {
		int offending_literal_pos = fast_rand() % offending_literals_count;
 		return(candidate_offending_literals[offending_literal_pos]);
	} else {
		return(-1);
	}
}

static inline unsigned int cb_calculate_clause_output_update(unsigned int *ta_state, int number_of_ta_chunks, int number_of_state_bits, unsigned int filter, int number_of_patches, unsigned int *literal_active, unsigned int *Xi)
{
	for (int patch = 0; patch < number_of_patches; ++patch) {
		unsigned int output = 1;
		for (int k = 0; k < number_of_ta_chunks-1; k++) {
			unsigned int pos = k*number_of_state_bits + number_of_state_bits-1;
			output = output && (ta_state[pos] & (Xi[patch*number_of_ta_chunks + k] | (~literal_active[k]))) == ta_state[pos];

			if (!output) {
				break;
			}
		}

		unsigned int pos = (number_of_ta_chunks-1)*number_of_state_bits + number_of_state_bits-1;
		output = output &&
			(ta_state[pos] & (Xi[patch*number_of_ta_chunks + number_of_ta_chunks - 1] | (~literal_active[number_of_ta_chunks - 1])) & filter) ==
			(ta_state[pos] & filter);

		if (output) {
			return(1);
		}
	}

	return(0);
}

static inline void cb_calculate_clause_output_patchwise(unsigned int *ta_state, int number_of_ta_chunks, int number_of_state_bits, unsigned int filter, int number_of_patches, unsigned int *output, unsigned int *Xi)
{
	for (int patch = 0; patch < number_of_patches; ++patch) {
		output[patch] = 1;
		for (int k = 0; k < number_of_ta_chunks-1; k++) {
			unsigned int pos = k*number_of_state_bits + number_of_state_bits-1;
			output[patch] = output[patch] && (ta_state[pos] & Xi[patch*number_of_ta_chunks + k]) == ta_state[pos];

			if (!output[patch]) {
				break;
			}
		}

		unsigned int pos = (number_of_ta_chunks-1)*number_of_state_bits + number_of_state_bits-1;
		output[patch] = output[patch] &&
			(ta_state[pos] & Xi[patch*number_of_ta_chunks + number_of_ta_chunks - 1] & filter) ==
			(ta_state[pos] & filter);
	}

	return;
}

static inline unsigned int cb_calculate_clause_output_predict(unsigned int *ta_state, int number_of_ta_chunks, int number_of_state_bits, unsigned int filter, int number_of_patches, unsigned int *Xi)
{
	for (int patch = 0; patch < number_of_patches; ++patch) {
		unsigned int output = 1;
		unsigned int all_exclude = 1;
		for (int k = 0; k < number_of_ta_chunks-1; k++) {
			unsigned int pos = k*number_of_state_bits + number_of_state_bits-1;
			output = output && (ta_state[pos] & Xi[patch*number_of_ta_chunks + k]) == ta_state[pos];

			if (!output) {
				break;
			}
			all_exclude = all_exclude && (ta_state[pos] == 0);
		}

		unsigned int pos = (number_of_ta_chunks-1)*number_of_state_bits + number_of_state_bits-1;
		output = output &&
			(ta_state[pos] & Xi[patch*number_of_ta_chunks + number_of_ta_chunks - 1] & filter) ==
			(ta_state[pos] & filter);

		all_exclude = all_exclude && ((ta_state[pos] & filter) == 0);

		if (output && all_exclude == 0) {
			return(1);
		}
	}

	return(0);
}


void cb_type_i_feedback(
        unsigned int *ta_state,
        unsigned int *feedback_to_ta,
        unsigned int *output_one_patches,
        int number_of_clauses,
        int number_of_literals,
        int number_of_state_bits,
        int number_of_patches,
        float update_p,
        float s,
        unsigned int boost_true_positive_feedback,
        unsigned int reuse_random_feedback,
        unsigned int max_included_literals,
        unsigned int *clause_active,
        unsigned int *literal_active,
        unsigned int *Xi
)
{
    // Lage mask/filter
	unsigned int filter;
	if (((number_of_literals) % 32) != 0) {
		filter  = (~(0xffffffff << ((number_of_literals) % 32)));
	} else {
		filter = 0xffffffff;
	}
	unsigned int number_of_ta_chunks = (number_of_literals-1)/32 + 1;

	if (reuse_random_feedback && s > 1.0) {
		cb_initialize_random_streams(feedback_to_ta, number_of_literals, number_of_ta_chunks, s);
	}

	for (int j = 0; j < number_of_clauses; ++j) {
		if ((((float)fast_rand())/((float)FAST_RAND_MAX) > update_p) || (!clause_active[j])) {
			continue;
		}

		unsigned int clause_pos = j*number_of_ta_chunks*number_of_state_bits;

		unsigned int clause_output;
		unsigned int clause_patch;

		cb_calculate_clause_output_feedback(&ta_state[clause_pos], output_one_patches, &clause_output, &clause_patch, number_of_ta_chunks, number_of_state_bits, filter, number_of_patches, literal_active, Xi);

		if (!reuse_random_feedback && s > 1.0) {
			cb_initialize_random_streams(feedback_to_ta, number_of_literals, number_of_ta_chunks, s);
		}

		if (clause_output && cb_number_of_include_actions(ta_state, j, number_of_literals, number_of_state_bits) <= max_included_literals) {
			// Type Ia Feedback
			for (int k = 0; k < number_of_ta_chunks; ++k) {
				unsigned int ta_pos = k*number_of_state_bits;

				if (boost_true_positive_feedback == 1) {
	 				cb_inc(&ta_state[clause_pos + ta_pos], literal_active[k] & Xi[clause_patch*number_of_ta_chunks + k], number_of_state_bits);
				} else {
					cb_inc(&ta_state[clause_pos + ta_pos], literal_active[k] & Xi[clause_patch*number_of_ta_chunks + k] & (~feedback_to_ta[k]), number_of_state_bits);
				}

				if (s > 1.0) {
		 			cb_dec(&ta_state[clause_pos + ta_pos], literal_active[k] & (~Xi[clause_patch*number_of_ta_chunks + k]) & feedback_to_ta[k], number_of_state_bits);
		 		} else {
		 			cb_dec(&ta_state[clause_pos + ta_pos], literal_active[k] & (~Xi[clause_patch*number_of_ta_chunks + k]), number_of_state_bits);
		 		}
			}
		} else {
			// Type Ib Feedback
				
			for (int k = 0; k < number_of_ta_chunks; ++k) {
				unsigned int ta_pos = k*number_of_state_bits;

				if (s > 1.0) {
					cb_dec(&ta_state[clause_pos + ta_pos], literal_active[k] & feedback_to_ta[k], number_of_state_bits);
				} else {
					cb_dec(&ta_state[clause_pos + ta_pos], literal_active[k], number_of_state_bits);
				}
			}
		}
	}
}

void cb_type_ii_feedback(
        unsigned int *ta_state,
        unsigned int *output_one_patches,
        int number_of_clauses,
        int number_of_literals,
        int number_of_state_bits,
        int number_of_patches,
        float update_p,
        unsigned int *clause_active,
        unsigned int *literal_active,
        unsigned int *Xi
)
{
	unsigned int filter;
	if (((number_of_literals) % 32) != 0) {
		filter  = (~(0xffffffff << ((number_of_literals) % 32)));
	} else {
		filter = 0xffffffff;
	}
	unsigned int number_of_ta_chunks = (number_of_literals-1)/32 + 1;

	for (int j = 0; j < number_of_clauses; j++) {
		if ((((float)fast_rand())/((float)FAST_RAND_MAX) > update_p) || (!clause_active[j])) {
			continue;
		}

		unsigned int clause_pos = j*number_of_ta_chunks*number_of_state_bits;

		unsigned int clause_output;
		unsigned int clause_patch;
		cb_calculate_clause_output_feedback(&ta_state[clause_pos], output_one_patches, &clause_output, &clause_patch, number_of_ta_chunks, number_of_state_bits, filter, number_of_patches, literal_active, Xi);

		if (clause_output) {				
			for (int k = 0; k < number_of_ta_chunks; ++k) {
				unsigned int ta_pos = k*number_of_state_bits;
				cb_inc(&ta_state[clause_pos + ta_pos], literal_active[k] & (~Xi[clause_patch*number_of_ta_chunks + k]), number_of_state_bits);
			}
		}
	}
}

void cb_type_iii_feedback(
        unsigned int *ta_state,
        unsigned int *ind_state,
        unsigned int *clause_and_target,
        unsigned int *output_one_patches,
        int number_of_clauses,
        int number_of_literals,
        int number_of_state_bits_ta,
        int number_of_state_bits_ind,
        int number_of_patches,
        float update_p,
        float d,
        unsigned int *clause_active,
        unsigned int *literal_active,
        unsigned int *Xi,
        unsigned int target
)
{
	unsigned int filter;
	if (((number_of_literals) % 32) != 0) {
		filter  = (~(0xffffffff << ((number_of_literals) % 32)));
	} else {
		filter = 0xffffffff;
	}
	unsigned int number_of_ta_chunks = (number_of_literals-1)/32 + 1;

	for (int j = 0; j < number_of_clauses; ++j) {
		if ((!clause_active[j])) {
			continue;
		}

		unsigned int clause_pos_ta = j*number_of_ta_chunks*number_of_state_bits_ta;
		unsigned int clause_pos_ind = j*number_of_ta_chunks*number_of_state_bits_ind;

		unsigned int clause_output;
		unsigned int clause_patch;
		cb_calculate_clause_output_feedback(
		    &ta_state[clause_pos_ta],
		    output_one_patches,
		    &clause_output,
		    &clause_patch,
		    number_of_ta_chunks,
		    number_of_state_bits_ta,
		    filter,
		    number_of_patches,
		    literal_active,
		    Xi
        );

		if (clause_output) {
			if (target) {
				if (((float)fast_rand())/((float)FAST_RAND_MAX) <= (1.0 - 1.0/d)) {
					for (int k = 0; k < number_of_ta_chunks; ++k) {

						unsigned int ind_pos = k*number_of_state_bits_ind;
						cb_inc(
						    &ind_state[clause_pos_ind + ind_pos],
						    literal_active[k] & clause_and_target[j * number_of_ta_chunks + k] & Xi[clause_patch * number_of_ta_chunks + k],
						    number_of_state_bits_ind
                        );
					}
				}
			}

			for (int k = 0; k < number_of_ta_chunks; ++k) {
				unsigned int ind_pos = k*number_of_state_bits_ind;
				// Decrease if clause is true and literal is true
				cb_dec(
                    &ind_state[clause_pos_ind + ind_pos],
                    literal_active[k] & (~clause_and_target[j * number_of_ta_chunks + k]) & Xi[clause_patch*number_of_ta_chunks + k],
                    number_of_state_bits_ind);
			}

			// Invert literals
			for (int k = 0; k < number_of_ta_chunks; ++k) {
				unsigned int remove;
				if (target) {
				 	remove = clause_and_target[j*number_of_ta_chunks + k];
				} else {
					remove = 0;
				}
				unsigned int add = ~clause_and_target[j*number_of_ta_chunks + k];
				clause_and_target[j*number_of_ta_chunks + k] |= add;
				clause_and_target[j*number_of_ta_chunks + k] &= (~remove);
			}
		}

		// Included
		if (!clause_output) {
			int offending_literal = cb_calculate_clause_output_single_false_literal(&ta_state[clause_pos_ta], output_one_patches, number_of_ta_chunks, number_of_state_bits_ta, filter, number_of_patches, literal_active, Xi);
			if (offending_literal != - 1) {
				unsigned int ta_chunk = offending_literal / 32;
				unsigned int ta_pos = offending_literal % 32;

				if ((clause_and_target[j*number_of_ta_chunks + ta_chunk] & (1 << ta_pos)) == 0) {
					clause_and_target[j*number_of_ta_chunks + ta_chunk] |= (1 << ta_pos);
				} else if (target) {
					clause_and_target[j*number_of_ta_chunks + ta_chunk] &= (~(1 << ta_pos));
				}
			}
		}

		if ((((float)fast_rand())/((float)FAST_RAND_MAX) > update_p) || (!clause_active[j])) {
			continue;
		}

		for (int k = 0; k < number_of_ta_chunks; ++k) {
			unsigned int ta_pos = k*number_of_state_bits_ta;
			unsigned int ind_pos = k*number_of_state_bits_ind;

			cb_dec(
			    &ta_state[clause_pos_ta + ta_pos],
			    literal_active[k] & (~ind_state[clause_pos_ind + ind_pos + number_of_state_bits_ind - 1]),
			    number_of_state_bits_ta
            );
		}


	}
}

void cb_calculate_clause_outputs_predict(
        unsigned int *ta_state,
        int number_of_clauses,
        int number_of_literals,
        int number_of_state_bits,
        int number_of_patches,
        unsigned int *clause_output,
        unsigned int *Xi
)
{
	unsigned int filter;
	if (((number_of_literals) % 32) != 0) {
		filter  = (~(0xffffffff << ((number_of_literals) % 32)));
	} else {
		filter = 0xffffffff;
	}
	unsigned int number_of_ta_chunks = (number_of_literals-1)/32 + 1;

	for (int j = 0; j < number_of_clauses; j++) {
		unsigned int clause_pos = j*number_of_ta_chunks*number_of_state_bits;
		clause_output[j] = cb_calculate_clause_output_predict(&ta_state[clause_pos], number_of_ta_chunks, number_of_state_bits, filter, number_of_patches, Xi);
	}
}

void cb_initialize_incremental_clause_calculation(
        unsigned int *ta_state,
        unsigned int *literal_clause_map,
        unsigned int *literal_clause_map_pos,
        unsigned int *false_literals_per_clause,
        int number_of_clauses,
        int number_of_literals,
        int number_of_state_bits,
        unsigned int *previous_Xi
)
{
	unsigned int filter;
	if (((number_of_literals) % 32) != 0) {
		filter  = (~(0xffffffff << ((number_of_literals) % 32)));
	} else {
		filter = 0xffffffff;
	}
	unsigned int number_of_ta_chunks = (number_of_literals-1)/32 + 1;

	// Initialize all literals as false for the previous example per patch
	for (int k = 0; k < number_of_ta_chunks; ++k) {
		previous_Xi[k] = 0;
	}

	// Initialize all false literal counters to 0 per patch
	for (int j = 0; j < number_of_clauses; ++j) {
		false_literals_per_clause[j] = 0;
	}

	// Build the literal clause map, and update the false literal counters
	// Start filling out the map from position 0
	unsigned int pos = 0;
	for (int k = 0; k < number_of_literals; ++k) {
		unsigned int ta_chunk = k / 32;
		unsigned int chunk_pos = k % 32;

		// For each literal, find out which clauses includes it
		for (int j = 0; j < number_of_clauses; ++j) {	
			// Obtain the clause ta chunk containing the literal decision (exclude/include)
			unsigned int clause_ta_chunk = j * number_of_ta_chunks * number_of_state_bits + ta_chunk * number_of_state_bits + number_of_state_bits - 1;
			if (ta_state[clause_ta_chunk] & (1 << chunk_pos)) {
				// Literal k included in clause j
				literal_clause_map[pos] = j;

				++false_literals_per_clause[j];
				++pos;
			}
		}
		literal_clause_map_pos[k] = pos;
	}

	// Make empty clauses false
	for (int j = 0; j < number_of_clauses; ++j) {
		if (false_literals_per_clause[j] == 0) {
			false_literals_per_clause[j] = 1;
		}
	}
}



// This function retrieves the count of literals from the given Tsetlin Automaton state.
// ta_state: an array representing the state of the Tsetlin Automaton.
// number_of_clauses: the total number of clauses in the TA.
// number_of_literals: the total number of literals in the TA.
// number_of_state_bits: the number of bits used to represent each state in the TA.
// result: an array to store the count of each literal.
void cb_get_literals(
    const unsigned int *ta_state,
    unsigned int number_of_clauses,
    unsigned int number_of_literals,
    unsigned int number_of_state_bits,
    unsigned int *result
){
    // Calculate the number of chunks required to represent all literals.
    unsigned int number_of_ta_chunks = (number_of_literals-1)/32 + 1;

    // Iterate through all the clauses.
    for (unsigned int j = 0; j < number_of_clauses; j++) {
        // Iterate through all the literals.
        for (unsigned int k = 0; k < number_of_literals; k++) {

            // Determine which chunk the literal is in and its position within the chunk.
            unsigned int ta_chunk = k / 32;
            unsigned int chunk_pos = k % 32;

            // Calculate the position of the literal in the TA state array.
            unsigned int pos = j * number_of_ta_chunks * number_of_state_bits + ta_chunk * number_of_state_bits + number_of_state_bits-1;

            // Check if the literal is present (bit is set) in the TA state array.
            if ((ta_state[pos] & (1 << chunk_pos)) > 0) {
                // Increment the count of the literal in the result array.
                unsigned int result_pos = j * number_of_literals + k;
                result[result_pos] = 1;
            }
        }
    }
}

void cb_calculate_clause_outputs_incremental_batch(
        unsigned int * literal_clause_map,
        unsigned int *literal_clause_map_pos,
        unsigned int *false_literals_per_clause,
        int number_of_clauses,
        int number_of_literals,
        int number_of_patches,
        unsigned int *clause_output,
        unsigned int *previous_Xi,
        unsigned int *Xi,
        int batch_size
)
{
	unsigned int filter;
	if (((number_of_literals) % 32) != 0) {
		filter  = (~(0xffffffff << ((number_of_literals) % 32)));
	} else {
		filter = 0xffffffff;
	}
	unsigned int number_of_ta_chunks = (number_of_literals-1)/32 + 1;

	unsigned int *current_Xi = Xi;
	for (int b = 0; b < batch_size; ++b) {
		for (int j = 0; j < number_of_clauses; ++j) {
			clause_output[b*number_of_clauses + j] = 0;
		}

		for (int patch = 0; patch < number_of_patches; ++patch) {
			cb_calculate_clause_outputs_incremental(literal_clause_map, literal_clause_map_pos, false_literals_per_clause, number_of_clauses, number_of_literals, previous_Xi, current_Xi);
			for (int j = 0; j < number_of_clauses; ++j) {
				if (false_literals_per_clause[j] == 0) {
					clause_output[b*number_of_clauses + j] = 1;
				}
			}
			current_Xi += number_of_ta_chunks;
		}
	}
}

void cb_calculate_clause_outputs_incremental(
        unsigned int * literal_clause_map,
        unsigned int *literal_clause_map_pos,
        unsigned int *false_literals_per_clause,
        int number_of_clauses,
        int number_of_literals,
        unsigned int *previous_Xi,
        unsigned int *Xi
)
{
	unsigned int filter;
	if (((number_of_literals) % 32) != 0) {
		filter  = (~(0xffffffff << ((number_of_literals) % 32)));
	} else {
		filter = 0xffffffff;
	}
	unsigned int number_of_ta_chunks = (number_of_literals-1)/32 + 1;

	// Look up each in literal clause map
	unsigned int start_pos = 0;
	for (int k = 0; k < number_of_literals; ++k) {
		unsigned int ta_chunk = k / 32;
		unsigned int chunk_pos = k % 32;

		// Check which literals have changed
		if ((Xi[ta_chunk] & (1 << chunk_pos)) && !(previous_Xi[ta_chunk] & (1 << chunk_pos))) {
			// If the literal now is True, decrement the false literal counter of all clauses including the literal
			for (int j = 0; j < literal_clause_map_pos[k] - start_pos; ++j) {
				--false_literals_per_clause[literal_clause_map[start_pos + j]];
			}
		} else if (!(Xi[ta_chunk] & (1 << chunk_pos)) && (previous_Xi[ta_chunk] & (1 << chunk_pos))) {
			// If the literal now is False, increment the false counter of all clauses including literal
			for (int j = 0; j < literal_clause_map_pos[k] - start_pos; ++j) {
				++false_literals_per_clause[literal_clause_map[start_pos + j]];
			}
		}

		start_pos = literal_clause_map_pos[k];
	}

	// Copy current Xi to previous_Xi
	for (int k = 0; k < number_of_ta_chunks; ++k) {
		previous_Xi[k] = Xi[k];
	}
}

void cb_calculate_clause_outputs_update(
        unsigned int *ta_state,
        int number_of_clauses,
        int number_of_literals,
        int number_of_state_bits,
        int number_of_patches,
        unsigned int *clause_output,
        unsigned int *literal_active,
        unsigned int *Xi
)
{
	unsigned int filter;
	if (((number_of_literals) % 32) != 0) {
		filter  = (~(0xffffffff << ((number_of_literals) % 32)));
	} else {
		filter = 0xffffffff;
	}

	unsigned int number_of_ta_chunks = (number_of_literals-1)/32 + 1;

	for (int j = 0; j < number_of_clauses; j++) {
		unsigned int clause_pos = j*number_of_ta_chunks*number_of_state_bits;
		clause_output[j] = cb_calculate_clause_output_update(&ta_state[clause_pos], number_of_ta_chunks, number_of_state_bits, filter, number_of_patches, literal_active, Xi);
	}
}

void cb_calculate_clause_outputs_patchwise(
        unsigned int *ta_state,
        int number_of_clauses,
        int number_of_literals,
        int number_of_state_bits,
        int number_of_patches,
        unsigned int *clause_output,
        unsigned int *Xi
)
{
	unsigned int filter;
	if (((number_of_literals) % 32) != 0) {
		filter  = (~(0xffffffff << ((number_of_literals) % 32)));
	} else {
		filter = 0xffffffff;
	}

	unsigned int number_of_ta_chunks = (number_of_literals-1)/32 + 1;

	for (int j = 0; j < number_of_clauses; j++) {
		unsigned int clause_pos = j*number_of_ta_chunks*number_of_state_bits;
		cb_calculate_clause_output_patchwise(&ta_state[clause_pos], number_of_ta_chunks, number_of_state_bits, filter, number_of_patches, &clause_output[j*number_of_patches], Xi);
	}
}

void cb_calculate_literal_frequency(
        unsigned int *ta_state,
        int number_of_clauses,
        int number_of_literals,
        int number_of_state_bits,
        unsigned int *clause_active,
        unsigned int *literal_count
)
{
	unsigned int number_of_ta_chunks = (number_of_literals-1)/32 + 1;

	for (int k = 0; k < number_of_literals; k++) {
		literal_count[k] = 0;
	}
	
	for (int j = 0; j < number_of_clauses; j++) {
		if ((!clause_active[j])) {
			continue;
		}

		for (int k = 0; k < number_of_literals; k++) {
			unsigned int ta_chunk = k / 32;
			unsigned int chunk_pos = k % 32;
			unsigned int pos = j * number_of_ta_chunks * number_of_state_bits + ta_chunk * number_of_state_bits + number_of_state_bits-1;
			if ((ta_state[pos] & (1 << chunk_pos)) > 0) {
				literal_count[k] += 1;
			}
		}
	}
}

void cb_included_literals(
        unsigned int *ta_state,
        int number_of_clauses,
        int number_of_literals,
        int number_of_state_bits,
        unsigned int *actions
)
{
	unsigned int number_of_ta_chunks = (number_of_literals-1)/32 + 1;

	for (int k = 0; k < number_of_ta_chunks; k++) {
		actions[k] = 0;
	}
	
	for (int j = 0; j < number_of_clauses; j++) {	
		for (int k = 0; k < number_of_ta_chunks; k++) {
			unsigned int pos = j * number_of_ta_chunks * number_of_state_bits + k * number_of_state_bits + number_of_state_bits-1;
			actions[k] |= ta_state[pos];
		}
	}
}

int cb_number_of_include_actions(
        unsigned int *ta_state,
        int clause,
        int number_of_literals,
        int number_of_state_bits
)
{
	unsigned int filter;
	if (((number_of_literals) % 32) != 0) {
		filter  = (~(0xffffffff << ((number_of_literals) % 32)));
	} else {
		filter = 0xffffffff;
	}
	unsigned int number_of_ta_chunks = (number_of_literals-1)/32 + 1;
	
	unsigned int clause_pos = clause*number_of_ta_chunks*number_of_state_bits;

	int number_of_include_actions = 0;
	for (int k = 0; k < number_of_ta_chunks-1; ++k) {
		unsigned int ta_pos = k*number_of_state_bits + number_of_state_bits-1;
		number_of_include_actions += __builtin_popcount(ta_state[clause_pos + ta_pos]);
	}
	unsigned int ta_pos = (number_of_ta_chunks-1)*number_of_state_bits + number_of_state_bits-1;
	number_of_include_actions += __builtin_popcount(ta_state[clause_pos + ta_pos] & filter);

	return(number_of_include_actions);
}

/* The weight routines share the feedback RNG. Keep calls in scalar sample order. */
#include "WeightBank.h"

static void cb_predict_regression_scalar(
    unsigned int *ta_state,
    int number_of_clauses,
    int number_of_literals,
    int number_of_state_bits,
    int number_of_patches,
    unsigned int *encoded_X,
    int number_of_examples,
    int *clause_weights,
    int *predictions
)
{
    const int chunks = (number_of_literals - 1) / 32 + 1;
    const size_t stride = (size_t)chunks * number_of_patches;
    const unsigned int filter = number_of_literals % 32
        ? (1U << (number_of_literals % 32)) - 1U : ~0U;
    for (int e = 0; e < number_of_examples; ++e) {
        unsigned int sum = 0;
        for (int j = 0; j < number_of_clauses; ++j) {
            unsigned int *state = ta_state + (size_t)j * chunks * number_of_state_bits;
            if (cb_calculate_clause_output_predict(state, chunks, number_of_state_bits,
                                                   filter, number_of_patches,
                                                   encoded_X + (size_t)e * stride)) {
                sum += (unsigned int)clause_weights[j];
            }
        }
        /* Avoid signed overflow and implementation-defined unsigned-to-int casts. */
        memcpy(predictions + e, &sum, sizeof(sum));
    }
}

/* Compact the included action chunks once per clause instead of revisiting
 * the interleaved state bit planes for every example. Missing chunks impose
 * no constraints, so sparse clauses usually need only a few input reads. */
static inline unsigned int cb_regression_sparse_output(
    const unsigned int *masks, const unsigned int *indices, int count,
    int chunks, int patches, const unsigned int *Xi)
{
    for (int patch = 0; patch < patches; ++patch) {
        int k = 0;
        for (; k < count; ++k) {
            if ((Xi[(size_t)patch * chunks + indices[k]] & masks[k]) != masks[k]) {
                break;
            }
        }
        if (k == count) {
            return 1;
        }
    }
    return 0;
}

#ifdef CB_REGRESSION_AVX2
/* Keep the rest of the library runnable on CPUs without AVX2. The dispatch
 * checks CPU/OS support before entering this separately targeted function. */
__attribute__((target("avx2")))
static int cb_predict_regression_avx2(
    const unsigned int *ta_state, int clauses, int literals, int bits,
    const unsigned int *encoded_X, int rows, const int *weights, int *predictions)
{
    const int chunks = (literals - 1) / 32 + 1;
    const unsigned int filter = literals % 32
        ? (1U << (literals % 32)) - 1U : ~0U;
    /* Bound all optional workspace to 64 MiB, and keep normal row tiles small
     * enough to reuse transposed input in cache across many clauses. */
    const size_t max_words = 64U * 1024U * 1024U / sizeof(unsigned int);
    if ((size_t)chunks >= max_words / 2) {
        return 0;
    }
    size_t limit = (max_words - (size_t)chunks * 2) / ((size_t)chunks + 1);
    if (limit > 1024) limit = 1024;
    limit &= ~(size_t)7;
    if (limit < 8) return 0;
    unsigned int *data = malloc((size_t)chunks * limit * sizeof(unsigned int));
    unsigned int *masks = malloc((size_t)chunks * 2 * sizeof(unsigned int));
    unsigned int *sums = malloc(limit * sizeof(unsigned int));
    if (data == NULL || masks == NULL || sums == NULL) {
        free(data);
        free(masks);
        free(sums);
        return 0;
    }
    unsigned int *indices = masks + chunks;
    for (size_t start = 0; start < (size_t)rows; start += limit) {
        const size_t count = (size_t)rows - start < limit ? (size_t)rows - start : limit;
        const size_t padded = (count + 7) & ~(size_t)7;
        for (int chunk = 0; chunk < chunks; ++chunk) {
            unsigned int *column = data + (size_t)chunk * padded;
            for (size_t e = 0; e < count; ++e) {
                column[e] = encoded_X[(start + e) * chunks + chunk];
            }
            memset(column + count, 0, (padded - count) * sizeof(unsigned int));
        }
        memset(sums, 0, padded * sizeof(unsigned int));
        for (int j = 0; j < clauses; ++j) {
            if (!weights[j]) continue;
            const unsigned int *state = ta_state + (size_t)j * chunks * bits;
            int included = 0;
            for (int chunk = 0; chunk < chunks; ++chunk) {
                unsigned int mask = state[(size_t)chunk * bits + bits - 1];
                if (chunk == chunks - 1) mask &= filter;
                if (mask) {
                    masks[included] = mask;
                    indices[included++] = chunk;
                }
            }
            if (!included) continue;  /* Empty clauses never vote in prediction. */
            const __m256i weight = _mm256_set1_epi32(weights[j]);
            for (size_t e = 0; e < padded; e += 8) {
                __m256i missing = _mm256_setzero_si256();
                for (int k = 0; k < included; ++k) {
                    const __m256i x = _mm256_loadu_si256(
                        (const __m256i *)(data + (size_t)indices[k] * padded + e));
                    missing = _mm256_or_si256(missing,
                        _mm256_andnot_si256(x, _mm256_set1_epi32((int)masks[k])));
                }
                const __m256i hit = _mm256_cmpeq_epi32(missing, _mm256_setzero_si256());
                const __m256i old = _mm256_loadu_si256((const __m256i *)(sums + e));
                _mm256_storeu_si256((__m256i *)(sums + e),
                    _mm256_add_epi32(old, _mm256_and_si256(hit, weight)));
            }
        }
        memcpy(predictions + start, sums, count * sizeof(unsigned int));
    }
    free(data);
    free(masks);
    free(sums);
    return 1;
}
#endif

void cb_predict_regression(
    unsigned int *ta_state,
    int number_of_clauses,
    int number_of_literals,
    int number_of_state_bits,
    int number_of_patches,
    unsigned int *encoded_X,
    int number_of_examples,
    int *clause_weights,
    int *predictions
)
{
#ifdef CB_REGRESSION_AVX2
    if (number_of_patches == 1 && number_of_examples >= 8
            && __builtin_cpu_supports("avx2")
            && cb_predict_regression_avx2(ta_state, number_of_clauses,
                number_of_literals, number_of_state_bits, encoded_X,
                number_of_examples, clause_weights, predictions)) {
        return;
    }
#endif
    const int chunks = (number_of_literals - 1) / 32 + 1;
    const size_t stride = (size_t)chunks * number_of_patches;
    const unsigned int filter = number_of_literals % 32
        ? (1U << (number_of_literals % 32)) - 1U : ~0U;
    unsigned int *masks = malloc((size_t)chunks * 2 * sizeof(unsigned int));
    if (masks == NULL) {
        cb_predict_regression_scalar(ta_state, number_of_clauses, number_of_literals,
            number_of_state_bits, number_of_patches, encoded_X, number_of_examples,
            clause_weights, predictions);
        return;
    }
    unsigned int *indices = masks + chunks;
    /* Corresponding signed/unsigned integer types may alias under C rules. */
    unsigned int *sums = (unsigned int *)predictions;
    memset(predictions, 0, (size_t)number_of_examples * sizeof(int));
    for (int j = 0; j < number_of_clauses; ++j) {
        if (!clause_weights[j]) {
            continue;
        }
        const unsigned int *state = ta_state + (size_t)j * chunks * number_of_state_bits;
        int count = 0;
        for (int k = 0; k < chunks; ++k) {
            unsigned int mask = state[(size_t)k * number_of_state_bits + number_of_state_bits - 1];
            if (k == chunks - 1) {
                mask &= filter;
            }
            if (mask) {
                masks[count] = mask;
                indices[count++] = k;
            }
        }
        /* Empty clauses are excluded from prediction, including padding bits. */
        if (!count) {
            continue;
        }
        for (int e = 0; e < number_of_examples; ++e) {
            if (cb_regression_sparse_output(masks, indices, count, chunks,
                                           number_of_patches, encoded_X + (size_t)e * stride)) {
                sums[e] += (unsigned int)clause_weights[j];
            }
        }
    }
    free(masks);
}

static void cb_regression_outputs_batch(
    unsigned int *ta_state, int clauses, int chunks, int state_bits, int patches,
    unsigned int filter, unsigned int *literal_active, unsigned int *encoded_X,
    unsigned int *order, int count, unsigned int *outputs, int *weights,
    unsigned int *clause_active, int *predictions, unsigned int *scratch)
{
    unsigned int *masks = scratch;
    unsigned int *indices = scratch + chunks;
    unsigned int *sums = (unsigned int *)predictions;
    const size_t stride = (size_t)chunks * patches;
    memset(predictions, 0, (size_t)count * sizeof(int));
    for (int j = 0; j < clauses; ++j) {
        const unsigned int *state = ta_state + (size_t)j * chunks * state_bits;
        int included = 0;
        for (int k = 0; k < chunks; ++k) {
            unsigned int mask = state[(size_t)k * state_bits + state_bits - 1] & literal_active[k];
            if (k == chunks - 1) {
                mask &= filter;
            }
            if (mask) {
                masks[included] = mask;
                indices[included++] = k;
            }
        }
        const unsigned int weight = clause_active[j] * (unsigned int)weights[j];
        for (int b = 0; b < count; ++b) {
            const unsigned int output = cb_regression_sparse_output(masks, indices,
                included, chunks, patches, encoded_X + (size_t)order[b] * stride);
            outputs[(size_t)b * clauses + j] = output;
            sums[b] += weight * output;
        }
    }
}

/* Online single-patch regression reuses each clause's pre-feedback output.
 * Cache just the action plane: scoring reads consecutive words instead of
 * revisiting the interleaved state planes. Feedback refreshes changed clauses.
 * Zero padding permits the same bounded workspace on scalar and AVX2 CPUs. */
static unsigned int cb_regression_cached_sum_scalar(
    const unsigned int *actions, int clauses, int chunks, int padded,
    const unsigned int *sparse, const unsigned int *missing, const unsigned int *active, const int *weights,
    unsigned int *outputs)
{
    unsigned int sum = 0;
    for (int j = 0; j < clauses; ++j) {
        const unsigned int *action = actions + (size_t)j * padded;
        unsigned int hit = 1;
        for (int k = 0; k < chunks; ++k) {
            if (action[k] & missing[k]) {
                hit = 0;
                break;
            }
        }
        outputs[j] = hit;
        sum += active[j] * (unsigned int)weights[j] * hit;
    }
    return sum;
}

#ifdef CB_REGRESSION_AVX2
__attribute__((target("avx2")))
static unsigned int cb_regression_cached_sum_avx2(
    const unsigned int *actions, int clauses, int chunks, int padded,
    const unsigned int *sparse, const unsigned int *missing, const unsigned int *active, const int *weights,
    unsigned int *outputs)
{
    unsigned int sum = 0;
    if (padded == 8) {
        const __m256i x = _mm256_loadu_si256((const __m256i *)missing);
        for (int j = 0; j < clauses; ++j) {
            const __m256i a = _mm256_loadu_si256(
                (const __m256i *)(actions + (size_t)j * 8));
            const unsigned int hit = _mm256_testz_si256(a, x);
            outputs[j] = hit;
            sum += active[j] * (unsigned int)weights[j] * hit;
        }
    } else {
        for (int j = 0; j < clauses; ++j) {
            const unsigned int *action = actions + (size_t)j * padded;
            unsigned int hit = 1;
            if (sparse != NULL && sparse[j] <= 8) {
                const unsigned int *packed = sparse + clauses + (size_t)j * 16;
                const __m256i masks = _mm256_loadu_si256((const __m256i *)packed);
                const __m256i indices = _mm256_loadu_si256((const __m256i *)(packed + 8));
                const __m256i x = _mm256_i32gather_epi32((const int *)missing, indices, 4);
                hit = _mm256_testz_si256(masks, x);
            } else {
                for (int k = 0; k < padded; k += 8) {
                    const __m256i a = _mm256_loadu_si256((const __m256i *)(action + k));
                    const __m256i x = _mm256_loadu_si256((const __m256i *)(missing + k));
                    if (!_mm256_testz_si256(a, x)) {
                        hit = 0;
                        break;
                    }
                }
            }
            outputs[j] = hit;
            sum += active[j] * (unsigned int)weights[j] * hit;
        }
    }
    return sum;
}
#endif

/* Store at most eight nonzero action chunks for one AVX2 gather. Denser
 * clauses retain their complete action cache and use the normal vector scan. */
static void cb_regression_refresh_sparse(const unsigned int *action, int chunks,
    unsigned int *sparse, int clauses, int clause)
{
    if (sparse == NULL) return;
    unsigned int *masks = sparse + clauses + (size_t)clause * 16;
    unsigned int *indices = masks + 8;
    unsigned int count = 0;
    for (int k = 0; k < chunks; ++k) {
        if (action[k]) {
            if (count < 8) {
                masks[count] = action[k];
                indices[count] = k;
            }
            ++count;
        }
    }
    sparse[clause] = count;
    for (unsigned int k = count; k < 8; ++k) {
        masks[k] = 0;
        indices[k] = 0;
    }
}

static void cb_regression_cached_type_i(
    unsigned int *ta_state, unsigned int *actions, int padded, unsigned int *sparse,
    unsigned int *feedback_to_ta, unsigned int *output_one_patches,
    int clauses, int literals, int bits, int chunks, unsigned int filter,
    float update_p, float s, unsigned int boost, unsigned int reuse,
    unsigned int max_included, unsigned int *active, unsigned int *literal_active,
    unsigned int *Xi, const unsigned int *outputs)
{
    if (reuse && s > 1.0) {
        cb_initialize_random_streams(feedback_to_ta, literals, chunks, s);
    }
    for (int j = 0; j < clauses; ++j) {
        if ((((float)fast_rand()) / ((float)FAST_RAND_MAX) > update_p) || !active[j]) {
            continue;
        }
        unsigned int *state = ta_state + (size_t)j * chunks * bits;
        unsigned int *action = actions + (size_t)j * padded;
        const unsigned int output = outputs[j];
        /* A firing single patch still consumes the original selection draw. */
        if (output) {
            output_one_patches[0] = 0;
            (void)fast_rand();
        }
        if (!reuse && s > 1.0) {
            cb_initialize_random_streams(feedback_to_ta, literals, chunks, s);
        }
        int included = 0;
        if (output) {
            const unsigned int *masks = action;
            int count = chunks;
            if (sparse != NULL && sparse[j] <= 8) {
                masks = sparse + clauses + (size_t)j * 16;
                count = sparse[j];
            }
            for (int k = 0; k < count; ++k) {
                included += __builtin_popcount(masks[k]);
            }
        }
        if (output && included <= max_included) {
            for (int k = 0; k < chunks; ++k) {
                unsigned int inc = literal_active[k] & Xi[k];
                if (boost != 1) inc &= ~feedback_to_ta[k];
                cb_inc(state + (size_t)k * bits, inc, bits);
                unsigned int dec = literal_active[k] & ~Xi[k];
                if (s > 1.0) dec &= feedback_to_ta[k];
                cb_dec(state + (size_t)k * bits, dec, bits);
                action[k] = state[(size_t)k * bits + bits - 1];
            }
        } else {
            for (int k = 0; k < chunks; ++k) {
                unsigned int dec = literal_active[k];
                if (s > 1.0) dec &= feedback_to_ta[k];
                cb_dec(state + (size_t)k * bits, dec, bits);
                action[k] = state[(size_t)k * bits + bits - 1];
            }
        }
        action[chunks - 1] &= filter;
        cb_regression_refresh_sparse(action, chunks, sparse, clauses, j);
    }
}

static void cb_regression_cached_type_ii(
    unsigned int *ta_state, unsigned int *actions, int padded, unsigned int *sparse,
    unsigned int *output_one_patches, int clauses, int bits, int chunks,
    unsigned int filter, float update_p, unsigned int *active,
    unsigned int *literal_active, unsigned int *Xi, const unsigned int *outputs)
{
    for (int j = 0; j < clauses; ++j) {
        if ((((float)fast_rand()) / ((float)FAST_RAND_MAX) > update_p) || !active[j]) {
            continue;
        }
        if (!outputs[j]) continue;
        output_one_patches[0] = 0;
        (void)fast_rand();
        unsigned int *state = ta_state + (size_t)j * chunks * bits;
        unsigned int *action = actions + (size_t)j * padded;
        for (int k = 0; k < chunks; ++k) {
            cb_inc(state + (size_t)k * bits, literal_active[k] & ~Xi[k], bits);
            action[k] = state[(size_t)k * bits + bits - 1];
        }
        action[chunks - 1] &= filter;
        cb_regression_refresh_sparse(action, chunks, sparse, clauses, j);
    }
}

#ifdef CB_REGRESSION_AVX2
/* Enumerating eligible lanes in ascending order retains the scalar RNG order. */
__attribute__((target("avx2")))
static void cb_regression_weight_sparse(int *weights, int clauses,
    const unsigned int *outputs, float probability, const unsigned int *active,
    int increment)
{
    const __m256i zero = _mm256_setzero_si256();
    const __m256i ones = _mm256_set1_epi32(-1);
    const int floor = increment ? -1 : 1;
    const __m256i bound = _mm256_set1_epi32(floor);
    int j = 0;
    for (; j <= clauses - 8; j += 8) {
        const __m256i o = _mm256_loadu_si256((const __m256i *)(outputs + j));
        const __m256i a = _mm256_loadu_si256((const __m256i *)(active + j));
        const __m256i w = _mm256_loadu_si256((const __m256i *)(weights + j));
        __m256i excluded = _mm256_or_si256(_mm256_cmpeq_epi32(o, zero),
                                         _mm256_cmpeq_epi32(a, zero));
        excluded = _mm256_or_si256(excluded, _mm256_cmpeq_epi32(w, bound));
        unsigned int mask = (unsigned int)_mm256_movemask_ps(
            _mm256_castsi256_ps(_mm256_xor_si256(excluded, ones)));
        if (mask == 255U) {
            for (int k = 0; k < 8; ++k) {
                if ((float)fast_rand() / (float)FAST_RAND_MAX <= probability) {
                    if (increment) ++weights[j + k];
                    else --weights[j + k];
                }
            }
            continue;
        }
        while (mask) {
            const int clause = j + __builtin_ctz(mask);
            if ((float)fast_rand() / (float)FAST_RAND_MAX <= probability) {
                if (increment) ++weights[clause];
                else --weights[clause];
            }
            mask &= mask - 1U;
        }
    }
    for (; j < clauses; ++j) {
        if (active[j] && outputs[j] && weights[j] != floor
                && (float)fast_rand() / (float)FAST_RAND_MAX <= probability) {
            if (increment) ++weights[j];
            else --weights[j];
        }
    }
}

static int cb_regression_weight_aliases(const int *weights,
    const unsigned int *other, size_t bytes)
{
    const uintptr_t a = (uintptr_t)weights, b = (uintptr_t)other;
    return a <= b ? b - a < bytes : a - b < bytes;
}
#endif

static int cb_regression_fit_single(
    unsigned int *ta_state, unsigned int *feedback, unsigned int *output_one_patches,
    int clauses, int literals, int bits, unsigned int *encoded_X, int *encoded_Y,
    int *weights, unsigned int *active, unsigned int *literal_active,
    unsigned int *order, int rows, int T, unsigned int weighted, float s,
    unsigned int boost, unsigned int reuse, unsigned int max_included,
    unsigned int *outputs, int *predictions)
{
    const int chunks = (literals - 1) / 32 + 1;
    const int padded = (chunks + 7) / 8 * 8;
    const unsigned int filter = literals % 32 ? (1U << (literals % 32)) - 1U : ~0U;
    int use_avx2 = 0;
#ifdef CB_REGRESSION_AVX2
    use_avx2 = __builtin_cpu_supports("avx2") != 0;
#endif
    const size_t limit = (64U * 1024U * 1024U) / sizeof(unsigned int);
    const size_t size = ((size_t)clauses + 1) * padded;
    if (size > limit) return 0;
    size_t sparse_size = use_avx2 && chunks > 8 ? (size_t)clauses * 17 : 0;
    if (sparse_size > limit - size) sparse_size = 0;
    unsigned int *actions = calloc(size + sparse_size, sizeof(unsigned int));
    if (actions == NULL && sparse_size) {
        sparse_size = 0;
        actions = calloc(size, sizeof(unsigned int));
    }
    if (actions == NULL) return 0;
    unsigned int *missing = actions + (size_t)clauses * padded;
    unsigned int *sparse = sparse_size ? actions + size : NULL;
#ifdef CB_REGRESSION_AVX2
    const size_t weight_bytes = (size_t)clauses * sizeof(int);
    const int vector_weights = use_avx2 && clauses >= 128
        && !cb_regression_weight_aliases(weights, active, weight_bytes)
        && !cb_regression_weight_aliases(weights, outputs, weight_bytes);
#endif
    for (int j = 0; j < clauses; ++j) {
        for (int k = 0; k < chunks; ++k) {
            actions[(size_t)j * padded + k] = ta_state[((size_t)j * chunks + k) * bits + bits - 1];
        }
        actions[(size_t)j * padded + chunks - 1] &= filter;
        cb_regression_refresh_sparse(actions + (size_t)j * padded, chunks, sparse, clauses, j);
    }
    unsigned int (*score)(const unsigned int *, int, int, int, const unsigned int *,
        const unsigned int *, const unsigned int *, const int *, unsigned int *)
        = cb_regression_cached_sum_scalar;
#ifdef CB_REGRESSION_AVX2
    if (use_avx2) score = cb_regression_cached_sum_avx2;
#endif
    for (int row = 0; row < rows; ++row) {
        const unsigned int e = order[row];
        unsigned int *Xi = encoded_X + (size_t)e * chunks;
        for (int k = 0; k < chunks; ++k) missing[k] = ~Xi[k] & literal_active[k];
        const unsigned int sum = score(actions, clauses, chunks, padded, sparse, missing,
                                       active, weights, outputs);
        int prediction;
        memcpy(&prediction, &sum, sizeof(sum));
        prediction = prediction < 0 ? 0 : prediction > T ? T : prediction;
        predictions[0] = prediction;
        const double error = (double)prediction - (double)encoded_Y[e];
        const double relative_error = error / T;
        const float update_p = (float)(relative_error * relative_error);
        if (prediction < encoded_Y[e]) {
            cb_regression_cached_type_i(ta_state, actions, padded, sparse, feedback,
                output_one_patches, clauses, literals, bits, chunks, filter,
                update_p, s, boost, reuse, max_included, active, literal_active, Xi, outputs);
            if (weighted) {
#ifdef CB_REGRESSION_AVX2
                if (vector_weights) {
                    cb_regression_weight_sparse(weights, clauses, outputs, update_p, active, 1);
                } else
#endif
                wb_increment(weights, clauses, outputs, update_p, active, 0);
            }
        } else if (prediction > encoded_Y[e]) {
            cb_regression_cached_type_ii(ta_state, actions, padded, sparse, output_one_patches,
                clauses, bits, chunks, filter, update_p, active, literal_active, Xi, outputs);
            if (weighted) {
#ifdef CB_REGRESSION_AVX2
                if (vector_weights) {
                    cb_regression_weight_sparse(weights, clauses, outputs, update_p, active, 0);
                } else
#endif
                wb_decrement(weights, clauses, outputs, update_p, active, 0);
            }
        }
    }
    free(actions);
    return 1;
}

void cb_fit_regression(
    unsigned int *ta_state,
    unsigned int *feedback_to_ta,
    unsigned int *output_one_patches,
    int number_of_clauses,
    int number_of_literals,
    int number_of_state_bits,
    int number_of_patches,
    unsigned int *encoded_X,
    int *encoded_Y,
    int *clause_weights,
    unsigned int *clause_active,
    unsigned int *literal_active,
    unsigned int *sample_order,
    int number_of_examples,
    int T,
    unsigned int weighted_clauses,
    float s,
    unsigned int boost_true_positive_feedback,
    unsigned int reuse_random_feedback,
    unsigned int max_included_literals,
    int batch_size,
    unsigned int *clause_output_batch,
    int *predictions
)
{
    if (number_of_patches == 1 && batch_size == 1
            && cb_regression_fit_single(ta_state, feedback_to_ta, output_one_patches,
                number_of_clauses, number_of_literals, number_of_state_bits,
                encoded_X, encoded_Y, clause_weights, clause_active, literal_active,
                sample_order, number_of_examples, T, weighted_clauses, s,
                boost_true_positive_feedback, reuse_random_feedback,
                max_included_literals, clause_output_batch, predictions)) {
        return;
    }

    const int chunks = (number_of_literals - 1) / 32 + 1;
    const size_t stride = (size_t)chunks * number_of_patches;
    const unsigned int filter = number_of_literals % 32
        ? (1U << (number_of_literals % 32)) - 1U : ~0U;
    unsigned int *scratch = batch_size > 1
        ? malloc((size_t)chunks * 2 * sizeof(unsigned int)) : NULL;
    for (int start = 0; start < number_of_examples;) {
        const int count = number_of_examples - start < batch_size
            ? number_of_examples - start : batch_size;
        /* Freeze clause outputs and predictions before applying batch feedback. */
        if (scratch != NULL) {
            cb_regression_outputs_batch(ta_state, number_of_clauses, chunks,
                number_of_state_bits, number_of_patches, filter, literal_active,
                encoded_X, sample_order + start, count, clause_output_batch,
                clause_weights, clause_active, predictions, scratch);
        }
        for (int b = 0; b < count; ++b) {
            if (scratch != NULL) {
                predictions[b] = predictions[b] < 0 ? 0 : predictions[b] > T ? T : predictions[b];
                continue;
            }
            unsigned int *output = clause_output_batch + (size_t)b * number_of_clauses;
            unsigned int *Xi = encoded_X + (size_t)sample_order[start + b] * stride;
            cb_calculate_clause_outputs_update(ta_state, number_of_clauses,
                number_of_literals, number_of_state_bits, number_of_patches,
                output, literal_active, Xi);
            unsigned int sum = 0;
            for (int j = 0; j < number_of_clauses; ++j) {
                sum += clause_active[j] * (unsigned int)clause_weights[j] * output[j];
            }
            int prediction;
            memcpy(&prediction, &sum, sizeof(sum));
            predictions[b] = prediction < 0 ? 0 : prediction > T ? T : prediction;
        }
        for (int b = 0; b < count; ++b) {
            const unsigned int e = sample_order[start + b];
            const int prediction = predictions[b];
            unsigned int *Xi = encoded_X + (size_t)e * stride;
            unsigned int *output = clause_output_batch + (size_t)b * number_of_clauses;
            /* Python computes in double, then CFFI converts the result to float. */
            const double error = (double)prediction - (double)encoded_Y[e];
            const double relative_error = error / T;
            const float update_p = (float)(relative_error * relative_error);
            if (prediction < encoded_Y[e]) {
                cb_type_i_feedback(ta_state, feedback_to_ta, output_one_patches,
                    number_of_clauses, number_of_literals, number_of_state_bits,
                    number_of_patches, update_p, s, boost_true_positive_feedback,
                    reuse_random_feedback, max_included_literals,
                    clause_active, literal_active, Xi);
                if (weighted_clauses) {
                    wb_increment(clause_weights, number_of_clauses, output, update_p,
                                 clause_active, 0);
                }
            } else if (prediction > encoded_Y[e]) {
                cb_type_ii_feedback(ta_state, output_one_patches,
                    number_of_clauses, number_of_literals, number_of_state_bits,
                    number_of_patches, update_p, clause_active, literal_active, Xi);
                if (weighted_clauses) {
                    wb_decrement(clause_weights, number_of_clauses, output, update_p,
                                 clause_active, 0);
                }
            }
        }
        start += count;
    }
    free(scratch);
}
