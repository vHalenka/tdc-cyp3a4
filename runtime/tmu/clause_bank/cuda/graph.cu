/* Graph-specific operations around the resident TMU Tensor matcher.
 * Node outputs are row-major. Tensor matcher outputs are clause-major.
 * Edges use global node offsets; their types rotate the clause hypervector.
 */
#ifdef GRAPH_RNG_XORWOW
#include <curand_kernel.h>
typedef curandStateXORWOW_t GraphRandom;
#else
typedef unsigned GraphRandom;
#endif
#ifdef __CUDACC__
#define GRAPH_DEVICE_INLINE __forceinline__
#else
#define GRAPH_DEVICE_INLINE inline
#endif

extern "C" {
__device__ unsigned graph_rng_bytes = sizeof(GraphRandom);

__device__ unsigned graph_init_random(unsigned value)
{
    value ^= value >> 16; value *= 0x7feb352du;
    value ^= value >> 15; value *= 0x846ca68bu;
    value ^= value >> 16;
    return value ? value : 1u;
}

__global__ void graph_init_weights(int *weights, int count, unsigned seed)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) weights[i] = (graph_init_random(seed ^ (unsigned)i) & 1u) ? 1 : -1;
}

__global__ void graph_init_rng(GraphRandom *states, int count, unsigned seed)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
#ifdef GRAPH_RNG_XORWOW
        // curand_init does not initialize structure padding; checkpoints include it.
        volatile unsigned char *raw = (volatile unsigned char *)&states[i];
        for (unsigned byte=0; byte<sizeof(GraphRandom); ++byte) raw[byte]=0;
        curand_init((unsigned long long)seed, (unsigned long long)i, 0, &states[i]);
#else
        states[i] = graph_init_random(seed ^ (unsigned)i ^ 0x68bc21ebu);
#endif
    }
}

__global__ void graph_init_rng_seeds(GraphRandom *states,const unsigned *seeds,int count)
{
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
#ifdef GRAPH_RNG_XORWOW
    volatile unsigned char *raw=(volatile unsigned char *)&states[i];
    for(unsigned byte=0;byte<sizeof(GraphRandom);++byte)raw[byte]=0;
    curand_init((unsigned long long)seeds[i],(unsigned long long)i,0,&states[i]);
#else
    states[i]=graph_init_random(seeds[i] ^ (unsigned)i ^ 0x68bc21ebu);
#endif
}

__global__ void graph_set_ta_state(unsigned *state, int chunks, int bits,
                                   int clause, int literal, int value)
{
    if (blockIdx.x || threadIdx.x) return;
    unsigned mask = 1u << (literal % 32);
    unsigned long long offset = ((unsigned long long)clause * chunks + literal / 32) * bits;
    for (int bit = 0; bit < bits; ++bit) {
        unsigned word = state[offset + bit] & ~mask;
        state[offset + bit] = word | ((value & (1u << bit)) ? mask : 0u);
    }
}

__global__ void graph_get_ta_state(const unsigned *state, unsigned *result,
                                   int chunks, int bits, int clause, int literal)
{
    if (blockIdx.x || threadIdx.x) return;
    unsigned value = 0;
    unsigned long long offset = ((unsigned long long)clause * chunks + literal / 32) * bits;
    for (int bit = 0; bit < bits; ++bit)
        value |= ((state[offset + bit] >> (literal % 32)) & 1u) << bit;
    *result = value;
}

__global__ void graph_decode_ta_states(const unsigned *state, unsigned *result,
    int clauses, int literals, int chunks, int bits, int actions)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned long long)clauses * literals) return;
    int clause = i / literals, literal = i % literals;
    unsigned long long offset = ((unsigned long long)clause * chunks + literal / 32) * bits;
    unsigned value = 0;
    if (actions) value = (state[offset + bits - 1] >> (literal % 32)) & 1u;
    else for (int bit = 0; bit < bits; ++bit)
        value |= ((state[offset + bit] >> (literal % 32)) & 1u) << bit;
    result[i] = value;
}

__global__ void graph_symbol_counts(const unsigned *state, const unsigned *vectors,
    double *result, int clauses, int symbols, int vector_bits, int width,
    int chunks, int state_bits, int edge_types)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned long long)edge_types * clauses * 2 * symbols) return;
    int column = i % (2 * symbols), symbol = column % symbols;
    int clause = (i / (2 * symbols)) % clauses;
    int edge = i / ((unsigned long long)2 * symbols * clauses);
    int sign = column / symbols;
    int count = 0;
    const unsigned *vector = vectors + (unsigned long long)symbol * vector_bits;
    for (int j = 0; j < vector_bits; ++j) {
        bool duplicate = false;
        for (int k = 0; k < j; ++k) duplicate |= vector[k] == vector[j];
        if (duplicate) continue;
        unsigned literal = (vector[j] + edge) % width + sign * width;
        unsigned long long offset = ((unsigned long long)clause * chunks + literal / 32) * state_bits;
        count += (state[offset + state_bits - 1] >> (literal % 32)) & 1u;
    }
    result[i] = count;
}

__global__ void graph_init_hypervectors(unsigned *vectors, int clauses, int size,
    int bits, int encoding, int edges, int prime, unsigned seed)
{
    int clause = blockIdx.x * blockDim.x + threadIdx.x;
    if (clause >= clauses) return;
    unsigned *row = vectors + (unsigned long long)clause * bits;
    if (encoding == 1) { row[0] = clause * edges; return; }
    if (encoding == 2) { row[0] = clause % size; row[1] = prime - clause % prime; return; }
    unsigned random = graph_init_random(seed ^ (unsigned)clause ^ 0xa511e9b3u);
    for (int j = 0; j < bits; ++j) {
        unsigned candidate = 0;
        int attempts = 0;
        bool duplicate;
        do {
            if (attempts++ < 64) {
                random = graph_init_random(random + 0x9e3779b9u);
                candidate = random % size;
            } else candidate = (candidate + 1u) % size;
            duplicate = false;
            for (int k = 0; k < j; ++k) duplicate |= row[k] == candidate;
        } while (duplicate);
        row[j] = candidate;
    }
}

__device__ GRAPH_DEVICE_INLINE unsigned graph_low_mask(long long bits)
{
    return bits<=0?0u:bits>=32?0xffffffffu:((1u<<(unsigned)bits)-1u);
}

__device__ GRAPH_DEVICE_INLINE unsigned graph_negative_word(int word,int width)
{
    long long first=(long long)word*32;
    return graph_low_mask(2ll*width-first)&~graph_low_mask((long long)width-first);
}

// Initialize the negative literals before scattering node properties.
__global__ void graph_initialize_properties(unsigned int *packed,
    int nodes, int width, int chunks)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned long long)nodes * chunks) return;
    int word = i % chunks;
    packed[i]=graph_negative_word(word,width);
}

// Each property can share nodes and bits with other properties.
__global__ void graph_pack_properties(const unsigned int *property_nodes,
    const unsigned int *property_symbols, const unsigned int *hypervectors,
    unsigned int *packed, int properties, int bits, int width, int chunks)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned long long)properties * bits) return;
    unsigned property = i / bits, bit = i % bits;
    unsigned literal = hypervectors[(unsigned long long)property_symbols[property] * bits + bit];
    unsigned int *row = packed + (unsigned long long)property_nodes[property] * chunks;
    atomicOr(row + literal / 32, 1u << (literal % 32));
    literal += width;
    atomicAnd(row + literal / 32, ~(1u << (literal % 32)));
}

// Convert validated per-node CSR edges to the global endpoints used by message passing.
__global__ void graph_build_topology(const int *offsets,
    const unsigned int *edge_index, const unsigned int *degrees,
    const unsigned int *edges, int *sources, int *destinations,
    unsigned int *edge_types, int nodes, int graphs)
{
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= nodes) return;
    // Upper bound handles repeated offsets belonging to empty graphs.
    int lo = 0, hi = graphs;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (offsets[mid + 1] <= node) lo = mid + 1;
        else hi = mid;
    }
    unsigned int start = edge_index[node];
    for (unsigned int j = 0; j < degrees[node]; ++j) {
        unsigned int edge = start + j;
        sources[edge] = node;
        destinations[edge] = offsets[lo] + (int)edges[2ull * edge];
        edge_types[edge] = edges[2ull * edge + 1];
    }
}

// Copy one graph into a new batch, rebasing CSR and global endpoints.
__global__ void graph_copy_graph(const unsigned *in_x, const unsigned *in_types,
    const unsigned *in_degrees, const unsigned *in_index, const unsigned *in_edges,
    unsigned *out_x, unsigned *out_types, unsigned *out_degrees, unsigned *out_index,
    unsigned *out_edges, int *out_sources, int *out_destinations, unsigned *out_edge_types,
    int count, int chunks, int old_node, int new_node, int old_edge, int new_edge)
{
    int local = blockIdx.x * blockDim.x + threadIdx.x;
    if (local >= count) return;
    int from = old_node + local, to = new_node + local;
    for (int i = 0; i < chunks; ++i) out_x[(unsigned long long)to * chunks + i] = in_x[(unsigned long long)from * chunks + i];
    out_types[to] = in_types[from];
    unsigned degree = in_degrees[from];
    out_degrees[to] = degree;
    unsigned start = in_index[from], target = new_edge + start - old_edge;
    out_index[to] = target;
    for (unsigned j = 0; j < degree; ++j) {
        unsigned dst = in_edges[2ull * (start + j)], type = in_edges[2ull * (start + j) + 1];
        out_edges[2ull * (target + j)] = dst;
        out_edges[2ull * (target + j) + 1] = type;
        out_sources[target + j] = to;
        out_destinations[target + j] = new_node + dst;
        out_edge_types[target + j] = type;
    }
}

__global__ void graph_gate_nodes(const unsigned char *matched,
    const unsigned int *types, const unsigned char *previous,
    unsigned char *output, int *scores, int nodes, int clauses,
    int type_count, int first)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned long long)nodes * clauses) return;
    int node = i / clauses, clause = i % clauses;
    bool eligible = types[node] == (unsigned)(clause % type_count);
    bool fired = matched[(unsigned long long)clause * nodes + node] && eligible;
    if (!first) fired = fired && previous[i];
    output[i] = (unsigned char)fired;
    if (first) scores[i] = fired ? 1 : 0;
}

// Transpose the clause-major matcher output through a padded shared tile.
// Both global reads and node-major writes are contiguous within a warp.
__global__ void graph_gate_nodes_tiled(const unsigned char *matched,
    const unsigned int *types,const unsigned char *previous,
    unsigned char *output,int *scores,int nodes,int clauses,int type_count,int first)
{
#ifdef __CUDACC__
    __shared__ unsigned char tile[32][33];
    int node_tiles=(nodes+31)/32;
    if(!node_tiles)return;
    int node_base=(blockIdx.x%node_tiles)*32;
    int clause_base=(blockIdx.x/node_tiles)*32;
    int x=threadIdx.x&31,y=threadIdx.x>>5;
    for(int j=y;j<32;j+=8){
        int clause=clause_base+j,node=node_base+x;
        tile[j][x]=(node<nodes && clause<clauses) ? matched[(unsigned long long)clause*nodes+node] : 0;
    }
    __syncthreads();
    for(int j=y;j<32;j+=8){
        int node=node_base+j,clause=clause_base+x;
        if(node<nodes && clause<clauses){
            unsigned long long i=(unsigned long long)node*clauses+clause;
            bool fired=tile[x][j] && types[node]==(unsigned)(clause%type_count);
            if(!first)fired=fired && previous[i];
            output[i]=(unsigned char)fired;
            if(first)scores[i]=fired ? 1 : 0;
        }
    }
#else
    // Serial CPU boundary oracle: distribute the same work without shared state.
    unsigned long long i=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
    unsigned long long stride=(unsigned long long)((nodes+31)/32)*((clauses+31)/32)*256;
    for(;i<(unsigned long long)nodes*clauses;i+=stride){
        int node=i/clauses,clause=i%clauses;
        bool fired=matched[(unsigned long long)clause*nodes+node] && types[node]==(unsigned)(clause%type_count);
        if(!first)fired=fired && previous[i];
        output[i]=(unsigned char)fired;
        if(first)scores[i]=fired ? 1 : 0;
    }
#endif
}

__device__ GRAPH_DEVICE_INLINE bool graph_fuzzy_emits(const unsigned *masks,
    const unsigned *input, int chunks, int allowed)
{
    int failures = 0;
    for (int k = 0; k < chunks && failures <= allowed; ++k)
        failures += __popc(masks[k] & ~input[k]);
    return failures <= allowed;
}

__global__ void graph_fuzzy_nodes(const unsigned int *X,
    const unsigned int *masks, const int *counts,
    const unsigned int *types, unsigned char *output, int *scores,
    int nodes, int clauses, int chunks, int type_count, int LF,
    int threshold)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned long long)nodes * clauses) return;
    int node = i / clauses, clause = i % clauses;
    int fails = 0;
    for (int k = 0; k < chunks; ++k) {
        unsigned mask = masks[(unsigned long long)clause * chunks + k];
        fails += __popc(mask & ~X[(unsigned long long)node * chunks + k]);
    }
    int includes = counts[clause];
    int initial = includes == 0 || includes >= LF ? LF : includes;
    int score = max(0, initial - fails);
    bool fired = types[node] == (unsigned)(clause % type_count) && score >= threshold;
    output[i] = (unsigned char)fired;
    scores[i] = types[node] == (unsigned)(clause % type_count) ? score : 0;
}

__global__ void graph_prepare_messages(unsigned int *messages,
    int nodes, int message_size, int chunks)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned long long)nodes * chunks) return;
    int word = i % chunks;
    messages[i]=graph_negative_word(word,message_size);
}

__device__ GRAPH_DEVICE_INLINE void graph_set_positive_message(unsigned *row,unsigned literal,int width)
{
    atomicOr(row + literal / 32, 1u << (literal % 32));
    literal += width;
    atomicAnd(row + literal / 32, ~(1u << (literal % 32)));
}

__global__ void graph_exchange_boolean(const unsigned char *output,
    const unsigned int *hypervectors, const int *sources,
    const int *destinations, const unsigned int *edge_types,
    unsigned int *messages, int edges, int clauses, int message_bits,
    int message_size, int chunks, int node_base)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)edges * clauses * message_bits;
    if (i >= total) return;
    int bit = i % message_bits;
    unsigned long long item = i / message_bits;
    int clause = item % clauses, edge = item / clauses;
    int source = sources[edge] - node_base, destination = destinations[edge] - node_base;
    if (!output[(unsigned long long)source * clauses + clause]) return;
    unsigned literal = (hypervectors[clause * message_bits + bit] + edge_types[edge]) % message_size;
    unsigned int *row = messages + (unsigned long long)destination * chunks;
    graph_set_positive_message(row,literal,message_size);
}

// Vote-density messages preserve every lower-strength prefix. Clause-specific
// odd rotations add message bits procedurally, without host random draws.
__global__ void graph_exchange_density(const unsigned char *output,
    const int *scores, const unsigned int *hypervectors, const int *sources,
    const int *destinations, const unsigned int *edge_types,
    unsigned int *messages, int edges, int clauses, int message_bits,
    int message_size, int chunks, int levels, int node_base)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)edges * clauses * message_bits * levels;
    if (i >= total) return;
    int level = i % levels;
    unsigned long long item = i / levels;
    int bit = item % message_bits;
    item /= message_bits;
    int clause = item % clauses, edge = item / clauses;
    int source = sources[edge] - node_base, destination = destinations[edge] - node_base;
    unsigned long long at = (unsigned long long)source * clauses + clause;
    if (!output[at] || scores[at] <= level) return;
    unsigned literal = ((unsigned long long)hypervectors[clause * message_bits + bit]
        + edge_types[edge] + (2ull * clause + 1) * level) % message_size;
    unsigned int *row = messages + (unsigned long long)destination * chunks;
    atomicOr(row + literal / 32, 1u << (literal % 32));
    literal += message_size;
    atomicAnd(row + literal / 32, ~(1u << (literal % 32)));
}

// Experimental alternatives. They are not selected by the production path.
__global__ void graph_exchange_destination_candidate(const unsigned char *output,
    const unsigned *vectors, const int *incoming_offsets, const int *incoming_sources,
    const unsigned *incoming_types, unsigned *messages, int nodes, int clauses,
    int bits, int width, int chunks, int node_base)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned long long)nodes * chunks) return;
    int node = i / chunks, word = i % chunks;
    unsigned packed = 0;
    for (int p = 0; p < 32; ++p) {
        int literal = word * 32 + p;
        if (literal >= width && literal < 2 * width) packed |= 1u << p;
    }
    for (int e = incoming_offsets[node]; e < incoming_offsets[node + 1]; ++e) {
        int source = incoming_sources[e] - node_base;
        for (int clause = 0; clause < clauses; ++clause) {
            if (!output[(unsigned long long)source * clauses + clause]) continue;
            for (int bit = 0; bit < bits; ++bit) {
                unsigned literal = (vectors[(unsigned long long)clause * bits + bit] + incoming_types[e]) % width;
                if (literal / 32 == (unsigned)word) packed |= 1u << (literal % 32);
                literal += width;
                if (literal / 32 == (unsigned)word) packed &= ~(1u << (literal % 32));
            }
        }
    }
    messages[i] = packed;
}

__global__ void graph_source_messages_candidate(const unsigned char *output,
    const unsigned *vectors, unsigned *source_messages, int nodes, int clauses,
    int types, int bits, int width, int positive_chunks)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned long long)nodes * types * positive_chunks) return;
    int word = i % positive_chunks, type = (i / positive_chunks) % types;
    int node = i / ((unsigned long long)types * positive_chunks);
    unsigned packed = 0;
    for (int clause = 0; clause < clauses; ++clause) {
        if (!output[(unsigned long long)node * clauses + clause]) continue;
        for (int bit = 0; bit < bits; ++bit) {
            unsigned literal = (vectors[(unsigned long long)clause * bits + bit] + type) % width;
            if (literal / 32 == (unsigned)word) packed |= 1u << (literal % 32);
        }
    }
    source_messages[i] = packed;
}

__global__ void graph_distribute_source_candidate(const unsigned *source_messages,
    const int *incoming_offsets, const int *incoming_sources, const unsigned *incoming_types,
    unsigned *messages, int nodes, int types, int width, int chunks,
    int positive_chunks, int node_base)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned long long)nodes * chunks) return;
    int node = i / chunks, word = i % chunks;
    unsigned packed = 0;
    for (int p = 0; p < 32; ++p) {
        int literal = word * 32 + p;
        if (literal >= 2 * width) break;
        bool positive = literal < width;
        int bit = positive ? literal : literal - width;
        bool present = false;
        for (int e = incoming_offsets[node]; e < incoming_offsets[node + 1]; ++e) {
            int source = incoming_sources[e] - node_base;
            unsigned long long offset = ((unsigned long long)source * types + incoming_types[e]) * positive_chunks + bit / 32;
            if (source_messages[offset] & (1u << (bit % 32))) { present = true; break; }
        }
        if (positive == present) packed |= 1u << p;
    }
    messages[i] = packed;
}

__global__ void graph_compact_active_candidate(const unsigned char *output,
    int *active, int *counts, int nodes, int clauses)
{
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= nodes) return;
    int count = 0;
    for (int clause = 0; clause < clauses; ++clause)
        if (output[(unsigned long long)node * clauses + clause])
            active[(unsigned long long)node * clauses + count++] = clause;
    counts[node] = count;
}

__global__ void graph_exchange_sparse_candidate(const int *active, const int *counts,
    const unsigned *vectors, const int *sources, const int *destinations,
    const unsigned *edge_types, unsigned *messages, int edges, int clauses,
    int bits, int width, int chunks, int node_base)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned long long)edges * clauses) return;
    int edge = i / clauses, slot = i % clauses, source = sources[edge] - node_base;
    if (slot >= counts[source]) return;
    int clause = active[(unsigned long long)source * clauses + slot];
    unsigned *row = messages + (unsigned long long)(destinations[edge] - node_base) * chunks;
    for (int bit = 0; bit < bits; ++bit) {
        unsigned literal = (vectors[(unsigned long long)clause * bits + bit] + edge_types[edge]) % width;
        atomicOr(row + literal / 32, 1u << (literal % 32));
        literal += width;
        atomicAnd(row + literal / 32, ~(1u << (literal % 32)));
    }
}

// Tensor Core formulation: a code matches the packed inactive-clause row iff
// no firing clause carries that code. Matrix outputs are inverted on gather.
__global__ void graph_matrix_pack_inactive_candidate(const unsigned char *output,
    unsigned *inactive, int nodes, int clauses, int clause_chunks)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned long long)nodes * clause_chunks) return;
    int node = i / clause_chunks, chunk = i % clause_chunks;
    unsigned packed = 0;
    for (int bit = 0; bit < 32; ++bit) {
        int clause = chunk * 32 + bit;
        if (clause < clauses && !output[(unsigned long long)node * clauses + clause]) packed |= 1u << bit;
    }
    inactive[i] = packed;
}

__global__ void graph_matrix_codes_candidate(const unsigned *vectors, unsigned *masks,
    int clauses, int types, int bits, int width, int clause_chunks)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned long long)types * width * clause_chunks) return;
    int chunk = i % clause_chunks, code = i / clause_chunks;
    int type = code / width, message_bit = code % width;
    unsigned packed = 0;
    for (int bit = 0; bit < 32; ++bit) {
        int clause = chunk * 32 + bit;
        if (clause >= clauses) break;
        for (int k = 0; k < bits; ++k) {
            if ((vectors[(unsigned long long)clause * bits + k] + type) % width == (unsigned)message_bit) {
                packed |= 1u << bit;
                break;
            }
        }
    }
    masks[i] = packed;
}

__global__ void graph_matrix_counts_candidate(const unsigned *masks, int *counts,
    int codes, int clause_chunks)
{
    int code = blockIdx.x * blockDim.x + threadIdx.x;
    if (code >= codes) return;
    int count = 0;
    for (int chunk = 0; chunk < clause_chunks; ++chunk)
        count += __popc(masks[(unsigned long long)code * clause_chunks + chunk]);
    counts[code] = count;
}

__global__ void graph_matrix_distribute_candidate(const unsigned char *matched,
    const int *incoming_offsets, const int *incoming_sources, const unsigned *incoming_types,
    unsigned *messages, int nodes, int width, int chunks, int node_base)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned long long)nodes * chunks) return;
    int node = i / chunks, word = i % chunks;
    unsigned packed = 0;
    for (int p = 0; p < 32; ++p) {
        int literal = word * 32 + p;
        if (literal >= 2 * width) break;
        bool positive = literal < width;
        int bit = positive ? literal : literal - width;
        bool present = false;
        for (int edge = incoming_offsets[node]; edge < incoming_offsets[node + 1]; ++edge) {
            int source = incoming_sources[edge] - node_base;
            unsigned long long code = (unsigned long long)incoming_types[edge] * width + bit;
            if (!matched[code * nodes + source]) { present = true; break; }
        }
        if (positive == present) packed |= 1u << p;
    }
    messages[i] = packed;
}

// A maximum reaches a positive threshold iff any contributor reaches it.
// Emit only such contributors, directly into the packed Boolean message.
__global__ void graph_exchange_weighted_threshold(const unsigned char *output,
    const int *scores, const unsigned int *hypervectors,
    const int *sources, const int *destinations,
    const unsigned int *edge_types, unsigned *messages,
    int edges, int clauses, int message_bits, int message_size, int chunks,
    int threshold, int node_base)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)edges * clauses * message_bits;
    if (i >= total) return;
    int bit = i % message_bits;
    unsigned long long item = i / message_bits;
    int clause = item % clauses, edge = item / clauses;
    int source = sources[edge] - node_base, destination = destinations[edge] - node_base;
    unsigned long long source_item = (unsigned long long)source * clauses + clause;
    if (!output[source_item] || scores[source_item] < threshold) return;
    unsigned literal = (hypervectors[clause * message_bits + bit] + edge_types[edge]) % message_size;
    unsigned *row = messages + (unsigned long long)destination * chunks;
    graph_set_positive_message(row,literal,message_size);
}

__global__ void graph_exchange_weighted(const unsigned char *output,
    const int *scores, const unsigned int *hypervectors,
    const int *sources, const int *destinations,
    const unsigned int *edge_types, int *strengths,
    int edges, int clauses, int message_bits, int message_size, int LF, int node_base)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)edges * clauses * message_bits;
    if (i >= total) return;
    int bit = i % message_bits;
    unsigned long long item = i / message_bits;
    int clause = item % clauses, edge = item / clauses;
    int source = sources[edge] - node_base, destination = destinations[edge] - node_base;
    unsigned long long source_item = (unsigned long long)source * clauses + clause;
    if (!output[source_item]) return;
    unsigned literal = (hypervectors[clause * message_bits + bit] + edge_types[edge]) % message_size;
    int strength = min(scores[source_item], LF);
    atomicMax(strengths + (unsigned long long)destination * message_size + literal, strength);
}

__global__ void graph_pack_weighted(const int *strengths,
    unsigned int *messages, int nodes, int message_size, int chunks,
    int threshold)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned long long)nodes * chunks) return;
    int node = i / chunks, word = i % chunks;
    unsigned bits = 0u;
    for (int p = 0; p < 32; ++p) {
        int literal = word * 32 + p;
        if (literal >= 2 * message_size) break;
        bool positive = literal < message_size;
        int bit = positive ? literal : literal - message_size;
        bool present = strengths[(unsigned long long)node * message_size + bit] >= threshold;
        if (positive == present) bits |= 1u << p;
    }
    messages[i] = bits;
}

__global__ void graph_aggregate(const unsigned char *output,
    const int *scores, const int *offsets, int *clauses_out,
    int graphs, int clauses, int fuzzy, int aggregation, int node_base)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned long long)graphs * clauses) return;
    int graph = graphs == 1 ? 0 : i / clauses;
    int clause = graphs == 1 ? (int)i : i % clauses;
    int result = 0;
    for (int node = offsets[graph] - node_base; node < offsets[graph + 1] - node_base; ++node) {
        unsigned long long item = (unsigned long long)node * clauses + clause;
        if (!output[item]) continue;
        int value = fuzzy ? scores[item] : 1;
        if (aggregation == 0) { result = 1; break; }
        if (aggregation == 1) result += value;
        else result = max(result, value);
    }
    clauses_out[i] = result;
}

// A warp scans one clause's nodes. This is useful for large ragged graphs;
// small graphs retain the serial kernel so idle lanes do not add work.
__global__ void graph_aggregate_warp(const unsigned char *output,
    const int *scores, const int *offsets, int *clauses_out,
    int graphs, int clauses, int fuzzy, int aggregation, int node_base)
{
    unsigned long long linear=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
    unsigned long long i=linear/32;
    int lane=(int)(linear%32);
    if(i>=(unsigned long long)graphs*clauses)return;
    int graph=graphs==1 ? 0 : i/clauses;
    int clause=graphs==1 ? (int)i : i%clauses;
    int result=0;
#ifdef __CUDACC__
    int stride=32;
#else
    // The serial CPU boundary oracle executes lane zero's full reduction.
    if(lane)return;
    int stride=1;
#endif
    for(long long node=(long long)offsets[graph]-node_base+lane;
        node<(long long)offsets[graph+1]-node_base;node+=stride){
        unsigned long long item=(unsigned long long)node*clauses+clause;
        if(!output[item])continue;
        if(aggregation==0){result=1;break;}
        int value=fuzzy ? scores[item] : 1;
        if(aggregation==1)result+=value;else result=max(result,value);
    }
#ifdef __CUDACC__
    for(int delta=16;delta;delta/=2){
        int other=__shfl_down_sync(0xffffffffu,result,delta);
        if(aggregation==0)result|=other;
        else if(aggregation==1)result+=other;
        else result=max(result,other);
    }
#endif
    if(lane==0)clauses_out[i]=result;
}

__global__ void graph_argmax(const int *sums, int *predictions, int graphs, int classes)
{
    int graph = blockIdx.x * blockDim.x + threadIdx.x;
    if (graph >= graphs) return;
    int best = 0;
    for (int c = 1; c < classes; ++c)
        if (sums[graph * classes + c] > sums[graph * classes + best]) best = c;
    predictions[graph] = best;
}

__global__ void graph_threshold_outputs(const int *sums, unsigned *predictions, int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) predictions[i] = sums[i] >= 0;
}

__global__ void graph_encode_targets(const int *labels, int *targets, int count, int threshold)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) targets[i] = labels[i] ? threshold : -threshold;
}

__global__ void graph_pad_node_outputs(const unsigned char *nodes, const int *offsets,
    int *output, int graphs, int clauses, int max_nodes, int node_base)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned long long)graphs * clauses * max_nodes) return;
    int local = i % max_nodes;
    int clause = (i / max_nodes) % clauses;
    int graph = i / ((unsigned long long)max_nodes * clauses);
    int start = offsets[graph], end = offsets[graph + 1];
    output[i] = local < end - start ? nodes[(unsigned long long)(start - node_base + local) * clauses + clause] : 0;
}

#if defined(__CUDACC__) && !defined(GRAPH_PERSISTENT_CLAUSES)
// One block per graph. Each clause keeps its node bitmap in shared memory,
// alongside the single message layer reused throughout the graph.
__global__ void graph_predict_small(
    const unsigned *surface, const unsigned *types, const int *offsets,
    const unsigned *edge_offsets, const int *sources, const int *destinations,
    const unsigned *edge_types, const unsigned *hypervectors,
    const unsigned long long *mask_ptrs, const int *first_counts, const int *weights, int *result,
    int first, int clauses, int classes, int depth, int type_count,
    int input_chunks, int message_size, int message_bits, int sum_pool, int result_mode,
    int lf, int emit_threshold)
{
    int graph = first + blockIdx.x;
    int base = offsets[graph], nodes = offsets[graph + 1] - base;
    unsigned edge_begin = depth > 1 ? edge_offsets[graph] : 0;
    int edges = depth > 1 ? edge_offsets[graph + 1] - edge_begin : 0;
    int thread = threadIdx.x, stride = blockDim.x, lane = thread & 31;
    int message_chunks = (int)((2ll * message_size + 31) / 32);
    extern __shared__ unsigned graph_prediction_shared[];
    unsigned *firing = graph_prediction_shared;
    int *class_scores = (int *)(firing + clauses);
    unsigned *messages = firing + clauses + (result_mode == 1 ? classes : 0);
    const unsigned *input = surface + (unsigned long long)base * input_chunks;
    for (int d = 0; d < depth; ++d) {
        int chunks = d ? message_chunks : input_chunks;
        const unsigned *masks = (const unsigned *)mask_ptrs[d];
        bool fuzzy_input = !d && first_counts;
        for (int c = thread; c < clauses; c += stride) {
            int allowed = 0;
            if (fuzzy_input) {
                int includes = first_counts[c];
                allowed = (includes == 0 ? lf : min(includes, lf)) - emit_threshold;
            }
            unsigned active = d ? firing[c] : graph_low_mask(nodes);
            unsigned matched = 0;
            while (active) {
                int node = __ffs(active) - 1;
                bool hit = types[base + node] == (unsigned)(c % type_count);
                if (fuzzy_input)
                    hit = hit && graph_fuzzy_emits(masks + c * chunks, input + node * chunks, chunks, allowed);
                else
                    for (int k = 0; hit && k < chunks; ++k)
                        hit = (masks[c * chunks + k] & ~input[node * chunks + k]) == 0;
                if (hit) matched |= 1u << node;
                active &= active - 1;
            }
            firing[c] = matched;
        }
        __syncthreads();
        if (d + 1 == depth) break;
        for (int i = thread; i < nodes * message_chunks; i += stride)
            messages[i] = graph_negative_word(i % message_chunks, message_size);
        __syncthreads();
        for (int i = thread; i < edges * clauses; i += stride) {
            unsigned edge = edge_begin + i / clauses;
            int c = i % clauses;
            int source = sources[edge] - base;
            if (!(firing[c] & (1u << source))) continue;
            unsigned *destination = messages + (destinations[edge] - base) * message_chunks;
            unsigned type = edge_types[edge];
            for (int bit = 0; bit < message_bits; ++bit) {
                unsigned literal = (hypervectors[c * message_bits + bit] + type) % message_size;
                graph_set_positive_message(destination,literal,message_size);
            }
        }
        __syncthreads();
        input = messages;
    }

    // A warp computes each class vote. Signed int32 output retains the low
    // bits of the staged reduction, including when a vote exceeds INT_MAX.
    int warp = thread / 32, warps = stride / 32;
    for (int cls = warp; cls < classes; cls += warps) {
        unsigned sum = 0;
        for (int c = lane; c < clauses; c += 32) {
            unsigned strength = sum_pool ? __popc(firing[c]) : firing[c] != 0;
            sum += (unsigned)weights[(unsigned long long)cls * clauses + c] * strength;
        }
        for (int delta = 16; delta; delta >>= 1)
            sum += __shfl_down_sync(0xffffffffu, sum, delta);
        if (!lane) {
            if (result_mode == 1) class_scores[cls] = (int)sum;
            else result[(unsigned long long)blockIdx.x * classes + cls] =
                result_mode == 2 ? ((int)sum >= 0) : (int)sum;
        }
    }
    if (result_mode == 1) {
        __syncthreads();
        if (!thread) {
            int best = 0;
            for (int cls = 1; cls < classes; ++cls)
                if (class_scores[cls] > class_scores[best]) best = cls;
            result[blockIdx.x] = best;
        }
    }
}
#endif

__global__ void graph_class_sums(const int *clause_output,
    const int *weights, int *sums, int graphs, int classes, int clauses)
{
#ifdef __CUDACC__
    unsigned long long i = blockIdx.x;
    if (i >= (unsigned long long)graphs * classes) return;
    int graph = i / classes, cls = i % classes;
    long long sum = 0;
    for (int c = threadIdx.x; c < clauses; c += blockDim.x)
        sum += (long long)weights[(unsigned long long)cls * clauses + c]
             * clause_output[(unsigned long long)graph * clauses + c];
    for (int delta = 16; delta; delta >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, delta);
    __shared__ long long partial[4];
    if (!(threadIdx.x & 31)) partial[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        sum = threadIdx.x < 4 ? partial[threadIdx.x] : 0;
        for (int delta = 16; delta; delta >>= 1)
            sum += __shfl_down_sync(0xffffffffu, sum, delta);
        if (!threadIdx.x) sums[i] = (int)sum;
    }
#else
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned long long)graphs * classes) return;
    int graph = i / classes, cls = i % classes;
    long long sum = 0;
    for (int clause = 0; clause < clauses; ++clause) {
        sum += (long long)weights[(unsigned long long)cls * clauses + clause]
             * clause_output[(unsigned long long)graph * clauses + clause];
    }
    sums[i] = (int)sum;
#endif
}

__global__ void graph_add_counts(const int *source, int *target, int clauses)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < clauses) target[i] += source[i];
}


// A separate nonzero xorshift32 stream per clause keeps random decisions and
// masks resident. This is intentionally a different stream from NumPy/cuRAND.
__device__ unsigned graph_random(unsigned &state)
{
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

__device__ double graph_uniform(GraphRandom &state)
{
#ifdef GRAPH_RNG_XORWOW
    return (double)curand_uniform(&state);
#else
    return (double)graph_random(state) / 4294967296.0;
#endif
}

// Initial signed weights consume the same clause-local integer draws as
// upstream prepare. The resulting sampler phase is part of the model state.
__global__ void graph_init_reference_weights(GraphRandom *states,int *weights,int clauses,int classes)
{
    int c=blockIdx.x*blockDim.x+threadIdx.x;if(c>=clauses)return;
    GraphRandom random=states[c];
    for(int cls=0;cls<classes;++cls){
#ifdef GRAPH_RNG_XORWOW
        unsigned draw=curand(&random);
#else
        unsigned draw=graph_random(random);
#endif
        weights[(unsigned long long)cls*clauses+c]=1-2*(int)(draw%2u);
    }
    states[c]=random;
}

// A positive stride opts into padded clause-major graph-local storage.
__device__ GRAPH_DEVICE_INLINE unsigned long long graph_node_output_index(
    int node,int clause,int clauses,int node_stride=0)
{
    return node_stride ? (unsigned long long)clause*node_stride+node
                       : (unsigned long long)node*clauses+clause;
}

__device__ int graph_choose_node(const unsigned char *output,GraphRandom &random,
    int nodes,int clauses,int clause,int node_stride=0)
{
    int count = 0;
    for (int node = 0; node < nodes; ++node)
        count += output[graph_node_output_index(node,clause,clauses,node_stride)] != 0;
    int chosen = -1;
    if (count) {
#ifdef GRAPH_RNG_XORWOW
        unsigned rank = curand(&random) % (unsigned)count;
#else
        // xorshift32 samples 1..UINT_MAX. Rejection avoids modulo bias.
        unsigned bound = (unsigned)count, limit = 0xffffffffu - (0xffffffffu % bound);
        unsigned draw;
        do { draw = graph_random(random); } while (draw > limit);
        unsigned rank = (draw - 1u) % bound;
#endif
        for (int node = 0; node < nodes; ++node) {
            if (!output[graph_node_output_index(node,clause,clauses,node_stride)]) continue;
            if (!rank--) { chosen = node; break; }
        }
    }
    return chosen;
}

// Optional fuzzy-max credit refinement. The default uniform selector and its
// RNG trajectory are unchanged. An already-maximal uniform choice is valid;
// otherwise redraw uniformly among maximal-score firing nodes.
__global__ void graph_refine_max_nodes(const unsigned char *output,const int *scores,
    GraphRandom *rng,int *selected,int nodes,int clauses)
{
    int clause=blockIdx.x*blockDim.x+threadIdx.x;
    if(clause>=clauses || selected[clause]<0) return;
    int maximum=0,count=0;
    for(int node=0;node<nodes;++node){
        unsigned long long at=(unsigned long long)node*clauses+clause;
        if(!output[at])continue;
        int score=scores[at];
        if(score>maximum){maximum=score;count=1;}
        else if(score==maximum)++count;
    }
    if(!count || scores[(unsigned long long)selected[clause]*clauses+clause]==maximum)return;
    GraphRandom random=rng[clause];
#ifdef GRAPH_RNG_XORWOW
    unsigned rank=curand(&random)%(unsigned)count;
#else
    unsigned bound=(unsigned)count,limit=0xffffffffu-(0xffffffffu%bound),draw;
    do{draw=graph_random(random);}while(draw>limit);
    unsigned rank=(draw-1u)%bound;
#endif
    for(int node=0;node<nodes;++node){
        unsigned long long at=(unsigned long long)node*clauses+clause;
        if(output[at] && scores[at]==maximum && !rank--){selected[clause]=node;break;}
    }
    rng[clause]=random;
}

__global__ void graph_select_nodes(const unsigned char *output,
    GraphRandom *rng, int *selected, double *uniforms, int nodes, int clauses,
    int classes)
{
    int clause=blockIdx.x*blockDim.x+threadIdx.x;
    if(clause>=clauses)return;
    GraphRandom random=rng[clause];
    selected[clause]=graph_choose_node(output,random,nodes,clauses,clause);
#ifndef GRAPH_RNG_UPSTREAM_ORDER
    for (int cls = 0; cls < classes; ++cls) {
        unsigned long long i = ((unsigned long long)clause * classes + cls) * 2;
        uniforms[i] = graph_uniform(random);
        uniforms[i + 1] = graph_uniform(random);
    }
#endif
    rng[clause] = random;
}

// Same decisions/draw order as the split kernels, without storing uniforms.
__global__ void graph_select_training(const unsigned char *output,GraphRandom *rng,
    int *weights,const int *sums,int *selected,int *updates,const int *targets,
    int nodes,int clauses,int classes,int label,int threshold,float q)
{
    int clause=blockIdx.x*blockDim.x+threadIdx.x;if(clause>=clauses)return;
    GraphRandom random=rng[clause];
    int node=graph_choose_node(output,random,nodes,clauses,clause);selected[clause]=node;
    double negative_p=(double)q/max(1,classes-1);
    for(int cls=0;cls<classes;++cls){
        int sum=max(-threshold,min(threshold,sums[cls]));
        int desired=targets ? targets[cls] : (cls==label ? threshold : -threshold);
        double gate=1.,error=1.;
#ifdef GRAPH_RNG_UPSTREAM_ORDER
        if(sum>desired)gate=graph_uniform(random);
        if(!(sum>desired && gate>negative_p))error=graph_uniform(random);
#else
        gate=graph_uniform(random);error=graph_uniform(random);
#endif
        int target=sum>desired ? -1 : 1;
        double probability=(double)(desired>sum ? desired-sum : sum-desired)/(2.0*threshold);
        bool fire=probability>0 && error<=probability;
        fire=fire && (target!=-1 || (negative_p>0 && gate<=negative_p));
        unsigned long long i=(unsigned long long)cls*clauses+clause;
        int weight=weights[i],sign=weight>=0 ? 1 : -1;
        int update=fire ? target*sign : 0;updates[i]=update;
        if(node>=0){
            long long magnitude=weight<0 ? -(long long)weight : weight;
            if(update>0 && magnitude<2147483647LL)weight+=sign;
            else if(update<0)weight-=sign;
        }
        weights[i]=weight;
    }
    rng[clause]=random;
}

__device__ GRAPH_DEVICE_INLINE double graph_signed_feedback_probability(int vote,int desired,int threshold)
{
    int clipped=max(-threshold,min(threshold,vote));
    return (double)(desired-clipped)/(2.0*threshold);
}

// Cooperate on the node scan; lane zero keeps the serial RNG transcript and
// reports whether this clause has any effective automaton update.
__device__ GRAPH_DEVICE_INLINE bool graph_select_training_core(const unsigned char *output,GraphRandom *rng,
    int *weights,const int *sums,int *selected,int *updates,const int *targets,
    int nodes,int clauses,int classes,int label,int threshold,float q,int clause,int lane,
    const unsigned short *node_bits=nullptr,int precomputed_count=-1,int node_stride=0,
    unsigned small_firing=0,const double *class_probabilities=nullptr)
{
    if(clause>=clauses)return false;
#ifdef __CUDACC__
    int count=0;
    if(precomputed_count>=0)count=precomputed_count;
    else
#ifdef GRAPH_NODE_BITMAP
    if(node_bits)count=selected[clause]; // Pooling published exact node counts.
    else
#endif
    {
        for(int n=lane;n<nodes;n+=32)
            count+=output[graph_node_output_index(n,clause,clauses,node_stride)]!=0;
        for(int step=16;step;step>>=1)count+=__shfl_down_sync(0xffffffffu,count,step);
        count=__shfl_sync(0xffffffffu,count,0);
    }
    GraphRandom random;
    if(lane==0)random=rng[clause];
    unsigned rank=0;
    if(lane==0 && count){
#ifdef GRAPH_RNG_XORWOW
        rank=curand(&random)%(unsigned)count;
#else
        unsigned bound=(unsigned)count,limit=0xffffffffu-(0xffffffffu%bound),draw;
        do{draw=graph_random(random);}while(draw>limit);
        rank=(draw-1u)%bound;
#endif
    }
    rank=__shfl_sync(0xffffffffu,rank,0);
    int node=-1;
#ifdef GRAPH_NODE_BITMAP
    if(count&&node_bits){
        int bitmap_words=(int)(((long long)nodes+15)/16);
        node=tc_bitmap_select(node_bits+(unsigned long long)clause*bitmap_words,bitmap_words,rank);
    }
    else
#endif
    if(small_firing){
        unsigned earlier=small_firing&((1u<<lane)-1);
        unsigned chosen=__ballot_sync(0xffffffffu,
            ((small_firing>>lane)&1u) && (unsigned)__popc(earlier)==rank);
        node=__ffs(chosen)-1;
    }else
    if(count)for(int base=0;base<nodes;base+=32){
        int n=base+lane;
        bool active=n<nodes && output[graph_node_output_index(n,clause,clauses,node_stride)]!=0;
        unsigned mask=__ballot_sync(0xffffffffu,active);
        unsigned size=__popc(mask);
        if(rank<size){
            unsigned before=mask&((1u<<lane)-1u);
            unsigned chosen=__ballot_sync(0xffffffffu,active && (unsigned)__popc(before)==rank);
            node=base+__ffs(chosen)-1;
            break;
        }
        rank-=size;
    }
    if(lane!=0)return false;
#else
    if(lane)return false;
    GraphRandom random=rng[clause];
    int node=graph_choose_node(output,random,nodes,clauses,clause,node_stride);
#endif
    selected[clause]=node;
    bool feedback_needed=false;
    double negative_p=(double)q/max(1,classes-1);
    for(int cls=0;cls<classes;++cls){
        double signed_probability=class_probabilities ? class_probabilities[cls] :
            graph_signed_feedback_probability(sums[cls],
                targets ? targets[cls] : (cls==label ? threshold : -threshold),threshold);
        bool negative=signed_probability<0.;
        double probability=negative ? -signed_probability : signed_probability;
        double gate=1.,error=1.;
#ifdef GRAPH_RNG_UPSTREAM_ORDER
        if(negative)gate=graph_uniform(random);
        if(!(negative && gate>negative_p))error=graph_uniform(random);
#else
        gate=graph_uniform(random);error=graph_uniform(random);
#endif
        int target=negative ? -1 : 1;
        bool fire=probability>0 && error<=probability;
        fire=fire && (target!=-1 || (negative_p>0 && gate<=negative_p));
        unsigned long long i=(unsigned long long)cls*clauses+clause;
        int weight=weights[i],sign=weight>=0 ? 1 : -1;
        int update=fire ? target*sign : 0;updates[i]=update;
        feedback_needed|=update>0 || (update<0 && node>=0);
        if(node>=0){
            long long magnitude=weight<0 ? -(long long)weight : weight;
            if(update>0 && magnitude<2147483647LL)weight+=sign;
            else if(update<0)weight-=sign;
        }
        weights[i]=weight;
    }
    rng[clause]=random;
    return feedback_needed;
}


__global__ void graph_select_training_warp(const unsigned char *output,GraphRandom *rng,
    int *weights,const int *sums,int *selected,int *updates,const int *targets,
    int nodes,int clauses,int classes,int label,int threshold,float q)
{
    int clause=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    int lane=(blockIdx.x*blockDim.x+threadIdx.x)&31;
    graph_select_training_core(output,rng,weights,sums,selected,updates,targets,
        nodes,clauses,classes,label,threshold,q,clause,lane);
}

// Separate scheduling from RNG family. Unused slots are ignored by update selection.
__global__ void graph_update_uniforms(GraphRandom *rng, const int *sums,
    const int *targets, double *uniforms, int clauses, int classes, int label,
    int threshold, float q)
{
    int clause=blockIdx.x*blockDim.x+threadIdx.x;
    if(clause>=clauses)return;
    GraphRandom random=rng[clause];
    for(int cls=0;cls<classes;++cls){
        int sum=max(-threshold,min(threshold,sums[cls]));
        int desired=targets ? targets[cls] : (cls==label ? threshold : -threshold);
        unsigned long long i=((unsigned long long)clause*classes+cls)*2;
        double gate=1.0, error=1.0;
        if(sum>desired)gate=graph_uniform(random);
        if(!(sum>desired && gate>(double)q/max(1,classes-1)))error=graph_uniform(random);
        uniforms[i]=gate;uniforms[i+1]=error;
    }
    rng[clause]=random;
}

__global__ void graph_select_updates(int *weights, const int *sums,
    const int *selected, const double *uniforms, int *updates,
    int clauses, int classes, int label, int threshold, float q)
{
    int clause = blockIdx.x * blockDim.x + threadIdx.x;
    if (clause >= clauses) return;
    double negative_p = (double)q / max(1, classes - 1);
    for (int cls = 0; cls < classes; ++cls) {
        int sum = max(-threshold, min(threshold, sums[cls]));
        int desired = cls == label ? threshold : -threshold;
        int target = sum > desired ? -1 : 1;
        double probability = (double)(desired > sum ? desired - sum : sum - desired)
                             / (2.0 * threshold);
        unsigned long long u = ((unsigned long long)clause * classes + cls) * 2;
        bool fire = probability > 0 && uniforms[u + 1] <= probability;
        fire = fire && (target != -1 || (negative_p > 0 && uniforms[u] <= negative_p));
        unsigned long long i = (unsigned long long)cls * clauses + clause;
        int weight = weights[i], sign = weight >= 0 ? 1 : -1;
        int update = fire ? target * sign : 0;
        updates[i] = update;
        if (selected[clause] >= 0) {
            long long magnitude = weight < 0 ? -(long long)weight : weight;
            if (update > 0 && magnitude < 2147483647LL) weight += sign;
            else if (update < 0) weight -= sign;
        }
        weights[i] = weight;
    }
}

__global__ void graph_select_updates_targets(int *weights, const int *sums,
    const int *selected, const double *uniforms, int *updates,
    const int *targets, int clauses, int classes, int threshold, float q)
{
    int clause = blockIdx.x * blockDim.x + threadIdx.x;
    if (clause >= clauses) return;
    double negative_p = (double)q / max(1, classes - 1);
    for (int cls = 0; cls < classes; ++cls) {
        int sum = max(-threshold, min(threshold, sums[cls]));
        int desired = targets[cls];
        int target = sum > desired ? -1 : 1;
        double probability = (double)(desired > sum ? desired - sum : sum - desired)
                             / (2.0 * threshold);
        unsigned long long u = ((unsigned long long)clause * classes + cls) * 2;
        bool fire = probability > 0 && uniforms[u + 1] <= probability;
        fire = fire && (target != -1 || (negative_p > 0 && uniforms[u] <= negative_p));
        unsigned long long i = (unsigned long long)cls * clauses + clause;
        int weight = weights[i], sign = weight >= 0 ? 1 : -1;
        int update = fire ? target * sign : 0;
        updates[i] = update;
        if (selected[clause] >= 0) {
            long long magnitude = weight < 0 ? -(long long)weight : weight;
            if (update > 0 && magnitude < 2147483647LL) weight += sign;
            else if (update < 0) weight -= sign;
        }
        weights[i] = weight;
    }
}

__global__ void graph_feedback_masks(GraphRandom *rng, const int *updates,
    unsigned *masks, int clauses, int classes, int chunks, float specificity)
{
    int clause = blockIdx.x * blockDim.x + threadIdx.x;
    if (clause >= clauses) return;
    GraphRandom random = rng[clause];
    double probability = 1.0 / (double)specificity;
    for (int cls = 0; cls < classes; ++cls) {
        bool positive = updates[(unsigned long long)cls * clauses + clause] > 0;
        for (int k = 0; k < chunks; ++k) {
            unsigned mask = 0;
            if (positive) for (int bit = 0; bit < 32; ++bit)
#ifdef GRAPH_RNG_UPSTREAM_ORDER
                if (graph_uniform(random) <= probability) mask |= 1u << bit;
#else
                if (probability > 0 && graph_uniform(random) <= probability) mask |= 1u << bit;
#endif
            masks[((unsigned long long)cls * clauses + clause) * chunks + k] = mask;
        }
    }
    rng[clause] = random;
}

__device__ void graph_inc(unsigned int *words, unsigned active, int bits)
{
    unsigned carry = active;
    for (int b = 0; b < bits; ++b) {
        unsigned next = words[b] & carry;
        words[b] ^= carry;
        carry = next;
    }
    if (carry) for (int b = 0; b < bits; ++b) words[b] |= carry;
}

__device__ void graph_dec(unsigned int *words, unsigned active, int bits)
{
    unsigned carry = active;
    for (int b = 0; b < bits; ++b) {
        unsigned next = ~words[b] & carry;
        words[b] ^= carry;
        carry = next;
    }
    if (carry) for (int b = 0; b < bits; ++b) words[b] &= ~carry;
}

#ifdef GRAPH_FUSED_PLANES
#define GRAPH_INC_WORD(words,active,bits) tc_update_disjoint<GRAPH_FUSED_STATE_BITS>(words,active,0u)
#define GRAPH_DEC_WORD(words,active,bits) tc_update_disjoint<GRAPH_FUSED_STATE_BITS>(words,0u,active)
#define GRAPH_INC_DEC_WORD(words,up,down,bits) tc_update_disjoint<GRAPH_FUSED_STATE_BITS>(words,up,down)
#else
#define GRAPH_INC_WORD(words,active,bits) graph_inc(words,active,bits)
#define GRAPH_DEC_WORD(words,active,bits) graph_dec(words,active,bits)
#define GRAPH_INC_DEC_WORD(words,up,down,bits) do{graph_inc(words,up,bits);graph_dec(words,down,bits);}while(0)
#endif

// Each clause has one writer. Class updates retain their original order, even
// when two outputs request opposite feedback on the same shared automata.
__global__ void graph_feedback(unsigned int *state, const unsigned int *X,
    const int *selected, const int *updates, const unsigned int *masks,
    const int *included, int clauses, int classes, int chunks, int bits,
    int max_included, int boost)
{
    int clause = blockIdx.x * blockDim.x + threadIdx.x;
    if (clause >= clauses) return;
    int node = selected[clause];
    for (int cls = 0; cls < classes; ++cls) {
        int update = updates[cls * clauses + clause];
        for (int k = 0; k < chunks; ++k) {
            unsigned int *words = state + ((unsigned long long)clause * chunks + k) * bits;
            if (update > 0) {
                unsigned feedback = masks[((unsigned long long)cls * clauses + clause) * chunks + k];
                if (node >= 0 && included[clause] <= max_included) {
                    unsigned true_literals = X[(unsigned long long)node * chunks + k];
                    graph_inc(words, boost ? true_literals : true_literals & ~feedback, bits);
                    graph_dec(words, ~true_literals & feedback, bits);
                } else graph_dec(words, feedback, bits);
            } else if (update < 0 && node >= 0) {
                unsigned true_literals = X[(unsigned long long)node * chunks + k];
                graph_inc(words, ~true_literals & ~words[bits - 1], bits);
            }
        }
    }
}

// A clause owns its RNG, automata and matching masks. Preserve class/chunk/bit
// draw order exactly while avoiding a global feedback-mask intermediate.
#ifdef GRAPH_RNG_XORWOW
__device__ float graph_feedback_cutoff(double probability)
{
    // u is already float32 in cuRAND. u <= double(p) is exactly equivalent to
    // u <= floor_float(p); a nearest-rounded cutoff changes boundary decisions.
    return __double2float_rd(probability);
}
#endif

#ifdef GRAPH_FEEDBACK_ADDRESSES
__device__ unsigned graph_feedback_address(GraphRandom &random,unsigned bound)
{
#ifdef GRAPH_RNG_XORWOW
    unsigned threshold=(0u-bound)%bound,draw;
    do{draw=curand(&random);}while(draw<threshold);
    return draw%bound;
#else
    unsigned limit=0xffffffffu-0xffffffffu%bound,draw;
    do{draw=graph_random(random);}while(draw>limit);
    return (draw-1u)%bound;
#endif
}
#endif

__global__ void graph_feedback_fused(unsigned *state,const unsigned *X,
    const int *selected,const int *updates,GraphRandom *rng,const int *included,
    unsigned *packed,int *counts,int clauses,int classes,int chunks,int bits,
    int max_included,int boost,float specificity,unsigned filter)
{
    int clause=blockIdx.x*blockDim.x+threadIdx.x;
    if(clause>=clauses)return;
    GraphRandom random=rng[clause];int node=selected[clause];
    double probability=1.0/(double)specificity;
#ifdef GRAPH_RNG_XORWOW
    float cutoff=graph_feedback_cutoff(probability);
#endif
#ifdef GRAPH_FEEDBACK_ADDRESSES
    int literals=(chunks-1)*32+__popc(filter);
    int features=literals/2;
    int draws=__double2int_rn((double)features/(double)specificity);
#endif
    for(int cls=0;cls<classes;++cls){
        int update=updates[(unsigned long long)cls*clauses+clause];
#ifdef GRAPH_FEEDBACK_ADDRESSES
        if(update>0 && !(node>=0 && included[clause]<=max_included)){
            for(int draw=0;draw<draws;++draw){
                for(int polarity=0;polarity<2;++polarity){
                    unsigned address=polarity*features+graph_feedback_address(random,(unsigned)features);
                    unsigned *words=state+((unsigned long long)clause*chunks+address/32)*bits;
                    graph_dec(words,1u<<(address%32),bits);
                }
            }
            continue;
        }
#endif
        for(int k=0;k<chunks;++k){
            unsigned *words=state+((unsigned long long)clause*chunks+k)*bits;
            if(update>0){
                unsigned feedback=0;
                if(probability>=1.){
                    for(int bit=0;bit<32;++bit)(void)graph_uniform(random);
                    feedback=0xffffffffu;
                }else
                for(int bit=0;bit<32;++bit){
#ifdef GRAPH_RNG_UPSTREAM_ORDER
#ifdef GRAPH_RNG_XORWOW
                    if(curand_uniform(&random)<=cutoff)feedback|=1u<<bit;
#else
                    if(graph_uniform(random)<=probability)feedback|=1u<<bit;
#endif
#else
#ifdef GRAPH_RNG_XORWOW
                    if(probability>0 && curand_uniform(&random)<=cutoff)feedback|=1u<<bit;
#else
                    if(probability>0 && graph_uniform(random)<=probability)feedback|=1u<<bit;
#endif
#endif
                }
                if(node>=0 && included[clause]<=max_included){
                    unsigned truth=X[(unsigned long long)node*chunks+k];
                    graph_inc(words,boost ? truth : truth & ~feedback,bits);
                    graph_dec(words,~truth & feedback,bits);
                }else graph_dec(words,feedback,bits);
            }else if(update<0 && node>=0){
                unsigned truth=X[(unsigned long long)node*chunks+k];
                graph_inc(words,~truth & ~words[bits-1],bits);
            }
        }
    }
    rng[clause]=random;
    int pop=0;
    for(int k=0;k<chunks;++k){
        unsigned m=state[((unsigned long long)clause*chunks+k)*bits+bits-1];
        if(k==chunks-1)m&=filter;
        packed[(unsigned long long)clause*chunks+k]=m;pop+=__popc(m);
    }
    counts[clause]=pop;
}

#if (defined(GRAPH_ADDRESS_BINS) || defined(GRAPH_BERNOULLI_CHUNKS)) && defined(__CUDACC__)
__device__ unsigned graph_address_feedback_mask(GraphRandom &random,double probability,float cutoff)
{
    unsigned feedback=0;
    if(probability>=1.){
        for(int bit=0;bit<32;++bit)(void)graph_uniform(random);
        return 0xffffffffu;
    }
#if defined(GRAPH_FEEDBACK_UINT_COMPARE) && defined(GRAPH_RNG_XORWOW)
    if(cutoff>=0.00390625f){
        unsigned limit=tc_curand_uniform_limit(cutoff);
        for(int bit=0;bit<32;++bit)if(curand(&random)<limit)feedback|=1u<<bit;
        return feedback;
    }
#endif
    for(int bit=0;bit<32;++bit){
#ifdef GRAPH_RNG_UPSTREAM_ORDER
#ifdef GRAPH_RNG_XORWOW
        if(curand_uniform(&random)<=cutoff)feedback|=1u<<bit;
#else
        if(graph_uniform(random)<=probability)feedback|=1u<<bit;
#endif
#else
#ifdef GRAPH_RNG_XORWOW
        if(probability>0 && curand_uniform(&random)<=cutoff)feedback|=1u<<bit;
#else
        if(probability>0 && graph_uniform(random)<=probability)feedback|=1u<<bit;
#endif
#endif
    }
    return feedback;
}

#ifdef GRAPH_ADDRESS_BINS
// Each owner updates a full packed chunk: neighboring TAs never race on words.
// Transposed histogram addresses make chunk owners' shared loads consecutive.
__device__ void graph_subtract_address_counts(unsigned *words,const unsigned *hist,
    int chunk,int chunks,int bits)
{
    unsigned maximum=0,first=0,overflow=0;
    unsigned max_state=(1u<<bits)-1u;
    for(int i=0;i<32;++i){
        unsigned n=hist[i*chunks+chunk];
        maximum=max(maximum,n);first|=(n&1u)<<i;
        if(n>max_state)overflow|=1u<<i;
    }
    if(!maximum)return;
    unsigned borrow=0;
    for(int b=0;b<bits;++b){
        if(b && !(maximum>>b) && !borrow)break;
        unsigned sub=first;
        if(b){
            sub=0;
            for(int i=0;i<32;++i)sub|=((hist[i*chunks+chunk]>>b)&1u)<<i;
        }
        unsigned value=words[b];
        unsigned next=(~value&sub) | (~(value^sub)&borrow);
        words[b]=value^sub^borrow;borrow=next;
    }
    unsigned clear=borrow|overflow;
    if(clear)for(int b=0;b<bits;++b)words[b]&=~clear;
}

// One warp owns a clause. Only lane zero advances its original RNG stream.
// Class barriers preserve the order of opposing feedback on shared automata.
__global__ void graph_feedback_address_parallel(unsigned *state,const unsigned *X,
    const int *selected,const int *updates,GraphRandom *rng,const int *included,
    unsigned *packed,int *counts,int clauses,int classes,int chunks,int bits,
    int max_included,int boost,float specificity,unsigned filter)
{
    int clause=blockIdx.x,lane=threadIdx.x;
    if(clause>=clauses)return;
    __shared__ unsigned histogram[GRAPH_ADDRESS_BINS];
    GraphRandom random=rng[clause];
    int node=selected[clause];
    bool reinforce=node>=0 && included[clause]<=max_included;
    int features=((chunks-1)*32+__popc(filter))/2;
    double probability=0.;float cutoff=0.;int draws=0;
    if(lane==0){
        probability=1.0/(double)specificity;
#ifdef GRAPH_RNG_XORWOW
        cutoff=graph_feedback_cutoff(probability);
#endif
        draws=__double2int_rn((double)features/(double)specificity);
    }
    draws=__shfl_sync(0xffffffffu,draws,0);
    for(int cls=0;cls<classes;++cls){
        int update=updates[(unsigned long long)cls*clauses+clause];
        if(update>0 && !reinforce){
            if(draws){
                for(int i=lane;i<chunks*32;i+=32)histogram[i]=0;
                __syncwarp();
                if(lane==0)for(int draw=0;draw<draws;++draw){
                    for(int polarity=0;polarity<2;++polarity){
                        unsigned address=polarity*features+graph_feedback_address(random,(unsigned)features);
                        ++histogram[(address%32)*chunks+address/32];
                    }
                }
                __syncwarp();
                for(int k=lane;k<chunks;k+=32)
                    graph_subtract_address_counts(state+((unsigned long long)clause*chunks+k)*bits,
                                                  histogram,k,chunks,bits);
            }
        }else if(update>0){
            if(lane==0)for(int k=0;k<chunks;++k)
                histogram[k]=graph_address_feedback_mask(random,probability,cutoff);
            __syncwarp();
            for(int k=lane;k<chunks;k+=32){
                unsigned *words=state+((unsigned long long)clause*chunks+k)*bits;
                unsigned truth=X[(unsigned long long)node*chunks+k],feedback=histogram[k];
                graph_inc(words,boost ? truth : truth&~feedback,bits);
                graph_dec(words,~truth&feedback,bits);
            }
        }else if(update<0 && node>=0){
            for(int k=lane;k<chunks;k+=32){
                unsigned *words=state+((unsigned long long)clause*chunks+k)*bits;
                unsigned truth=X[(unsigned long long)node*chunks+k];
                graph_inc(words,~truth&~words[bits-1],bits);
            }
        }
        __syncwarp();
    }
    int pop=0;
    for(int k=lane;k<chunks;k+=32){
        unsigned m=state[((unsigned long long)clause*chunks+k)*bits+bits-1];
        if(k==chunks-1)m&=filter;
        packed[(unsigned long long)clause*chunks+k]=m;pop+=__popc(m);
    }
    for(int delta=16;delta;delta/=2)pop+=__shfl_down_sync(0xffffffffu,pop,delta);
    if(lane==0){counts[clause]=pop;rng[clause]=random;}
}
#endif
#ifdef GRAPH_BERNOULLI_CHUNKS

#ifdef GRAPH_FEEDBACK_PARTITIONED_RNG
#ifndef GRAPH_RNG_TABLE_BITS
#define GRAPH_RNG_TABLE_BITS 1
#endif
// Partition only the existing stream; generic helpers own the exact transitions.
__device__ GRAPH_DEVICE_INLINE void graph_partition_feedback_masks(GraphRandom &random,
    unsigned *masks,int chunks,double probability,float cutoff,const unsigned *table)
{
    int lane=threadIdx.x&31;
    probability=__shfl_sync(0xffffffffu,probability,0);
    cutoff=__shfl_sync(0xffffffffu,cutoff,0);
#ifndef GRAPH_RNG_UPSTREAM_ORDER
    if(probability<=0.){
        for(int k=lane;k<chunks;k+=32)masks[k]=0;
        return;
    }
#endif
    int partition=(chunks+GRAPH_RNG_PARTITION_STREAMS-1)/GRAPH_RNG_PARTITION_STREAMS;
    if(partition>1)partition=1u<<(32-__clz((unsigned)(partition-1)));
    GraphRandom local=tc_xorwow_partition_begin<GRAPH_RNG_TABLE_BITS>(random,table,partition,
        GRAPH_RNG_PARTITION_STREAMS,(chunks+partition-1)/partition);
    int begin=lane*partition,end=min(chunks,begin+partition);
    for(int k=begin;k<end;++k)masks[k]=graph_address_feedback_mask(local,probability,cutoff);
    tc_xorwow_partition_finish(random,local,chunks,partition);
}
#endif

// Preserve each clause's RNG stream while chunk owners apply independent words.
__device__ GRAPH_DEVICE_INLINE void graph_feedback_bernoulli_core(unsigned *state,const unsigned *X,
    const int *selected,const int *updates,GraphRandom *rng,const int *included,
    unsigned *packed,int *counts,int clauses,int classes,int chunks,int bits,
    int max_included,int boost,float specificity,unsigned filter,unsigned *masks,
    int clause,int lane,const unsigned *partitions=nullptr)
{
    if(clause>=clauses)return;
    GraphRandom random=rng[clause];
    int node=selected[clause];
    bool reinforce=node>=0 && included[clause]<=max_included;
    double probability=0.;float cutoff=0.;
    if(lane==0){
        probability=1.0/(double)specificity;
#ifdef GRAPH_RNG_XORWOW
        cutoff=graph_feedback_cutoff(probability);
#endif
    }
    for(int cls=0;cls<classes;++cls){
        int update=updates[(unsigned long long)cls*clauses+clause];
        if(update>0){
#ifdef GRAPH_FEEDBACK_PARTITIONED_RNG
            if(partitions)graph_partition_feedback_masks(random,masks,chunks,probability,cutoff,partitions);
            else
#endif
            if(lane==0)for(int k=0;k<chunks;++k)
                masks[k]=graph_address_feedback_mask(random,probability,cutoff);
            __syncwarp();
            for(int k=lane;k<chunks;k+=32){
                unsigned *words=state+((unsigned long long)clause*chunks+k)*bits;
                unsigned feedback=masks[k];
                if(reinforce){
                    unsigned truth=X[(unsigned long long)node*chunks+k];
                    GRAPH_INC_DEC_WORD(words,boost ? truth : truth&~feedback,~truth&feedback,bits);
                }else GRAPH_DEC_WORD(words,feedback,bits);
            }
        }else if(update<0 && node>=0){
            for(int k=lane;k<chunks;k+=32){
                unsigned *words=state+((unsigned long long)clause*chunks+k)*bits;
                unsigned truth=X[(unsigned long long)node*chunks+k];
                GRAPH_INC_WORD(words,~truth&~words[bits-1],bits);
            }
        }
        __syncwarp();
    }
    int pop=0;
    for(int k=lane;k<chunks;k+=32){
        unsigned m=state[((unsigned long long)clause*chunks+k)*bits+bits-1];
        if(k==chunks-1)m&=filter;
        packed[(unsigned long long)clause*chunks+k]=m;pop+=__popc(m);
    }
    for(int delta=16;delta;delta/=2)pop+=__shfl_down_sync(0xffffffffu,pop,delta);
    if(lane==0){counts[clause]=pop;rng[clause]=random;}
}

__global__ void graph_feedback_bernoulli_parallel(unsigned *state,const unsigned *X,
    const int *selected,const int *updates,GraphRandom *rng,const int *included,
    unsigned *packed,int *counts,int clauses,int classes,int chunks,int bits,
    int max_included,int boost,float specificity,unsigned filter)
{
    int clause=blockIdx.x,lane=threadIdx.x;
    __shared__ unsigned masks[GRAPH_BERNOULLI_CHUNKS];
    graph_feedback_bernoulli_core(state,X,selected,updates,rng,included,packed,counts,
        clauses,classes,chunks,bits,max_included,boost,specificity,filter,masks,clause,lane);
}
#endif
#endif

__global__ void graph_sum_counts(const unsigned long long *pointers,int *total,int clauses,int depth)
{
    int c=blockIdx.x*blockDim.x+threadIdx.x;if(c>=clauses)return;
    int n=0;for(int d=0;d<depth;++d)n+=((const int *)pointers[d])[c];
    total[c]=n;
}

}
