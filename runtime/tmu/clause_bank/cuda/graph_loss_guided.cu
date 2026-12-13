#include <math_constants.h>

extern "C" {

__global__ void graph_loss_sums(const int *outputs, const float *weights, float *sums,
    int graphs, int classes, int clauses)
{
    int graph = blockIdx.x / classes, cls = blockIdx.x % classes;
    if (graph >= graphs) return;
    const float *w = weights + (size_t)cls * clauses;
    const int *firing = outputs + (size_t)graph * clauses;
    float sum = 0;
    for (int c = threadIdx.x; c < clauses; c += blockDim.x)
        sum = fmaf(w[c], firing[c], sum);
    for (int offset = 16; offset; offset >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    __shared__ float warps[4];
    if (!(threadIdx.x & 31)) warps[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (!threadIdx.x) sums[blockIdx.x] = (warps[0] + warps[1]) + (warps[2] + warps[3]);
}

__device__ float graph_loss_softplus(float x)
{
    return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
}

__device__ float graph_loss_asl(float z, bool target, float gamma_pos, float gamma_neg,
    float clip, float *gradient)
{
    if (target && gamma_pos == 0 && !gradient) return graph_loss_softplus(-z);
    float p = 1.0f / (1.0f + expf(-z));
    float negative = (target || gradient) ? 1.0f / (1.0f + expf(z)) : 0.0f;
    float focus = target ? negative : fmaxf(p - clip, 0.0f);
    if (!target && clip > 0 && focus == 0) {
        if (gradient) *gradient = 0;
        return 0;
    }
    float gamma = target ? gamma_pos : gamma_neg;
    float ce = target ? graph_loss_softplus(-z)
                      : clip == 0 ? graph_loss_softplus(z) : -log1pf(-focus);
    float power = gamma == 0 ? 1.0f : powf(focus, gamma);
    if (gradient) {
        float slope = p * negative;
        float dce = target ? -negative : clip == 0 ? p : slope / (1.0f - focus);
        float dpower = focus > 0 ? gamma * power / focus : 0;
        *gradient = (!target && focus == 0) ? 0
            : power * dce + ce * dpower * (target ? -slope : slope);
    }
    return power * ce;
}

// modes: categorical CE, categorical SCE, independent CE, independent ASL.
// One block computes the common probabilities and gradient for each sample.
__global__ void graph_loss_prepare(const float *sums, const int *targets, float *stats,
    int classes, int clauses, int label, int mode, float alpha, float beta,
    float gamma_pos, float gamma_neg, float clip)
{
    float *prob = stats, *gradient = stats + classes;
    float *loss = stats + 2 * classes, *logits = stats + 3 * classes;
    const float scale = 2.0f / clauses;
    int i = threadIdx.x;
    __shared__ float scratch[128];
    float value = -CUDART_INF_F;
    for (int j = i; j < classes; j += blockDim.x) {
        logits[j] = sums[j] * scale;
        value = fmaxf(value, logits[j]);
    }
    if (mode < 2) {
        scratch[i] = value;
        __syncthreads();
        for (int offset = blockDim.x / 2; offset; offset /= 2) {
            if (i < offset) scratch[i] = fmaxf(scratch[i], scratch[i + offset]);
            __syncthreads();
        }
        float maximum = scratch[0], total = 0;
        for (int j = i; j < classes; j += blockDim.x) {
            logits[j] -= maximum;
            prob[j] = expf(logits[j]);
            total += prob[j];
        }
        __syncthreads();
        scratch[i] = total;
        __syncthreads();
        for (int offset = blockDim.x / 2; offset; offset /= 2) {
            if (i < offset) scratch[i] += scratch[i + offset];
            __syncthreads();
        }
        float inverse = 1.0f / scratch[0];
        float factor = mode == 0 ? 1.0f : alpha + beta * expf(sums[label] * scale - maximum) * inverse;
        for (int j = i; j < classes; j += blockDim.x) {
            prob[j] *= inverse;
            gradient[j] = factor * (prob[j] - (j == label));
        }
        if (!i) loss[0] = logf(scratch[0]);
    } else {
        for (int j = i; j < classes; j += blockDim.x) {
            bool target = targets[j] != 0;
            float z = logits[j];
            if (mode == 3) {
                loss[j] = graph_loss_asl(z, target, gamma_pos, gamma_neg, clip, gradient + j);
            } else {
                float direction = target ? -1.0f : 1.0f;
                loss[j] = graph_loss_softplus(direction * z);
                gradient[j] = direction / (1.0f + expf(-direction * z));
            }
        }
    }
}

__device__ float loss_guided_delta(const float *weights, const float *stats, const int *targets,
    int c, int firing, int clauses, int classes, int label, int mode,
    float alpha, float beta, float gamma_pos, float gamma_neg, float clip)
{
    const float *prob = stats;
    const float *loss = stats + 2 * classes, *logits = stats + 3 * classes;
    float flip = (2.0f / clauses) * (firing ? -firing : 1);
    if (mode == 4) {
        float shift = flip * weights[c];
        return -shift * (stats[classes] + 0.5f * shift);
    }
    float delta = 0.0f;
    if (mode < 2) {
        float change = 0.0f, large_shift = 0.0f;
        for (int j = 0; j < classes; ++j) {
            float shift = flip * weights[(size_t)j * clauses + c];
            large_shift = fmaxf(large_shift, fabsf(shift));
            change = fmaf(prob[j], expm1f(shift), change);
        }
        if (large_shift < 0.5f) {
            change = log1pf(change);
        } else {
            float maximum = -CUDART_INF_F, total = 0;
            for (int j = 0; j < classes; ++j)
                maximum = fmaxf(maximum, fmaf(flip, weights[(size_t)j * clauses + c], logits[j]));
            for (int j = 0; j < classes; ++j)
                total += expf(fmaf(flip, weights[(size_t)j * clauses + c], logits[j]) - maximum);
            change = logf(total) + maximum - loss[0];
        }
        delta = flip * weights[(size_t)label * clauses + c] - change;
        if (mode == 1) {
            float reverse_change = delta < 0.5f ? prob[label] * expm1f(delta)
                                                 : expf(logits[label] - loss[0] + delta) - prob[label];
            delta = alpha * delta + beta * reverse_change;
        }
    } else {
        for (int j = 0; j < classes; ++j) {
            float shift = flip * weights[(size_t)j * clauses + c];
            bool target = targets[j] != 0;
            if (mode == 2 && fabsf(shift) < 0.5f) {
                const float *gradient = stats + classes;
                delta -= log1pf(fabsf(gradient[j]) * expm1f(target ? -shift : shift));
            } else {
                float flipped = logits[j] + shift;
                if (flipped == logits[j]) continue;
                float other = mode == 3 ? graph_loss_asl(flipped, target, gamma_pos, gamma_neg, clip, nullptr)
                                         : graph_loss_softplus(target ? -flipped : flipped);
                delta += loss[j] - other;
            }
        }
    }
    return delta;
}

__global__ void graph_loss_select(const unsigned char *nodes_firing, const int *outputs,
    GraphRandom *rng, float *weights, const float *stats, int *selected, int *updates,
    const int *targets, int nodes, int clauses, int classes, int label, int mode,
    float learning_rate, float feedback_rate, float alpha, float beta,
    float gamma_pos, float gamma_neg, float clip)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= clauses) return;
    int firing = outputs[c];
    float delta = loss_guided_delta(weights, stats, targets, c, firing, clauses, classes,
                                    label, mode, alpha, beta, gamma_pos, gamma_neg, clip);
    GraphRandom random = rng[c];
    int update = 0, node = -1;
    if (delta != 0 && (firing || delta > 0)
        && graph_uniform(random) < -expm1f(-feedback_rate * fabsf(delta))) {
        update = (firing && delta > 0) ? -1 : 1;
        if (firing) node = graph_choose_node(nodes_firing, random, nodes, clauses, c);
    }
    rng[c] = random;
    selected[c] = node;
    updates[c] = update;
    if (firing)
        for (int j = 0; j < classes; ++j) {
            size_t at = (size_t)j * clauses + c;
            weights[at] = fmaf(-learning_rate * firing, stats[classes + j], weights[at]);
        }
}

}
