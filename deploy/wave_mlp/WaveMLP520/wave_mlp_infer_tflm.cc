#include "wave_mlp_infer_tflm.h"

#include <math.h>
#include <new>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "model/model_data.h"
#include "model/mu_sigma.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace {

constexpr int kModelNumClasses = 6;
constexpr int kClassBike = 1;
constexpr int kClassCone = 2;
constexpr int kClassDummy = 4;
constexpr int kClassTire = 5;
static_assert(WAVE_MLP_MU_SIGMA_FEATURE_DIM == WAVE_MLP_FEATURE_DIM,
              "mu/sigma feature dimension must match model input feature dimension");

using WaveMlpOpResolver = tflite::MicroMutableOpResolver<5>;

struct WaveMlpContext {
    bool initialized;
    const tflite::Model *model;
    WaveMlpOpResolver *resolver;
    tflite::MicroInterpreter *interpreter;
    TfLiteTensor *input;
    TfLiteTensor *output;

    uint16_t window_u16[WAVE_MLP_NUM_CHANNELS * WAVE_MLP_WINDOW_SAMPLES];
    float history[WAVE_MLP_HISTORY_WINDOWS * WAVE_MLP_WINDOW_FEATURE_DIM];
    double channel_energy_history[WAVE_MLP_HISTORY_WINDOWS * WAVE_MLP_NUM_CHANNELS];
    uint16_t window_max_history[WAVE_MLP_HISTORY_WINDOWS];
    int packets_in_window;
    int history_count;
    int next_history_slot;
    uint32_t packets_seen;
    uint32_t windows_seen;
};

static WaveMlpContext g_ctx;
static unsigned char g_resolver_storage[sizeof(WaveMlpOpResolver)]
    __attribute__((aligned(16)));
static WaveMlpOpResolver *g_resolver = nullptr;
static bool g_resolver_active = false;

static unsigned char g_interpreter_storage[sizeof(tflite::MicroInterpreter)]
    __attribute__((aligned(16)));
static bool g_interpreter_active = false;

void set_err(char *errbuf, size_t errbuf_size, const char *fmt, ...) {
    if (errbuf == nullptr || errbuf_size == 0) {
        return;
    }
    va_list args;
    va_start(args, fmt);
    vsnprintf(errbuf, errbuf_size, fmt, args);
    va_end(args);
}

void clear_err(char *errbuf, size_t errbuf_size) {
    if (errbuf != nullptr && errbuf_size > 0) {
        errbuf[0] = '\0';
    }
}

tflite::MicroInterpreter *construct_interpreter(
    const tflite::Model *model,
    const tflite::MicroOpResolver &resolver,
    uint8_t *arena,
    size_t arena_size) {
    if (g_interpreter_active) {
        reinterpret_cast<tflite::MicroInterpreter *>(g_interpreter_storage)->~MicroInterpreter();
        g_interpreter_active = false;
    }
    tflite::MicroInterpreter *p = new (g_interpreter_storage)
        tflite::MicroInterpreter(model, resolver, arena, arena_size);
    g_interpreter_active = true;
    return p;
}

void destroy_interpreter(void) {
    if (g_interpreter_active) {
        reinterpret_cast<tflite::MicroInterpreter *>(g_interpreter_storage)->~MicroInterpreter();
        g_interpreter_active = false;
    }
}

WaveMlpOpResolver *construct_resolver(void) {
    if (g_resolver_active && g_resolver != nullptr) {
        g_resolver->~WaveMlpOpResolver();
        g_resolver_active = false;
    }
    g_resolver = new (g_resolver_storage) WaveMlpOpResolver();
    g_resolver_active = true;
    return g_resolver;
}

void destroy_resolver(void) {
    if (g_resolver_active && g_resolver != nullptr) {
        g_resolver->~WaveMlpOpResolver();
        g_resolver = nullptr;
        g_resolver_active = false;
    }
}

int tensor_last_dim(const TfLiteTensor *tensor) {
    if (tensor == nullptr || tensor->dims == nullptr || tensor->dims->size <= 0) {
        return -1;
    }
    return tensor->dims->data[tensor->dims->size - 1];
}

float clamp_float(float x, float lo, float hi) {
    if (x < lo) {
        return lo;
    }
    if (x > hi) {
        return hi;
    }
    return x;
}

void softmax_logits(const float *logits, int n, float *probs) {
    float maxv = logits[0];
    for (int i = 1; i < n; ++i) {
        if (logits[i] > maxv) {
            maxv = logits[i];
        }
    }

    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        probs[i] = expf(logits[i] - maxv);
        sum += probs[i];
    }

    if (sum <= 0.0f) {
        const float uniform = 1.0f / static_cast<float>(n);
        for (int i = 0; i < n; ++i) {
            probs[i] = uniform;
        }
        return;
    }

    for (int i = 0; i < n; ++i) {
        probs[i] /= sum;
    }
}

void extract_channel_features(const uint16_t *channel, float *out4) {
    double sum = 0.0;
    double energy = 0.0;
    uint16_t peak = 0;
    float max_gradient = 0.0f;

    for (int i = 0; i < WAVE_MLP_WINDOW_SAMPLES; ++i) {
        const double x = static_cast<double>(channel[i]);
        sum += x;
        energy += x * x;
        if (channel[i] > peak) {
            peak = channel[i];
        }
        if (i > 0) {
            const float d = fabsf(static_cast<float>(channel[i]) -
                                  static_cast<float>(channel[i - 1]));
            if (d > max_gradient) {
                max_gradient = d;
            }
        }
    }

    const double mean = sum / static_cast<double>(WAVE_MLP_WINDOW_SAMPLES);
    double var_sum = 0.0;
    double fourth_sum = 0.0;
    for (int i = 0; i < WAVE_MLP_WINDOW_SAMPLES; ++i) {
        const double centered = static_cast<double>(channel[i]) - mean;
        const double centered2 = centered * centered;
        var_sum += centered2;
        fourth_sum += centered2 * centered2;
    }

    const double var = var_sum / static_cast<double>(WAVE_MLP_WINDOW_SAMPLES);
    float kurtosis = 0.0f;
    if (var > 1e-10) {
        const double fourth = fourth_sum / static_cast<double>(WAVE_MLP_WINDOW_SAMPLES);
        kurtosis = static_cast<float>(fourth / (var * var) - 3.0);
        if (kurtosis > 100.0f) {
            kurtosis = 100.0f;
        }
    }

    out4[0] = static_cast<float>(energy);
    out4[1] = static_cast<float>(peak);
    out4[2] = kurtosis;
    out4[3] = max_gradient;
}

void extract_window_features(const uint16_t *window_8x800, float *out32) {
    for (int ch = 0; ch < WAVE_MLP_NUM_CHANNELS; ++ch) {
        extract_channel_features(
            window_8x800 + ch * WAVE_MLP_WINDOW_SAMPLES,
            out32 + ch * WAVE_MLP_FEATURES_PER_CHANNEL);
    }
}

void append_history(const float *feature32) {
    const int slot = g_ctx.next_history_slot;
    memcpy(g_ctx.history + g_ctx.next_history_slot * WAVE_MLP_WINDOW_FEATURE_DIM,
           feature32,
           WAVE_MLP_WINDOW_FEATURE_DIM * sizeof(float));

    uint16_t window_max = 0;
    for (int ch = 0; ch < WAVE_MLP_NUM_CHANNELS; ++ch) {
        const float energy = feature32[ch * WAVE_MLP_FEATURES_PER_CHANNEL + 0];
        const float peak = feature32[ch * WAVE_MLP_FEATURES_PER_CHANNEL + 1];
        g_ctx.channel_energy_history[slot * WAVE_MLP_NUM_CHANNELS + ch] =
            static_cast<double>(energy);
        if (peak > static_cast<float>(window_max)) {
            window_max = static_cast<uint16_t>(peak);
        }
    }
    g_ctx.window_max_history[slot] = window_max;

    g_ctx.next_history_slot =
        (g_ctx.next_history_slot + 1) % WAVE_MLP_HISTORY_WINDOWS;
    if (g_ctx.history_count < WAVE_MLP_HISTORY_WINDOWS) {
        ++g_ctx.history_count;
    }
    ++g_ctx.windows_seen;
}

void compute_rolling_metrics(int *out_channel, uint16_t *out_intensity) {
    double channel_energy[WAVE_MLP_NUM_CHANNELS] = {0.0};
    uint16_t intensity = 0;

    for (int slot = 0; slot < WAVE_MLP_HISTORY_WINDOWS; ++slot) {
        for (int ch = 0; ch < WAVE_MLP_NUM_CHANNELS; ++ch) {
            channel_energy[ch] +=
                g_ctx.channel_energy_history[slot * WAVE_MLP_NUM_CHANNELS + ch];
        }
        if (g_ctx.window_max_history[slot] > intensity) {
            intensity = g_ctx.window_max_history[slot];
        }
    }

    int best_channel = 0;
    double best_energy = channel_energy[0];
    for (int ch = 1; ch < WAVE_MLP_NUM_CHANNELS; ++ch) {
        if (channel_energy[ch] > best_energy) {
            best_energy = channel_energy[ch];
            best_channel = ch;
        }
    }

    *out_channel = best_channel;
    *out_intensity = intensity;
}

wave_mlp_status run_inference(wave_mlp_result *out_result, char *errbuf, size_t errbuf_size) {
    if (g_ctx.input == nullptr || g_ctx.output == nullptr) {
        set_err(errbuf, errbuf_size, "null input/output tensor");
        return WAVE_MLP_ERR_RUNTIME;
    }
    if (g_ctx.input->type != kTfLiteInt8 || g_ctx.output->type != kTfLiteInt8) {
        set_err(errbuf, errbuf_size, "expected int8 input/output tensors");
        return WAVE_MLP_ERR_UNSUPPORTED;
    }

    int8_t *input = g_ctx.input->data.int8;
    if (input == nullptr) {
        set_err(errbuf, errbuf_size, "null input tensor data");
        return WAVE_MLP_ERR_RUNTIME;
    }

    const float input_scale = g_ctx.input->params.scale;
    const int input_zero_point = g_ctx.input->params.zero_point;
    if (input_scale <= 0.0f) {
        set_err(errbuf, errbuf_size, "invalid input quantization scale");
        return WAVE_MLP_ERR_RUNTIME;
    }

    int out_index = 0;
    const int oldest_slot = g_ctx.next_history_slot;
    for (int w = 0; w < WAVE_MLP_HISTORY_WINDOWS; ++w) {
        const int slot = (oldest_slot + w) % WAVE_MLP_HISTORY_WINDOWS;
        const float *src = g_ctx.history + slot * WAVE_MLP_WINDOW_FEATURE_DIM;
        for (int i = 0; i < WAVE_MLP_WINDOW_FEATURE_DIM; ++i) {
            const float raw = src[i];
            const float sigma = fabsf(wave_mlp_feature_std[out_index]) < 1e-12f
                ? 1.0f
                : wave_mlp_feature_std[out_index];
            const float z = (raw - wave_mlp_feature_mean[out_index]) / sigma;
            const int q = static_cast<int>(lrintf(z / input_scale)) + input_zero_point;
            input[out_index] = static_cast<int8_t>(
                static_cast<int>(clamp_float(static_cast<float>(q), -128.0f, 127.0f)));
            ++out_index;
        }
    }

    if (g_ctx.interpreter->Invoke() != kTfLiteOk) {
        set_err(errbuf, errbuf_size, "Invoke failed");
        return WAVE_MLP_ERR_RUNTIME;
    }

    const int8_t *q_logits = g_ctx.output->data.int8;
    if (q_logits == nullptr) {
        set_err(errbuf, errbuf_size, "null output tensor data");
        return WAVE_MLP_ERR_RUNTIME;
    }

    float logits[kModelNumClasses];
    const float output_scale = g_ctx.output->params.scale;
    const int output_zero_point = g_ctx.output->params.zero_point;
    for (int i = 0; i < kModelNumClasses; ++i) {
        logits[i] = output_scale * static_cast<float>(
            static_cast<int>(q_logits[i]) - output_zero_point);
    }

    float class_probs[kModelNumClasses];
    softmax_logits(logits, kModelNumClasses, class_probs);

    out_result->collision_prob =
        class_probs[kClassBike] +
        class_probs[kClassCone] +
        class_probs[kClassDummy] +
        class_probs[kClassTire];
    out_result->is_collision =
        out_result->collision_prob >= WAVE_MLP_COLLISION_THRESHOLD ? 1 : 0;
    compute_rolling_metrics(&out_result->collision_channel,
                            &out_result->collision_intensity);
    out_result->packets_seen = g_ctx.packets_seen;
    out_result->windows_seen = g_ctx.windows_seen;
    return WAVE_MLP_OK;
}

void reset_stream_state(void) {
    memset(g_ctx.window_u16, 0, sizeof(g_ctx.window_u16));
    memset(g_ctx.history, 0, sizeof(g_ctx.history));
    memset(g_ctx.channel_energy_history, 0, sizeof(g_ctx.channel_energy_history));
    memset(g_ctx.window_max_history, 0, sizeof(g_ctx.window_max_history));
    g_ctx.packets_in_window = 0;
    g_ctx.history_count = 0;
    g_ctx.next_history_slot = 0;
    g_ctx.packets_seen = 0;
    g_ctx.windows_seen = 0;
}

}  // namespace

extern "C" wave_mlp_status wave_mlp_init(
    uint8_t *tensor_arena,
    size_t tensor_arena_size,
    char *errbuf,
    size_t errbuf_size) {
    clear_err(errbuf, errbuf_size);

    if (tensor_arena == nullptr || tensor_arena_size == 0) {
        set_err(errbuf, errbuf_size, "invalid tensor arena");
        return WAVE_MLP_ERR_INVALID_ARG;
    }

    wave_mlp_deinit();
    memset(&g_ctx, 0, sizeof(g_ctx));

    g_ctx.model = tflite::GetModel(wave_mlp_tflite_model);
    if (g_ctx.model == nullptr) {
        set_err(errbuf, errbuf_size, "GetModel failed");
        return WAVE_MLP_ERR_RUNTIME;
    }
    if (g_ctx.model->version() != TFLITE_SCHEMA_VERSION) {
        set_err(errbuf, errbuf_size, "schema mismatch: model=%d runtime=%d",
                g_ctx.model->version(), TFLITE_SCHEMA_VERSION);
        return WAVE_MLP_ERR_RUNTIME;
    }

    g_ctx.resolver = construct_resolver();
    if (g_ctx.resolver->AddFullyConnected() != kTfLiteOk ||
        g_ctx.resolver->AddReshape() != kTfLiteOk ||
        g_ctx.resolver->AddQuantize() != kTfLiteOk ||
        g_ctx.resolver->AddDequantize() != kTfLiteOk ||
        g_ctx.resolver->AddRelu() != kTfLiteOk) {
        set_err(errbuf, errbuf_size, "failed to register required TFLM ops");
        g_ctx.resolver = nullptr;
        return WAVE_MLP_ERR_RUNTIME;
    }

    g_ctx.interpreter = construct_interpreter(
        g_ctx.model, *g_ctx.resolver, tensor_arena, tensor_arena_size);
    if (g_ctx.interpreter->AllocateTensors() != kTfLiteOk) {
        set_err(errbuf, errbuf_size, "AllocateTensors failed; try a larger tensor arena");
        destroy_interpreter();
        g_ctx.resolver = nullptr;
        return WAVE_MLP_ERR_RUNTIME;
    }

    g_ctx.input = g_ctx.interpreter->input(0);
    g_ctx.output = g_ctx.interpreter->output(0);
    if (g_ctx.input == nullptr || g_ctx.output == nullptr) {
        set_err(errbuf, errbuf_size, "null model input/output");
        destroy_interpreter();
        g_ctx.resolver = nullptr;
        return WAVE_MLP_ERR_RUNTIME;
    }
    if (tensor_last_dim(g_ctx.input) != WAVE_MLP_FEATURE_DIM ||
        tensor_last_dim(g_ctx.output) != kModelNumClasses) {
        set_err(errbuf, errbuf_size, "model shape mismatch: input=%d output=%d",
                tensor_last_dim(g_ctx.input), tensor_last_dim(g_ctx.output));
        destroy_interpreter();
        g_ctx.resolver = nullptr;
        return WAVE_MLP_ERR_UNSUPPORTED;
    }
    if (g_ctx.input->type != kTfLiteInt8 || g_ctx.output->type != kTfLiteInt8) {
        set_err(errbuf, errbuf_size, "model must use int8 input/output");
        destroy_interpreter();
        g_ctx.resolver = nullptr;
        return WAVE_MLP_ERR_UNSUPPORTED;
    }

    reset_stream_state();
    g_ctx.initialized = true;
    return WAVE_MLP_OK;
}

extern "C" wave_mlp_status wave_mlp_feed_packet(
    const uint16_t packet_8x200[WAVE_MLP_NUM_CHANNELS][WAVE_MLP_PACKET_SAMPLES],
    wave_mlp_result *out_result,
    int *has_result,
    char *errbuf,
    size_t errbuf_size) {
    clear_err(errbuf, errbuf_size);
    if (!g_ctx.initialized) {
        set_err(errbuf, errbuf_size, "wave_mlp_init has not been called");
        return WAVE_MLP_ERR_NOT_INITIALIZED;
    }
    if (packet_8x200 == nullptr || out_result == nullptr || has_result == nullptr) {
        set_err(errbuf, errbuf_size, "invalid packet/result arguments");
        return WAVE_MLP_ERR_INVALID_ARG;
    }

    *has_result = 0;
    memset(out_result, 0, sizeof(*out_result));

    const int dst_offset = g_ctx.packets_in_window * WAVE_MLP_PACKET_SAMPLES;
    for (int ch = 0; ch < WAVE_MLP_NUM_CHANNELS; ++ch) {
        memcpy(g_ctx.window_u16 + ch * WAVE_MLP_WINDOW_SAMPLES + dst_offset,
               packet_8x200[ch],
               WAVE_MLP_PACKET_SAMPLES * sizeof(uint16_t));
    }

    ++g_ctx.packets_seen;
    ++g_ctx.packets_in_window;
    if (g_ctx.packets_in_window < WAVE_MLP_PACKETS_PER_WINDOW) {
        return WAVE_MLP_OK;
    }

    float feature32[WAVE_MLP_WINDOW_FEATURE_DIM];
    extract_window_features(g_ctx.window_u16, feature32);
    append_history(feature32);
    g_ctx.packets_in_window = 0;

    if (g_ctx.history_count < WAVE_MLP_HISTORY_WINDOWS) {
        return WAVE_MLP_OK;
    }

    const wave_mlp_status st = run_inference(out_result, errbuf, errbuf_size);
    if (st != WAVE_MLP_OK) {
        return st;
    }
    *has_result = 1;
    return WAVE_MLP_OK;
}

extern "C" void wave_mlp_reset(void) {
    reset_stream_state();
}

extern "C" void wave_mlp_deinit(void) {
    destroy_interpreter();
    destroy_resolver();
    memset(&g_ctx, 0, sizeof(g_ctx));
}
