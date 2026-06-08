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
constexpr int kEnergyRightShift = 1;
constexpr int kLogitLutSize = 256;
static_assert(WAVE_MLP_MU_SIGMA_FEATURE_DIM == WAVE_MLP_FEATURE_DIM,
              "mu/sigma feature dimension must match model input feature dimension");

using WaveMlpOpResolver = tflite::MicroMutableOpResolver<1>;

struct WaveMlpContext {
    bool initialized;
    const tflite::Model *model;
    WaveMlpOpResolver *resolver;
    tflite::MicroInterpreter *interpreter;
    TfLiteTensor *input;
    TfLiteTensor *output;

    uint32_t channel_energy_history[WAVE_MLP_HISTORY_WINDOWS * WAVE_MLP_NUM_CHANNELS];
    uint16_t window_max_history[WAVE_MLP_HISTORY_WINDOWS];
    uint32_t current_energy[WAVE_MLP_NUM_CHANNELS];
    uint16_t current_peak[WAVE_MLP_NUM_CHANNELS];
    uint16_t current_max_gradient[WAVE_MLP_NUM_CHANNELS];
    uint16_t current_last_sample[WAVE_MLP_NUM_CHANNELS];
    bool current_has_last_sample[WAVE_MLP_NUM_CHANNELS];
    float input_quant_gain[WAVE_MLP_WINDOW_FEATURE_DIM];
    float input_quant_bias[WAVE_MLP_WINDOW_FEATURE_DIM];
    float output_exp_lut[kLogitLutSize];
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

int round_to_int(float x) {
    return static_cast<int>(x >= 0.0f ? x + 0.5f : x - 0.5f);
}

void reset_current_window_stats(void) {
    memset(g_ctx.current_energy, 0, sizeof(g_ctx.current_energy));
    memset(g_ctx.current_peak, 0, sizeof(g_ctx.current_peak));
    memset(g_ctx.current_max_gradient, 0, sizeof(g_ctx.current_max_gradient));
    memset(g_ctx.current_last_sample, 0, sizeof(g_ctx.current_last_sample));
    memset(g_ctx.current_has_last_sample, 0, sizeof(g_ctx.current_has_last_sample));
}

uint16_t abs_diff_u16(uint16_t a, uint16_t b) {
    return a >= b ? static_cast<uint16_t>(a - b) : static_cast<uint16_t>(b - a);
}

int8_t quantize_one_feature(float value, int feature_index) {
    const int q = round_to_int(
        value * g_ctx.input_quant_gain[feature_index] +
        g_ctx.input_quant_bias[feature_index]);
    return static_cast<int8_t>(
        static_cast<int>(clamp_float(static_cast<float>(q), -128.0f, 127.0f)));
}

void accumulate_packet_stats(
    const uint16_t packet_8x200[WAVE_MLP_NUM_CHANNELS][WAVE_MLP_PACKET_SAMPLES]) {
    for (int ch = 0; ch < WAVE_MLP_NUM_CHANNELS; ++ch) {
        uint32_t energy = g_ctx.current_energy[ch];
        uint16_t peak = g_ctx.current_peak[ch];
        uint16_t max_gradient = g_ctx.current_max_gradient[ch];
        uint16_t prev = g_ctx.current_last_sample[ch];
        bool has_prev = g_ctx.current_has_last_sample[ch];
        int start = 0;

        const uint16_t *samples = packet_8x200[ch];
        if (!has_prev) {
            const uint16_t x0 = samples[0];
            const uint32_t scaled0 = static_cast<uint32_t>(x0 >> kEnergyRightShift);
            energy += scaled0 * scaled0;
            peak = x0 > peak ? x0 : peak;
            prev = x0;
            has_prev = true;
            start = 1;
        }

        for (int i = start; i < WAVE_MLP_PACKET_SAMPLES; ++i) {
            const uint16_t x = samples[i];
            const uint32_t scaled = static_cast<uint32_t>(x >> kEnergyRightShift);
            energy += scaled * scaled;
            if (x > peak) {
                peak = x;
            }
            const uint16_t d = abs_diff_u16(x, prev);
            if (d > max_gradient) {
                max_gradient = d;
            }
            prev = x;
        }

        g_ctx.current_energy[ch] = energy;
        g_ctx.current_peak[ch] = peak;
        g_ctx.current_max_gradient[ch] = max_gradient;
        g_ctx.current_last_sample[ch] = prev;
        g_ctx.current_has_last_sample[ch] = has_prev;
    }
}

void append_current_window(void) {
    const int slot = g_ctx.next_history_slot;
    int8_t q_feature[WAVE_MLP_WINDOW_FEATURE_DIM];

    uint16_t window_max = 0;
    for (int ch = 0; ch < WAVE_MLP_NUM_CHANNELS; ++ch) {
        const int base = ch * WAVE_MLP_FEATURES_PER_CHANNEL;
        q_feature[base + 0] =
            quantize_one_feature(static_cast<float>(g_ctx.current_energy[ch]), base + 0);
        q_feature[base + 1] =
            quantize_one_feature(static_cast<float>(g_ctx.current_peak[ch]), base + 1);
        q_feature[base + 2] =
            quantize_one_feature(static_cast<float>(g_ctx.current_max_gradient[ch]), base + 2);

        g_ctx.channel_energy_history[slot * WAVE_MLP_NUM_CHANNELS + ch] =
            g_ctx.current_energy[ch];
        if (g_ctx.current_peak[ch] > window_max) {
            window_max = g_ctx.current_peak[ch];
        }
    }
    g_ctx.window_max_history[slot] = window_max;

    int8_t *input = g_ctx.input != nullptr ? g_ctx.input->data.int8 : nullptr;
    if (input != nullptr) {
        if (g_ctx.history_count < WAVE_MLP_HISTORY_WINDOWS) {
            memcpy(input + g_ctx.history_count * WAVE_MLP_WINDOW_FEATURE_DIM,
                   q_feature,
                   WAVE_MLP_WINDOW_FEATURE_DIM * sizeof(int8_t));
        } else {
            memmove(input,
                    input + WAVE_MLP_WINDOW_FEATURE_DIM,
                    (WAVE_MLP_FEATURE_DIM - WAVE_MLP_WINDOW_FEATURE_DIM) * sizeof(int8_t));
            memcpy(input + WAVE_MLP_FEATURE_DIM - WAVE_MLP_WINDOW_FEATURE_DIM,
                   q_feature,
                   WAVE_MLP_WINDOW_FEATURE_DIM * sizeof(int8_t));
        }
    }

    g_ctx.next_history_slot =
        (g_ctx.next_history_slot + 1) % WAVE_MLP_HISTORY_WINDOWS;
    if (g_ctx.history_count < WAVE_MLP_HISTORY_WINDOWS) {
        ++g_ctx.history_count;
    }
    ++g_ctx.windows_seen;
}

void compute_rolling_metrics(int *out_channel, uint16_t *out_intensity) {
    uint64_t channel_energy[WAVE_MLP_NUM_CHANNELS] = {0};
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
    uint64_t best_energy = channel_energy[0];
    for (int ch = 1; ch < WAVE_MLP_NUM_CHANNELS; ++ch) {
        if (channel_energy[ch] > best_energy) {
            best_energy = channel_energy[ch];
            best_channel = ch;
        }
    }

    *out_channel = best_channel;
    *out_intensity = intensity;
}

wave_mlp_status prepare_input_quant_params(char *errbuf, size_t errbuf_size) {
    const float input_scale = g_ctx.input->params.scale;
    const int input_zero_point = g_ctx.input->params.zero_point;
    if (input_scale <= 0.0f) {
        set_err(errbuf, errbuf_size, "invalid input quantization scale");
        return WAVE_MLP_ERR_RUNTIME;
    }

    for (int i = 0; i < WAVE_MLP_WINDOW_FEATURE_DIM; ++i) {
        const float sigma = fabsf(wave_mlp_feature_std[i]) < 1e-12f
            ? 1.0f
            : wave_mlp_feature_std[i];
        const float gain = 1.0f / (sigma * input_scale);
        g_ctx.input_quant_gain[i] = gain;
        g_ctx.input_quant_bias[i] =
            static_cast<float>(input_zero_point) - wave_mlp_feature_mean[i] * gain;
    }
    return WAVE_MLP_OK;
}

void prepare_output_exp_lut(void) {
    const float output_scale = g_ctx.output->params.scale;
    for (int i = 0; i < kLogitLutSize; ++i) {
        const int q = i - 128;
        g_ctx.output_exp_lut[i] = expf(output_scale * static_cast<float>(q - 127));
    }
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

    if (g_ctx.input->data.int8 == nullptr) {
        set_err(errbuf, errbuf_size, "null input tensor data");
        return WAVE_MLP_ERR_RUNTIME;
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

    const float bike_score = g_ctx.output_exp_lut[static_cast<int>(q_logits[kClassBike]) + 128];
    const float cone_score = g_ctx.output_exp_lut[static_cast<int>(q_logits[kClassCone]) + 128];
    const float dummy_score = g_ctx.output_exp_lut[static_cast<int>(q_logits[kClassDummy]) + 128];
    const float tire_score = g_ctx.output_exp_lut[static_cast<int>(q_logits[kClassTire]) + 128];
    const float collision_score = bike_score + cone_score + dummy_score + tire_score;
    float total_score = collision_score;
    for (int i = 0; i < kModelNumClasses; ++i) {
        if (i == kClassBike || i == kClassCone || i == kClassDummy || i == kClassTire) {
            continue;
        }
        total_score += g_ctx.output_exp_lut[static_cast<int>(q_logits[i]) + 128];
    }

    out_result->collision_prob =
        total_score > 0.0f ? collision_score / total_score : 0.0f;
    out_result->is_collision =
        out_result->collision_prob >= WAVE_MLP_COLLISION_THRESHOLD ? 1 : 0;
    compute_rolling_metrics(&out_result->collision_channel,
                            &out_result->collision_intensity);
    out_result->packets_seen = g_ctx.packets_seen;
    out_result->windows_seen = g_ctx.windows_seen;
    return WAVE_MLP_OK;
}

void reset_stream_state(void) {
    if (g_ctx.input != nullptr && g_ctx.input->data.int8 != nullptr) {
        memset(g_ctx.input->data.int8, 0, WAVE_MLP_FEATURE_DIM * sizeof(int8_t));
    }
    memset(g_ctx.channel_energy_history, 0, sizeof(g_ctx.channel_energy_history));
    memset(g_ctx.window_max_history, 0, sizeof(g_ctx.window_max_history));
    reset_current_window_stats();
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
    if (g_ctx.resolver->AddFullyConnected() != kTfLiteOk) {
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

    const wave_mlp_status quant_st = prepare_input_quant_params(errbuf, errbuf_size);
    if (quant_st != WAVE_MLP_OK) {
        destroy_interpreter();
        g_ctx.resolver = nullptr;
        return quant_st;
    }
    prepare_output_exp_lut();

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

    accumulate_packet_stats(packet_8x200);
    ++g_ctx.packets_seen;
    ++g_ctx.packets_in_window;
    if (g_ctx.packets_in_window < WAVE_MLP_PACKETS_PER_WINDOW) {
        return WAVE_MLP_OK;
    }

    append_current_window();
    reset_current_window_stats();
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
