#include <chrono>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "wave_mlp_infer_tflm.h"

namespace {

void generate_packet(
    int packet_index,
    uint16_t packet_8x200[WAVE_MLP_NUM_CHANNELS][WAVE_MLP_PACKET_SAMPLES]) {
    for (int ch = 0; ch < WAVE_MLP_NUM_CHANNELS; ++ch) {
        for (int i = 0; i < WAVE_MLP_PACKET_SAMPLES; ++i) {
            const int global_sample = packet_index * WAVE_MLP_PACKET_SAMPLES + i;
            float value = 2.0f;
            if (global_sample > 4200 && global_sample < 4700 && (ch == 2 || ch == 5)) {
                const float t = static_cast<float>(global_sample - 4200) / 10000.0f;
                value += 800.0f * expf(-80.0f * t) * fabsf(sinf(2.0f * 3.1415926f * 1200.0f * t));
            }
            if (value < 0.0f) {
                value = 0.0f;
            }
            if (value > 65535.0f) {
                value = 65535.0f;
            }
            packet_8x200[ch][i] = static_cast<uint16_t>(value + 0.5f);
        }
    }
}

}  // namespace

int main(void) {
    static uint8_t tensor_arena[WAVE_MLP_TENSOR_ARENA_SIZE];
    uint16_t packet[WAVE_MLP_NUM_CHANNELS][WAVE_MLP_PACKET_SAMPLES];
    char err[256] = {0};

    wave_mlp_status st = wave_mlp_init(tensor_arena, sizeof(tensor_arena), err, sizeof(err));
    if (st != WAVE_MLP_OK) {
        fprintf(stderr, "wave_mlp_init failed: %s\n", err);
        return 1;
    }

    int produced_results = 0;
    double total_feed_ms = 0.0;
    double max_feed_ms = 0.0;

    for (int p = 0; p < 48; ++p) {
        generate_packet(p, packet);

        wave_mlp_result result;
        int has_result = 0;
        const auto t0 = std::chrono::high_resolution_clock::now();
        st = wave_mlp_feed_packet(packet, &result, &has_result, err, sizeof(err));
        const auto t1 = std::chrono::high_resolution_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        total_feed_ms += ms;
        if (ms > max_feed_ms) {
            max_feed_ms = ms;
        }

        if (st != WAVE_MLP_OK) {
            fprintf(stderr, "wave_mlp_feed_packet failed at packet %d: %s\n", p + 1, err);
            wave_mlp_deinit();
            return 1;
        }

        if (has_result) {
            ++produced_results;
            printf("packet=%d windows=%u is_collision=%d collision_channel=%d collision_intensity=%u collision_prob=%.6f feed_ms=%.3f\n",
                   p + 1,
                   result.windows_seen,
                   result.is_collision,
                   result.collision_channel,
                   static_cast<unsigned>(result.collision_intensity),
                   result.collision_prob,
                   ms);
        }
    }

    printf("produced_results=%d total_feed_ms=%.3f max_feed_ms=%.3f avg_feed_ms=%.3f\n",
           produced_results,
           total_feed_ms,
           max_feed_ms,
           total_feed_ms / 48.0);

    wave_mlp_deinit();
    return 0;
}
