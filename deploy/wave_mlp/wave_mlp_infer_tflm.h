#ifndef WAVE_MLP_INFER_TFLM_H_
#define WAVE_MLP_INFER_TFLM_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WAVE_MLP_NUM_CHANNELS 8
#define WAVE_MLP_PACKET_SAMPLES 200
#define WAVE_MLP_PACKETS_PER_WINDOW 4
#define WAVE_MLP_WINDOW_SAMPLES 800
#define WAVE_MLP_HISTORY_WINDOWS 10
#define WAVE_MLP_FEATURES_PER_CHANNEL 3
#define WAVE_MLP_WINDOW_FEATURE_DIM 24
#define WAVE_MLP_FEATURE_DIM 240
#define WAVE_MLP_COLLISION_THRESHOLD 0.5f

#ifndef WAVE_MLP_TENSOR_ARENA_SIZE
#define WAVE_MLP_TENSOR_ARENA_SIZE (64 * 1024)
#endif

typedef enum wave_mlp_status {
    WAVE_MLP_OK = 0,
    WAVE_MLP_ERR_INVALID_ARG = 1,
    WAVE_MLP_ERR_NOT_INITIALIZED = 2,
    WAVE_MLP_ERR_RUNTIME = 3,
    WAVE_MLP_ERR_UNSUPPORTED = 4
} wave_mlp_status;

typedef struct wave_mlp_result {
    int is_collision;
    int collision_channel;          /* 0..7, max total energy channel in latest 800ms. */
    uint16_t collision_intensity;   /* Max raw uint16 sample value in latest 800ms. */
    float collision_prob;           /* Internal model collision probability for debug/logging. */
    uint32_t packets_seen;
    uint32_t windows_seen;
} wave_mlp_result;

/*
 * Initialize the singleton inference engine.
 *
 * tensor_arena must point to caller-owned static memory. On MCU projects this
 * should usually be a global uint8_t array with WAVE_MLP_TENSOR_ARENA_SIZE or
 * a larger board-specific size.
 */
wave_mlp_status wave_mlp_init(
    uint8_t *tensor_arena,
    size_t tensor_arena_size,
    char *errbuf,
    size_t errbuf_size
);

/*
 * Feed one 20ms packet.
 *
 * packet_8x200 is uint16_t[8][200]:
 *   packet[channel][sample_index]
 *
 * has_result is set to 0 until 10 history windows are available. Once the
 * first 800ms of history is ready, every completed 80ms window triggers one
 * inference and sets has_result to 1.
 */
wave_mlp_status wave_mlp_feed_packet(
    const uint16_t packet_8x200[WAVE_MLP_NUM_CHANNELS][WAVE_MLP_PACKET_SAMPLES],
    wave_mlp_result *out_result,
    int *has_result,
    char *errbuf,
    size_t errbuf_size
);

/* Clear stream buffers and history while keeping the initialized model. */
void wave_mlp_reset(void);

/* Destroy the singleton interpreter state. The caller still owns tensor_arena. */
void wave_mlp_deinit(void);

#ifdef __cplusplus
}
#endif

#endif  // WAVE_MLP_INFER_TFLM_H_
