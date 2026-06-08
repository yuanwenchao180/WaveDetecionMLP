# Wave MLP MCU 部署说明

本目录提供给客户和嵌入式同事使用的最小部署代码。输入是连续的 20ms 弹性波包，接口内部维护历史特征，不保存完整 800ms 原始数据。

## 输入和输出

输入固定为 row-major 连续内存：

```c
uint16_t packet[8][200];
```

也就是 8 个通道，每通道 200 个点。索引关系：

```c
value = packet[channel][sample_index];
```

对外输出只保留业务需要的 3 个结果：

```text
is_collision: 是否碰撞
collision_channel: 最近 800ms 内总能量最大的通道，范围 0..7
collision_intensity: 最近 800ms 内所有通道原始 uint16 最大值
```

如果现场通道编号按 1..8 显示，业务层展示时对 `collision_channel` 加 1 即可。

模型内部仍然是 6 分类，部署代码只把它转换成碰撞/非碰撞：

```text
collision_prob = bike + cone + dummy + tire
is_collision = collision_prob >= 0.5
```

`collision_prob` 保留在结果里方便调试和日志记录，正式业务可以只使用 `is_collision`。

## 客户主接口

客户正常只需要调用 3 个接口：

```c
wave_mlp_init(...)
wave_mlp_feed_packet(...)
wave_mlp_reset()
```

如果系统需要显式退出，可调用：

```c
wave_mlp_deinit()
```

### 初始化

```c
static uint8_t tensor_arena[WAVE_MLP_TENSOR_ARENA_SIZE];
char err[256] = {0};

wave_mlp_status st = wave_mlp_init(
    tensor_arena,
    sizeof(tensor_arena),
    err,
    sizeof(err));
```

`wave_mlp_init` 只调用一次，负责加载 TFLite Micro 模型和初始化内部状态。

### 喂入 20ms 包

```c
uint16_t packet[8][200];
wave_mlp_result result;
int has_result = 0;

st = wave_mlp_feed_packet(
    packet,
    &result,
    &has_result,
    err,
    sizeof(err));
```

`has_result` 的含义：

```text
0: 本次只缓存了数据，还没有输出
1: 本次完成一次有效推理，result 可读
```

内部流程：

```text
每个 20ms 包增量统计缩放能量/峰值/最大梯度
4 个 20ms 包 -> 1 个 80ms 统计窗口 -> 24 维时域特征并立即量化缓存
10 个 80ms INT8 特征 -> 240 维模型输入 -> INT8 推理 -> 查表后处理 -> 是否碰撞
10 个 80ms 能量/峰值统计 -> 碰撞通道和碰撞强度
```

缩放能量定义为 `sum((sample >> 1) * (sample >> 1))`，用于在 12-bit ADC 满量程附近保持 `uint32_t` 累加安全。
在线推理时不再重新量化完整 240 维输入，只在每个 80ms 窗口完成时量化新增的 24 维特征；输出 softmax 的 `expf` 也已挪到初始化阶段生成查表。

第 40 个包开始会产生第一个结果，之后每 4 个包产生一次结果。

### 重置

```c
wave_mlp_reset();
```

采样流中断、重新开始检测或上层发现丢包时调用。它会清空 80ms 增量统计、10 个历史特征窗口、通道能量历史和强度历史，但不会重新加载模型。

## 生成模型数组

在项目根目录执行：

```bash
python deploy/wave_mlp/tools/export_int8_tflite.py
```

脚本会从 `outputs/best_model.pth` 导出：

```text
deploy/wave_mlp/model/model_int8.tflite
deploy/wave_mlp/model/model_data.h
deploy/wave_mlp/model/model_data.cc
deploy/wave_mlp/model/mu_sigma.h
```

## 编译并运行 Ubuntu demo

```bash
bash deploy/wave_mlp/build_demo.sh
deploy/wave_mlp/demo_tflm
```

demo 会连续喂入 48 个 20ms 包，并打印每次产生的结果和耗时。

## MCU 集成文件

最小交付文件：

```text
wave_mlp_infer_tflm.h
wave_mlp_infer_tflm.cc
model/model_data.h
model/model_data.cc
model/mu_sigma.h
```

如果板端已经集成好 TFLite Micro，就不需要再交付 `tflite-micro/`。板端工程需要把 `wave_mlp_infer_tflm.cc`、`model_data.cc` 和已有的 `libtensorflow-microlite.a` 一起链接进固件。
