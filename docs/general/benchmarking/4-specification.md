# Result specification

Result of a single benchmark run.

### Examples

```json
{
  "version": "1.0.0",
  "timestamp": "2026-11-06T14:03:27Z",
  "application": "dedisp",
  "language": "rust",
  "framework": "rayon",
  "commit": "a5298758",
  "hardware": {
    "cpu": {
      "model": "AMD EPYC 7H12 64-Core Processor",
      "threads": 16
    },
    "gpu": {
      "model": "NVIDIA A100-PCIE-40GB"
    },
    "memory": {
      "gib": 1024,
      "mts": 3200
    }
  },
  "parameters": {
    "channel_count": 1024,
    "bandwidth": 100.0,
    "dm_start": 2.0,
    "dm_end": 100.0,
    "pulse_width": 4.0,
    "tolerance": 1.25
  },
  "timings": {
    "input": 0.42,
    "plan": 0.08,
    "preprocessing": 0.15,
    "execution": 3.71
  }
}
```

### Type: `object`

| Property | Type | Required | Possible values | Default | Description | Examples |
| -------- | ---- | -------- | --------------- | ------- | ----------- | -------- |
| version | `string` | ✅ | [`^(0\|[1-9]\d*)\.(0\|[1-9]\d*)\.(0\|[1-9]\d*)(?:-((?:0\|[1-9]\d*\|\d*[a-zA-Z-][0-9a-zA-Z-]*)(?:\.(?:0\|[1-9]\d*\|\d*[a-zA-Z-][0-9a-zA-Z-]*))*))?(?:\+([0-9a-zA-Z-]+(?:\.[0-9a-zA-Z-]+)*))?$`](https://regex101.com/?regex=%5E%280%7C%5B1-9%5D%5Cd%2A%29%5C.%280%7C%5B1-9%5D%5Cd%2A%29%5C.%280%7C%5B1-9%5D%5Cd%2A%29%28%3F%3A-%28%28%3F%3A0%7C%5B1-9%5D%5Cd%2A%7C%5Cd%2A%5Ba-zA-Z-%5D%5B0-9a-zA-Z-%5D%2A%29%28%3F%3A%5C.%28%3F%3A0%7C%5B1-9%5D%5Cd%2A%7C%5Cd%2A%5Ba-zA-Z-%5D%5B0-9a-zA-Z-%5D%2A%29%29%2A%29%29%3F%28%3F%3A%5C%2B%28%5B0-9a-zA-Z-%5D%2B%28%3F%3A%5C.%5B0-9a-zA-Z-%5D%2B%29%2A%29%29%3F%24) |  | Specification SemVer. |  |
| timestamp | `string` | ✅ | Format: [`date-time`](https://json-schema.org/understanding-json-schema/reference/string#built-in-formats) |  | Time the result was recorded. |  |
| application | `string` | ✅ | `all-sky` `dedisp` `idg` |  | Benchmarked application. |  |
| language | `string` | ✅ | `cpp` `julia` `python` `rust` |  | Programming language. |  |
| commit | `string` | ✅ | [`^[0-9a-f]{8}$`](https://regex101.com/?regex=%5E%5B0-9a-f%5D%7B8%7D%24) |  | Git commit hash. |  |
| hardware | `object` | ✅ | [Hardware](#hardware) |  | Hardware configuration. |  |
| parameters | `object` | ✅ | object |  | Input parameters of the benchmark run. |  |
| timings | `object` | ✅ | object |  | Measurements in seconds per benchmark phase. |  |
| framework | `string` or `null` |  | Length: `string >= 1` | `null` | Acceleration framework. | ```openmp```, ```cuda```, ```rayon```, ```numba``` |


---

# Definitions

## Hardware

Machine that ran the benchmark.

#### Type: `object`

| Property | Type | Required | Possible values | Default | Description |
| -------- | ---- | -------- | --------------- | ------- | ----------- |
| cpu | `object` | ✅ | [Cpu](#cpu) |  | CPU configuration. |
| memory | `object` | ✅ | [Memory](#memory) |  | Memory configuration. |
| gpu | `object` or `null` |  | [Gpu](#gpu) | `null` | GPU configuration. |

## Cpu

Processor of the machine that ran the benchmark.

#### Type: `object`

| Property | Type | Required | Possible values | Description |
| -------- | ---- | -------- | --------------- | ----------- |
| model | `string` | ✅ | string | CPU model name. |
| threads | `integer` | ✅ | `0 < x ` | Allocated hardware threads. |

## Gpu

Graphics card of the machine that ran the benchmark.

#### Type: `object`

| Property | Type | Required | Possible values | Description |
| -------- | ---- | -------- | --------------- | ----------- |
| model | `string` | ✅ | string | GPU model name. |

## Memory

Main memory of the machine that ran the benchmark.

#### Type: `object`

| Property | Type | Required | Possible values | Description |
| -------- | ---- | -------- | --------------- | ----------- |
| gib | `integer` | ✅ | `0 < x ` | Size in gibibytes. |
| mts | `integer` | ✅ | `0 < x ` | Speed in megatransfers per second. |
