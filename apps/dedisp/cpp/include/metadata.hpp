#pragma once

#include <cstddef>

#include "cxxopts.hpp"

namespace dedisp {

struct SignalInfo {
  // RMS of the noise in the randomly generated data
  float noise_rms;

  // Signal DM in pc cm^-3
  float dispersion_measure;

  // Arrival time of the pulse in seconds
  float arrival_time;

  // Amplitude of the signal
  float intensity;
};

struct ObservationInfo {
    ObservationInfo() = default;

    explicit ObservationInfo(hdf5::node::Dataset &dataset) {
        const hdf5::attribute::AttributeManager& attrs = dataset.attributes;

        size_t samples;
        attrs["samples"].read(samples);

        float channel_width;
        attrs["channel_width"].read(channel_width);

        attrs["channels"].read(channels);
        attrs["integration_time"].read(sampling_period);
        attrs["peak_frequency"].read(peak_frequency);

        bandwidth = static_cast<float>(channels) * channel_width;
        duration  = static_cast<float>(samples) * sampling_period;
    }

  // Duration of the observation in seconds
  float duration{0.0f};

  // Duration of a sample in seconds
  float sampling_period{0.0f};

  // Highest frequency in the observation (MHz)
  float peak_frequency{0.0f};

  // Bandwith in MHz
  float bandwidth{0.0f};

  // Number of channel
  size_t channels{0};
};

struct DedispersionConstraints {
  DedispersionConstraints(const cxxopts::ParseResult &result) {
    dm_start = result["dm-start"].as<float>();
    dm_end = result["dm-end"].as<float>();
    pulse_width = result["pulse-width"].as<float>();
    tolerance = result["dm-tolerance"].as<float>();
  }
  // Dispersion measures in pc cm^-3
  float dm_start;
  float dm_end;

  // Expected intrinsic width of the pulse in microseconds
  float pulse_width;

  // Smearing tolerance
  float tolerance;
};

} // namespace dedisp
