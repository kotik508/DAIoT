#pragma once

#include <span>
#include <array>

constexpr size_t NUM_FEATURES = 60;

using FeatureVector = std::array<float, NUM_FEATURES>;

float get_mean(std::span<const float> sensor);
float get_std(std::span<const float> sensor);

FeatureVector extract_features(
    std::span<const float> left,
    std::span<const float> right);