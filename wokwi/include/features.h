#pragma once

#include <span>
#include <array>
#include <cstddef>

constexpr std::size_t NUM_FEATURES = 33;

using FeatureVector = std::array<float, NUM_FEATURES>;

FeatureVector extract_features(
    std::span<const float> left,
    std::span<const float> leftTimes,
    std::span<const float> right,
    std::span<const float> rightTimes);