#pragma once

#include <features.h>
#include <string_view>

constexpr std::array<std::string_view, 4> labels = {
    "idle",
    "wave_left",
    "wave_right",
    "push"};

int predict(const FeatureVector &features);