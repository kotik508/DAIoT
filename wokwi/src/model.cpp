#include "model.h"
#include "model_weights.h"
#include <algorithm>
#include <array>

using namespace std;

namespace
{
    template <size_t IN, size_t OUT>
    array<float, OUT> linear(
        const array<float, IN> &input,
        const array<array<float, IN>, OUT> &weights,
        const array<float, OUT> &bias)
    {
        array<float, OUT> output{};

        for (size_t i = 0; i < OUT; i++)
        {
            output[i] = bias[i];

            for (size_t j = 0; j < IN; j++)
            {
                output[i] += weights[i][j] * input[j];
            }
        }

        return output;
    }

    template <size_t N>
    void relu(array<float, N> &input)
    {
        for (float &value : input)
        {
            value = max(0.0f, value);
        }
    }
}

int predict(const FeatureVector &features)
{
    auto hidden = linear(
        features,
        network_0_weight,
        network_0_bias);

    relu(hidden);

    auto output = linear(
        hidden,
        network_2_weight,
        network_2_bias);

    return max_element(output.begin(), output.end()) - output.begin();
}