#include "features.h"
#include <span>
#include <cmath>
#include <algorithm>

using namespace std;

float get_mean(span<const float> sensor)
{
    float sum = 0.0f;

    for (float value : sensor)
    {
        sum += value;
    }

    return sum / sensor.size();
}

float get_std(span<const float> sensor)
{
    float sum = 0.0f;
    float mean = get_mean(sensor);

    for (float value : sensor)
    {
        float diff = value - mean;
        sum += diff * diff;
    }

    return sqrt(sum / (sensor.size() - 1));
}

float get_quartile(span<const float> sensor, int quartile)
{
    if (quartile < 1 || quartile > 3)
    {
        return NAN;
    }

    array<float, 30> sorted = {};
    copy(sensor.begin(), sensor.end(), sorted);
    sort(sorted.begin(), sorted.end());

    float position = sensor.size() * quartile / 4.0f;
    size_t lower = floor(position);
    size_t upper = ceil(position);

    float fraction = position - lower;
    return sorted[lower] +
           fraction * (sorted[upper] - sorted[lower]);
}

float get_skew(span<const float> sensor)
{
    float mean = get_mean(sensor);
    float sd = get_std(sensor);
    float n = sensor.size();
    float sum = 0.0f;

    if (sd == 0.0f)
    {
        return 0.0f;
    }

    for (float value : sensor)
    {
        float z = (value - mean) / sd;
        sum += z * z * z;
    }
    return n / ((n - 1) * (n - 2)) * sum;
}

float get_oscillation(span<const float> sensor)
{
    float mean = get_mean(sensor);
    int crosses = 0;

    for (int i = 0; i < sensor.size() - 1; i++)
    {
        if ((sensor[i] < mean && mean <= sensor[i + 1]) ||
            (sensor[i] > mean && mean >= sensor[i + 1]))
        {
            crosses++;
        }
    }
    return static_cast<float>(crosses) / (sensor.size() - 1);
}

FeatureVector extract_features(
    span<const float> left,
    span<const float> right)
{
    FeatureVector features{};

    size_t i = 0;

    float maxLeft = *max_element(left.begin(), left.end());
    float minLeft = *min_element(left.begin(), left.end());
    float maxRight = *max_element(right.begin(), right.end());
    float minRight = *min_element(right.begin(), right.end());

    features[i++] = get_mean(left);
    features[i++] = get_mean(right);
    features[i++] = get_std(left);
    features[i++] = get_std(right);
    features[i++] = maxLeft;
    features[i++] = maxRight;
    features[i++] = minLeft;
    features[i++] = minRight;
    features[i++] = maxLeft - minLeft;
    features[i++] = maxRight - minRight;
    features[i++] = get_quartile(left, 2);
    features[i++] = get_quartile(right, 2);
    features[i++] = get_quartile(left, 3) - get_quartile(left, 1);
    features[i++] = get_quartile(right, 3) - get_quartile(right, 1);
    features[i++] = get_skew(left);
    features[i++] = get_skew(right);
    features[i++] = get_oscillation(left);
    features[i++] = get_oscillation(right);

    return features;
}