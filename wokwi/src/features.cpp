#include <features.h>
#include <span>
#include <cmath>
#include <algorithm>
#include <array>
#include <tuple>
#include <limits>
#include <complex>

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
    copy(sensor.begin(), sensor.end(), sorted.begin());
    sort(sorted.begin(), sorted.end());

    float position = (sensor.size() - 1) * quartile / 4.0f;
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

tuple<float, float, float> get_velocity(
    span<const float> sensor, bool absolute = false)
{
    float min = numeric_limits<float>::infinity();
    float max = -numeric_limits<float>::infinity();
    float sum = 0.0f;

    for (int i = 0; i < sensor.size() - 1; i++)
    {
        float curr = (sensor[i + 1] - sensor[i]) / 0.06f;
        if (absolute)
        {
            sum += abs(curr);
        }
        else
        {
            sum += curr;
        }
        if (curr < min)
        {
            min = curr;
        }
        if (curr > max)
        {
            max = curr;
        }
    }
    return {(sum / (sensor.size() - 1)), min, max};
}

float get_mean_abs_diff(span<const float> left, span<const float> right)
{
    float sum = 0.0f;

    for (int i = 0; i < left.size(); i++)
    {
        sum += abs(left[i] - right[i]);
    }
    return sum / left.size();
}

float get_corr(span<const float> left, span<const float> right)
{
    float meanLeft = get_mean(left);
    float meanRight = get_mean(right);
    float numinator = 0.0f;
    float sumLeft = 0.0f;
    float sumRight = 0.0f;

    for (int i = 0; i < left.size(); i++)
    {
        float diffLeft = left[i] - meanLeft;
        float diffRight = right[i] - meanRight;
        numinator += diffLeft * diffRight;
        sumLeft += diffLeft * diffLeft;
        sumRight += diffRight * diffRight;
    }

    float denom = sqrt(sumLeft * sumRight);

    if (denom == 0.0f)
    {
        return 0.0f;
    }

    return numinator / denom;
}

tuple<float, float> get_corr_features(
    span<const float> left,
    span<const float> right,
    int lagMask = 10)
{
    int n = left.size();

    float meanLeft = get_mean(left);
    float meanRight = get_mean(right);

    float normLeft = 0.0f;
    float normRight = 0.0f;

    for (int i = 0; i < n; i++)
    {
        float x = left[i] - meanLeft;
        float y = right[i] - meanRight;

        normLeft += x * x;
        normRight += y * y;
    }

    float denom = sqrt(normLeft) * sqrt(normRight);

    if (denom <= 1e-8f)
    {
        return {0.0f, 0.0f};
    }

    float maxCorr = -numeric_limits<float>::infinity();
    int maxLag = 0;

    lagMask = min(lagMask, n - 1);

    for (int k = -lagMask; k <= lagMask; k++)
    {
        float sum = 0.0f;

        for (int i = 0; i < n; i++)
        {
            int j = i - k;

            if (j >= 0 && j < n)
            {
                sum += (left[i] - meanLeft) *
                       (right[j] - meanRight);
            }
        }

        if (sum > maxCorr)
        {
            maxCorr = sum;
            maxLag = k;
        }
    }

    return {maxLag, maxCorr / denom};
}

array<complex<float>, 16> get_fft(span<const float> sensor)
{
    int n = sensor.size();
    float mean = get_mean(sensor);
    constexpr float PI = 3.14159265358979323846f;

    array<complex<float>, 16> fft{};

    for (int k = 0; k <= n / 2; k++)
    {
        for (int i = 0; i < n; i++)
        {
            float angle = -2.0f * PI * k * i / n;

            fft[k] += (sensor[i] - mean) *
                      complex<float>(cos(angle), sin(angle));
        }
    }

    return fft;
}

tuple<float, float> get_freq_features(span<const float> sensor)
{
    const float fs = 1.0f / 0.06f;
    const int n = sensor.size();

    auto fft = get_fft(sensor);

    float maxPower = -1.0f;
    float totalPower = 0.0f;
    float weightedPower = 0.0f;
    float domFreq = 0.0f;

    for (int k = 1; k <= n / 2; k++)
    {
        float frequency = k * fs / n;
        float power = std::norm(fft[k]);

        totalPower += power;
        weightedPower += frequency * power;

        if (power > maxPower)
        {
            maxPower = power;
            domFreq = frequency;
        }
    }

    if (totalPower <= 1e-8f)
    {
        return {0.0f, 0.0f};
    }

    return {
        domFreq,
        weightedPower / totalPower};
}

FeatureVector extract_features(
    span<const float> left, span<const float> leftTimes,
    span<const float> right, span<const float> rightTimes)
{
    FeatureVector features{};

    size_t i = 0;

    float maxLeft = *max_element(left.begin(), left.end());
    float minLeft = *min_element(left.begin(), left.end());
    float maxRight = *max_element(right.begin(), right.end());
    float minRight = *min_element(right.begin(), right.end());

    // Statistical features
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

    // Temporal features
    float minLeftPos = min_element(left.begin(), left.end()) - left.begin();
    float minRightPos = min_element(right.begin(), right.end()) - right.begin();
    features[i++] = static_cast<float>(minLeftPos) / (left.size() - 1);
    features[i++] = static_cast<float>(minRightPos) / (right.size() - 1);
    tie(features[i], features[i + 1], features[i + 2]) = get_velocity(left);
    i += 3;
    tie(features[i], features[i + 1], features[i + 2]) = get_velocity(right);
    i += 3;
    features[i++] = get<0>(get_velocity(left, true));
    features[i++] = get<0>(get_velocity(right, true));

    // Inter-sensor features
    features[i++] = (static_cast<float>(minLeftPos) - static_cast<float>(minRightPos) * 0.06f - 0.03f);
    features[i++] = get_mean_abs_diff(left, right);
    features[i++] = get_corr(left, right);
    tie(features[i], features[i + 1]) = get_corr_features(left, right);
    i += 2;
    tie(features[i], features[i + 1]) = get_freq_features(left);
    i += 2;
    tie(features[i], features[i + 1]) = get_freq_features(right);

    return features;
}