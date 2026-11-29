#include <scaler.h>

void normalize_features(FeatureVector &features)
{
    for (int i = 0; i < features.size(); i++)
    {
        features[i] = features[i] * scale[i] + offset[i];
    }
}