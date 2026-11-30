#include <Arduino.h>
#include <scaler.h>
#include <model.h>
#include <string>
#include <array>

using namespace std;

const int lTrig = 32;
const int lEcho = 34;
const int rTrig = 19;
const int rEcho = 18;

void setup()
{
  Serial.begin(115200);
  Serial.println("Setting up pins...");

  pinMode(lTrig, OUTPUT);
  pinMode(lEcho, INPUT);
  pinMode(rTrig, OUTPUT);
  pinMode(rEcho, INPUT);

  delay(100);

  Serial.println("Setup done");
}

float measureDistance(int trig, int echo)
{
  digitalWrite(trig, HIGH);
  delayMicroseconds(10);
  digitalWrite(trig, LOW);

  unsigned long duration = pulseIn(echo, HIGH, 30000);

  if (duration == 0)
  {
    return -1;
  }

  return duration / 58.0;
}

const unsigned long samplingInterval = 30; // ms

unsigned long lastMeasurement = 0;
float leftDistance = -1;
float rightDistance = -1;
bool readLeft = true;
float leftMeasurements[30] = {};
float leftTimes[30] = {};
float rightMeasurements[30] = {};
float rightTimes[30] = {};
int curInd = 0;
using FeatureVector = std::array<float, NUM_FEATURES>;

void loop()
{
  if (millis() - lastMeasurement >= samplingInterval)
  {
    lastMeasurement = millis();

    if (readLeft)
    {
      leftDistance = measureDistance(lTrig, lEcho);
      leftMeasurements[curInd] = leftDistance;
      leftTimes[curInd] = millis();
    }
    else
    {
      rightDistance = measureDistance(rTrig, rEcho);
      rightMeasurements[curInd] = rightDistance;
      rightTimes[curInd] = millis();
      Serial.println(String(leftDistance) + ", " + String(rightDistance));
      curInd++;
    }

    readLeft = !readLeft;
  }

  if (curInd == 30)
  {
    curInd = 0;
    span<const float> left(leftMeasurements);
    span<const float> right(rightMeasurements);
    span<const float> leftTimes(leftMeasurements);
    span<const float> rightTimes(leftMeasurements);

    FeatureVector features = extract_features(left, right, leftTimes, rightTimes);
    normalize_features(features);
    int prediction = predict(features);
    std::string_view label = labels[prediction];
    Serial.println("Label: " + String(label.data()));
  }
}