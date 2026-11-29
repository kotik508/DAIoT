#include <Arduino.h>
#include <features.h>
#include <array>

using namespace std;

const int lTrig = 32;
const int lEcho = 34;
const int rTrig = 19;
const int rEcho = 18;
constexpr size_t NUM_FEATURES = 30;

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
      curInd++;
    }

    readLeft = !readLeft;
  }

  if (curInd == 30)
  {
    Serial.println("\n[");
    curInd = 0;
    for (int i = 0; i < size(rightMeasurements); i++)
    {
      String output = String(leftMeasurements[i]) + ", " + String(rightMeasurements[i]);
      Serial.println(output);
    }
    Serial.println("]\n");
    float left_mean = get_mean(leftMeasurements);
    float right_mean = get_mean(rightMeasurements);
    Serial.println("Left mean: " + String(left_mean));
    Serial.println("Right mean: " + String(right_mean));
    return;
  }
}