#include <Arduino.h>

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

void loop()
{
  if (millis() - lastMeasurement >= samplingInterval)
  {
    lastMeasurement = millis();

    if (readLeft)
    {
      leftDistance = measureDistance(lTrig, lEcho);
    }
    else
    {
      rightDistance = measureDistance(rTrig, rEcho);
    }

    readLeft = !readLeft;
  }
}