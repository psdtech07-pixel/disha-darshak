#include <Arduino.h>

constexpr uint8_t DIR_PIN = 12;
constexpr uint8_t STEP_PIN = 14;
constexpr uint32_t MIN_STEP_INTERVAL_US = 400;
constexpr uint32_t MAX_STEP_INTERVAL_US = 100000;
constexpr uint32_t POSITION_REPORT_INTERVAL = 100;
constexpr size_t COMMAND_BUFFER_SIZE = 80;

long currentStepPosition = 0;
long stepsRemaining = 0;
int8_t moveDirection = 1;
uint32_t stepIntervalUs = 1200;
uint32_t lastStepUs = 0;
uint32_t stepsSinceReport = 0;
bool moving = false;
char commandBuffer[COMMAND_BUFFER_SIZE];
size_t commandLength = 0;
bool commandOverflow = false;

void stopMove(const char *response) {
  moving = false;
  digitalWrite(STEP_PIN, LOW);
  Serial.print(response);
  Serial.print(' ');
  Serial.println(currentStepPosition);
}

void processCommand(char *command) {
  long requestedSteps;
  unsigned long requestedDelay;
  char extra;

  if (strcmp(command, "STOP") == 0) {
    stopMove("STOPPED");
    return;
  }
  if (strcmp(command, "ZERO") == 0) {
    if (moving) {
      Serial.println("ERR BUSY");
      return;
    }
    currentStepPosition = 0;
    Serial.println("ZEROED 0");
    return;
  }
  if (strcmp(command, "PING") == 0) {
    Serial.print("PONG ");
    Serial.println(currentStepPosition);
    return;
  }
  if (sscanf(command, "MOVE %ld %lu %c", &requestedSteps, &requestedDelay, &extra) != 2) {
    Serial.println("ERR COMMAND");
    return;
  }
  if (moving) {
    Serial.println("ERR BUSY");
    return;
  }
  if (requestedSteps == 0 || requestedSteps < -10000000L || requestedSteps > 10000000L ||
      requestedDelay < MIN_STEP_INTERVAL_US || requestedDelay > MAX_STEP_INTERVAL_US) {
    Serial.println("ERR RANGE");
    return;
  }

  moveDirection = requestedSteps > 0 ? 1 : -1;
  stepsRemaining = requestedSteps > 0 ? requestedSteps : -requestedSteps;
  stepIntervalUs = static_cast<uint32_t>(requestedDelay);
  stepsSinceReport = 0;
  digitalWrite(DIR_PIN, moveDirection > 0 ? HIGH : LOW);
  lastStepUs = micros();
  moving = true;
}

void readSerialCommands() {
  while (Serial.available() > 0) {
    const char incoming = static_cast<char>(Serial.read());
    if (incoming == '\n') {
      if (commandOverflow) {
        Serial.println("ERR COMMAND_TOO_LONG");
      } else {
        commandBuffer[commandLength] = '\0';
        if (commandLength > 0 && commandBuffer[commandLength - 1] == '\r') {
          commandBuffer[--commandLength] = '\0';
        }
        if (commandLength > 0) {
          processCommand(commandBuffer);
        }
      }
      commandLength = 0;
      commandOverflow = false;
    } else if (!commandOverflow) {
      if (commandLength + 1 < COMMAND_BUFFER_SIZE) {
        commandBuffer[commandLength++] = incoming;
      } else {
        commandOverflow = true;
      }
    }
  }
}

void setup() {
  pinMode(DIR_PIN, OUTPUT);
  pinMode(STEP_PIN, OUTPUT);
  digitalWrite(STEP_PIN, LOW);
  Serial.begin(115200);
}

void loop() {
  readSerialCommands();

  if (!moving || static_cast<uint32_t>(micros() - lastStepUs) < stepIntervalUs) {
    return;
  }

  digitalWrite(STEP_PIN, HIGH);
  delayMicroseconds(3);
  digitalWrite(STEP_PIN, LOW);
  currentStepPosition += moveDirection;
  --stepsRemaining;
  lastStepUs = micros();

  if (++stepsSinceReport >= POSITION_REPORT_INTERVAL && stepsRemaining > 0) {
    stepsSinceReport = 0;
    Serial.print("POS ");
    Serial.println(currentStepPosition);
  }
  if (stepsRemaining == 0) {
    stopMove("DONE");
  }
}
