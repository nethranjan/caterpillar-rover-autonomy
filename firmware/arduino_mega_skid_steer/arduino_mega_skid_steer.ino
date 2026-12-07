/*
 * Arduino Mega 2560 Firmware for 4WD Skid-Steer Caterpillar Rover
 * Encoder-Only Autonomous Waypoint Navigation + Legacy Bridge Compatibility
 *
 * Hardware:
 *   - Arduino Mega 2560
 *   - 4x DC Geared Motors + 4x BTS7960B H-Bridge Motor Drivers (RPWM + LPWM)
 *   - 4x Quadrature Wheel Encoders (Ch A on hardware interrupt pins, Ch B on digital pins)
 *   - Physical E-STOP (Active-LOW with INPUT_PULLUP, or configurable)
 *   - USB Serial @ 115200 baud
 *
 * IMPORTANT:
 *   Before driving on the ground, verify pin mappings, set ENCODER_CPR_* using Test 1
 *   (Encoder Counting Test), and verify MOTOR_DIR_* / ENC_DIR_* with wheels raised (Test 2).
 *   Do NOT invent calibration constants. When ENCODER_CPR_* == 0 (uncalibrated),
 *   closed-loop velocity commands (CMD / WCMD) hold motors at 0 for safety.
 */

#include <Arduino.h>
#include <Servo.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

// ======================== HARDWARE CONFIGURATION ========================
// BTS7960B PWM Pins (Mega PWM pins 5..12 avoid Timer0 millis() pin 4/13)
#define FL_RPWM_PIN  5
#define FL_LPWM_PIN  6
#define FR_RPWM_PIN  7
#define FR_LPWM_PIN  8
#define RL_RPWM_PIN  9
#define RL_LPWM_PIN  10
#define RR_RPWM_PIN  11
#define RR_LPWM_PIN  12

// Optional shared BTS7960B R_EN/L_EN pin (-1 if tied directly to 5V)
#define MOTOR_ENABLE_PIN -1

// Wheel Encoder Pins (Mega External Interrupts: 2, 3, 18, 19; I2C 20/21 left free)
#define ENC_FL_A_PIN  2
#define ENC_FL_B_PIN  22
#define ENC_FR_A_PIN  3
#define ENC_FR_B_PIN  24
#define ENC_RL_A_PIN  18
#define ENC_RL_B_PIN  26
#define ENC_RR_A_PIN  19
#define ENC_RR_B_PIN  28

// Physical Emergency Stop Pin (wired NC to GND with INPUT_PULLUP: HIGH = triggered/open)
#define ESTOP_PIN         30
#define ESTOP_ACTIVE_HIGH 1   // 1 if NC switch opens to HIGH on press; 0 if NO switch pulls LOW

// Configure only after checking actual wiring and servo travel (0.0=stowed -> 1.0=45 deg dig tilt). -1 disables output.
#define HINGE_SERVO_PIN -1
#define HINGE_RAISED_US 0
#define HINGE_LOWERED_US 0
Servo hinge_servo;

// ======================== CALIBRATION PARAMETERS ========================
// UNCALIBRATED DEFAULTS (0 = disabled until calibrated on physical rover via Test 1 & 2)
#define WHEEL_RADIUS_M    0.100f  // Nominal CAD radius (m) - MEASURE ACTUAL WHEEL
#define TRACK_WIDTH_M     0.570f  // Nominal CAD track width (m) - MEASURE ACTUAL TRACK
#define GEAR_RATIO        1.0f    // Set if CPR below is motor-shaft CPR instead of wheel-shaft CPR

// Set exact counts per wheel-shaft revolution measured in Test 1 (0 blocks closed-loop drive)
#define ENCODER_CPR_FL    0L
#define ENCODER_CPR_FR    0L
#define ENCODER_CPR_RL    0L
#define ENCODER_CPR_RR    0L

// Sign adjustments (+1 or -1) verified during Test 1 & Test 2 (wheels raised)
#define ENC_DIR_FL        1
#define ENC_DIR_FR        1
#define ENC_DIR_RL        1
#define ENC_DIR_RR        1

#define MOTOR_DIR_FL      1
#define MOTOR_DIR_FR      1
#define MOTOR_DIR_RL      1
#define MOTOR_DIR_RR      1

// ======================== CONTROL & SAFETY LIMITS =======================
#define SERIAL_BAUD       115200
#define CONTROL_PERIOD_MS 20UL    // 50 Hz motor PID loop
#define TEL_PERIOD_MS     40UL    // 25 Hz serial telemetry
#define CMD_TIMEOUT_MS    500UL   // Stop all motors if no command for 500 ms

#define MAX_WHEEL_MPS     0.25f   // Firmware hard ceiling for safety during encoder experiments
#define MAX_PWM_DUTY      180     // Cap PWM duty (0..255) during initial testing
#define MAX_TEST_PWM      110     // Cap open-loop PWM command for raised-wheel Test 2

// Per-wheel PI + Feedforward velocity gains (tune after CPR is calibrated)
#define WHEEL_FF_PWM_PER_MPS  220.0f
#define WHEEL_KP              140.0f
#define WHEEL_KI              80.0f
#define WHEEL_I_CLAMP         90.0f

// ============================ STATE & GLOBALS ===========================
volatile int32_t g_enc_fl = 0;
volatile int32_t g_enc_fr = 0;
volatile int32_t g_enc_rl = 0;
volatile int32_t g_enc_rr = 0;

int32_t prev_c_fl = 0, prev_c_fr = 0, prev_c_rl = 0, prev_c_rr = 0;
float meas_v_fl = 0.0f, meas_v_fr = 0.0f, meas_v_rl = 0.0f, meas_v_rr = 0.0f;

enum ControlMode {
  MODE_IDLE = 0,
  MODE_VELOCITY_CLOSED_LOOP = 1,
  MODE_RAW_PWM_TEST = 2
};

ControlMode ctrl_mode = MODE_IDLE;
float target_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};   // FL, FR, RL, RR (m/s)
int16_t test_pwm[4] = {0, 0, 0, 0};              // FL, FR, RL, RR (-255..255)
float integral_err[4] = {0.0f, 0.0f, 0.0f, 0.0f};

bool estop_latched = false;
unsigned long last_cmd_ms = 0;
unsigned long last_ctrl_ms = 0;
unsigned long last_tel_ms = 0;

char rx_buf[128];
uint8_t rx_len = 0;

// =============================== ENCODER ISRS ===========================
void isrEncFL() {
  int8_t dir = (digitalRead(ENC_FL_B_PIN) == HIGH) ? 1 : -1;
  g_enc_fl += (int32_t)(dir * ENC_DIR_FL);
}

void isrEncFR() {
  int8_t dir = (digitalRead(ENC_FR_B_PIN) == HIGH) ? 1 : -1;
  g_enc_fr += (int32_t)(dir * ENC_DIR_FR);
}

void isrEncRL() {
  int8_t dir = (digitalRead(ENC_RL_B_PIN) == HIGH) ? 1 : -1;
  g_enc_rl += (int32_t)(dir * ENC_DIR_RL);
}

void isrEncRR() {
  int8_t dir = (digitalRead(ENC_RR_B_PIN) == HIGH) ? 1 : -1;
  g_enc_rr += (int32_t)(dir * ENC_DIR_RR);
}

// ============================== MOTOR HELPERS ===========================
void setBTS7960(uint8_t rpwm_pin, uint8_t lpwm_pin, int16_t pwm, int8_t dir_sign) {
  int16_t cmd = pwm * (int16_t)dir_sign;
  if (cmd > MAX_PWM_DUTY) cmd = MAX_PWM_DUTY;
  if (cmd < -MAX_PWM_DUTY) cmd = -MAX_PWM_DUTY;

  if (cmd > 0) {
    analogWrite(lpwm_pin, 0);
    analogWrite(rpwm_pin, (uint8_t)cmd);
  } else if (cmd < 0) {
    analogWrite(rpwm_pin, 0);
    analogWrite(lpwm_pin, (uint8_t)(-cmd));
  } else {
    analogWrite(rpwm_pin, 0);
    analogWrite(lpwm_pin, 0);
  }
}

void stopAllMotors() {
  ctrl_mode = MODE_IDLE;
  for (int i = 0; i < 4; ++i) {
    target_v[i] = 0.0f;
    test_pwm[i] = 0;
    integral_err[i] = 0.0f;
  }
  analogWrite(FL_RPWM_PIN, 0); analogWrite(FL_LPWM_PIN, 0);
  analogWrite(FR_RPWM_PIN, 0); analogWrite(FR_LPWM_PIN, 0);
  analogWrite(RL_RPWM_PIN, 0); analogWrite(RL_LPWM_PIN, 0);
  analogWrite(RR_RPWM_PIN, 0); analogWrite(RR_LPWM_PIN, 0);
  if (MOTOR_ENABLE_PIN >= 0) {
    digitalWrite(MOTOR_ENABLE_PIN, LOW);
  }
}

bool readPhysicalEstop() {
  int raw = digitalRead(ESTOP_PIN);
  return ESTOP_ACTIVE_HIGH ? (raw == HIGH) : (raw == LOW);
}

bool encodersCalibrated() {
  return (ENCODER_CPR_FL > 0L && ENCODER_CPR_FR > 0L &&
          ENCODER_CPR_RL > 0L && ENCODER_CPR_RR > 0L &&
          WHEEL_RADIUS_M > 0.0f && TRACK_WIDTH_M > 0.0f && GEAR_RATIO > 0.0f);
}

float countsToMeters(int32_t dc, int32_t cpr) {
  if (cpr <= 0L) return 0.0f;
  const float circ = 2.0f * 3.14159265f * WHEEL_RADIUS_M;
  return ((float)dc * circ) / ((float)cpr * GEAR_RATIO);
}

int16_t runWheelPI(uint8_t idx, float v_ref, float v_meas, float dt_s) {
  if (fabsf(v_ref) < 0.005f) {
    integral_err[idx] = 0.0f;
    return 0;
  }
  float err = v_ref - v_meas;
  integral_err[idx] += err * dt_s;
  if (integral_err[idx] > WHEEL_I_CLAMP / WHEEL_KI) integral_err[idx] = WHEEL_I_CLAMP / WHEEL_KI;
  if (integral_err[idx] < -WHEEL_I_CLAMP / WHEEL_KI) integral_err[idx] = -WHEEL_I_CLAMP / WHEEL_KI;

  float out = (v_ref * WHEEL_FF_PWM_PER_MPS) + (WHEEL_KP * err) + (WHEEL_KI * integral_err[idx]);
  if (out > (float)MAX_PWM_DUTY) out = (float)MAX_PWM_DUTY;
  if (out < -(float)MAX_PWM_DUTY) out = -(float)MAX_PWM_DUTY;
  return (int16_t)lroundf(out);
}

// ============================= SERIAL PARSER ============================
float clampWheelVel(float v) {
  if (v > MAX_WHEEL_MPS) return MAX_WHEEL_MPS;
  if (v < -MAX_WHEEL_MPS) return -MAX_WHEEL_MPS;
  return v;
}

void processSerialLine(char *line) {
  if (strncmp(line, "RST", 3) == 0) {
    stopAllMotors();
    noInterrupts();
    g_enc_fl = 0; g_enc_fr = 0; g_enc_rl = 0; g_enc_rr = 0;
    interrupts();
    prev_c_fl = 0; prev_c_fr = 0; prev_c_rl = 0; prev_c_rr = 0;
    return;
  }

  if (strncmp(line, "ESTOP_CLR", 9) == 0) {
    if (!readPhysicalEstop()) {
      estop_latched = false;
    }
    stopAllMotors();
    return;
  }

  if (strncmp(line, "CMD,", 4) == 0) {
    // Legacy + standard protocol: CMD,<vx>,<wz>,<conv_duty>,<dump_flag>,<conv_angle>
    char *tok = strtok(line + 4, ",");
    if (!tok) return;
    float vx = atof(tok);
    tok = strtok(NULL, ",");
    if (!tok) return;
    float wz = atof(tok);
    tok = strtok(NULL, ",");
    float conveyor = tok ? atof(tok) : 0.0f;
    tok = strtok(NULL, ",");
    bool dump = tok && atoi(tok) != 0;
    tok = strtok(NULL, ",");
    float hinge = tok ? atof(tok) : 0.0f;
    if (!isfinite(vx) || !isfinite(wz) || !isfinite(hinge) || !isfinite(conveyor)) {
      stopAllMotors();
      return;
    }
    // Conveyor/hopper drivers are not wired in this encoder firmware.
    // Never silently accept an unsupported excavation command.
    if (fabsf(conveyor) > .001f || dump) {
      stopAllMotors();
      Serial.println("ERR,EXCAVATION_IO_UNCONFIGURED");
      return;
    }
    if (hinge_servo.attached() && !estop_latched) {
      float position = constrain(hinge, 0.0f, 1.0f);
      hinge_servo.writeMicroseconds((int)(HINGE_RAISED_US + position * (HINGE_LOWERED_US - HINGE_RAISED_US)));
    } else if (fabsf(hinge) > .001f) {
      stopAllMotors();
      Serial.println("ERR,HINGE_SERVO_UNCONFIGURED");
      return;
    }

    last_cmd_ms = millis();
    if (estop_latched || !encodersCalibrated()) {
      stopAllMotors();
      return;
    }
    float half_w = 0.5f * TRACK_WIDTH_M;
    float v_left = clampWheelVel(vx - wz * half_w);
    float v_right = clampWheelVel(vx + wz * half_w);
    target_v[0] = v_left;
    target_v[1] = v_right;
    target_v[2] = v_left;
    target_v[3] = v_right;
    ctrl_mode = MODE_VELOCITY_CLOSED_LOOP;
    return;
  }

  if (strncmp(line, "WCMD,", 5) == 0) {
    // Individual wheel velocity targets (m/s): WCMD,<fl>,<fr>,<rl>,<rr>
    float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    char *tok = strtok(line + 5, ",");
    for (int i = 0; i < 4; ++i) {
      if (!tok) return;
      vals[i] = clampWheelVel(atof(tok));
      tok = strtok(NULL, ",");
    }
    last_cmd_ms = millis();
    if (estop_latched || !encodersCalibrated()) {
      stopAllMotors();
      return;
    }
    for (int i = 0; i < 4; ++i) target_v[i] = vals[i];
    ctrl_mode = MODE_VELOCITY_CLOSED_LOOP;
    return;
  }

  if (strncmp(line, "PWM,", 4) == 0) {
    // Raised-wheel open-loop motor direction test ONLY: PWM,<fl>,<fr>,<rl>,<rr>
    int16_t pvals[4] = {0, 0, 0, 0};
    char *tok = strtok(line + 4, ",");
    for (int i = 0; i < 4; ++i) {
      if (!tok) return;
      int p = atoi(tok);
      if (p > MAX_TEST_PWM) p = MAX_TEST_PWM;
      if (p < -MAX_TEST_PWM) p = -MAX_TEST_PWM;
      pvals[i] = (int16_t)p;
      tok = strtok(NULL, ",");
    }
    last_cmd_ms = millis();
    if (estop_latched) {
      stopAllMotors();
      return;
    }
    for (int i = 0; i < 4; ++i) test_pwm[i] = pvals[i];
    ctrl_mode = MODE_RAW_PWM_TEST;
    return;
  }
}

void pollSerial() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      rx_buf[rx_len] = '\0';
      if (rx_len > 0) {
        processSerialLine(rx_buf);
      }
      rx_len = 0;
    } else if (rx_len < sizeof(rx_buf) - 1) {
      rx_buf[rx_len++] = c;
    } else {
      rx_len = 0;  // Overflow safety reset
    }
  }
}

// =============================== SETUP & LOOP ===========================
void setup() {
  if (HINGE_SERVO_PIN >= 0 && HINGE_RAISED_US >= 500 && HINGE_RAISED_US <= 2500 &&
      HINGE_LOWERED_US >= 500 && HINGE_LOWERED_US <= 2500) {
    hinge_servo.attach(HINGE_SERVO_PIN);
    hinge_servo.writeMicroseconds(HINGE_RAISED_US);
  }
  Serial.begin(SERIAL_BAUD);

  pinMode(FL_RPWM_PIN, OUTPUT); pinMode(FL_LPWM_PIN, OUTPUT);
  pinMode(FR_RPWM_PIN, OUTPUT); pinMode(FR_LPWM_PIN, OUTPUT);
  pinMode(RL_RPWM_PIN, OUTPUT); pinMode(RL_LPWM_PIN, OUTPUT);
  pinMode(RR_RPWM_PIN, OUTPUT); pinMode(RR_LPWM_PIN, OUTPUT);
  if (MOTOR_ENABLE_PIN >= 0) {
    pinMode(MOTOR_ENABLE_PIN, OUTPUT);
  }

  pinMode(ENC_FL_A_PIN, INPUT_PULLUP); pinMode(ENC_FL_B_PIN, INPUT_PULLUP);
  pinMode(ENC_FR_A_PIN, INPUT_PULLUP); pinMode(ENC_FR_B_PIN, INPUT_PULLUP);
  pinMode(ENC_RL_A_PIN, INPUT_PULLUP); pinMode(ENC_RL_B_PIN, INPUT_PULLUP);
  pinMode(ENC_RR_A_PIN, INPUT_PULLUP); pinMode(ENC_RR_B_PIN, INPUT_PULLUP);

  pinMode(ESTOP_PIN, INPUT_PULLUP);

  attachInterrupt(digitalPinToInterrupt(ENC_FL_A_PIN), isrEncFL, RISING);
  attachInterrupt(digitalPinToInterrupt(ENC_FR_A_PIN), isrEncFR, RISING);
  attachInterrupt(digitalPinToInterrupt(ENC_RL_A_PIN), isrEncRL, RISING);
  attachInterrupt(digitalPinToInterrupt(ENC_RR_A_PIN), isrEncRR, RISING);

  stopAllMotors();
  last_cmd_ms = millis();
  last_ctrl_ms = millis();
  last_tel_ms = millis();
}

void loop() {
  pollSerial();

  const unsigned long now_ms = millis();
  if (readPhysicalEstop()) {
    estop_latched = true;
    stopAllMotors();
  }

  if ((now_ms - last_cmd_ms) > CMD_TIMEOUT_MS) {
    stopAllMotors();
  }

  // 50 Hz velocity estimation & motor control
  if ((now_ms - last_ctrl_ms) >= CONTROL_PERIOD_MS) {
    float dt_s = (float)(now_ms - last_ctrl_ms) * 0.001f;
    last_ctrl_ms = now_ms;
    if (dt_s <= 0.0f || dt_s > 0.5f) dt_s = 0.02f;

    int32_t c_fl, c_fr, c_rl, c_rr;
    noInterrupts();
    c_fl = g_enc_fl; c_fr = g_enc_fr; c_rl = g_enc_rl; c_rr = g_enc_rr;
    interrupts();

    meas_v_fl = countsToMeters(c_fl - prev_c_fl, ENCODER_CPR_FL) / dt_s;
    meas_v_fr = countsToMeters(c_fr - prev_c_fr, ENCODER_CPR_FR) / dt_s;
    meas_v_rl = countsToMeters(c_rl - prev_c_rl, ENCODER_CPR_RL) / dt_s;
    meas_v_rr = countsToMeters(c_rr - prev_c_rr, ENCODER_CPR_RR) / dt_s;
    prev_c_fl = c_fl; prev_c_fr = c_fr; prev_c_rl = c_rl; prev_c_rr = c_rr;

    if (estop_latched || ctrl_mode == MODE_IDLE) {
      stopAllMotors();
    } else if (ctrl_mode == MODE_RAW_PWM_TEST) {
      if (MOTOR_ENABLE_PIN >= 0) digitalWrite(MOTOR_ENABLE_PIN, HIGH);
      setBTS7960(FL_RPWM_PIN, FL_LPWM_PIN, test_pwm[0], MOTOR_DIR_FL);
      setBTS7960(FR_RPWM_PIN, FR_LPWM_PIN, test_pwm[1], MOTOR_DIR_FR);
      setBTS7960(RL_RPWM_PIN, RL_LPWM_PIN, test_pwm[2], MOTOR_DIR_RL);
      setBTS7960(RR_RPWM_PIN, RR_LPWM_PIN, test_pwm[3], MOTOR_DIR_RR);
    } else if (ctrl_mode == MODE_VELOCITY_CLOSED_LOOP && encodersCalibrated()) {
      if (MOTOR_ENABLE_PIN >= 0) digitalWrite(MOTOR_ENABLE_PIN, HIGH);
      int16_t p0 = runWheelPI(0, target_v[0], meas_v_fl, dt_s);
      int16_t p1 = runWheelPI(1, target_v[1], meas_v_fr, dt_s);
      int16_t p2 = runWheelPI(2, target_v[2], meas_v_rl, dt_s);
      int16_t p3 = runWheelPI(3, target_v[3], meas_v_rr, dt_s);
      setBTS7960(FL_RPWM_PIN, FL_LPWM_PIN, p0, MOTOR_DIR_FL);
      setBTS7960(FR_RPWM_PIN, FR_LPWM_PIN, p1, MOTOR_DIR_FR);
      setBTS7960(RL_RPWM_PIN, RL_LPWM_PIN, p2, MOTOR_DIR_RL);
      setBTS7960(RR_RPWM_PIN, RR_LPWM_PIN, p3, MOTOR_DIR_RR);
    } else {
      stopAllMotors();
    }
  }

  // 25 Hz serial telemetry (ENC packet + legacy TEL packet)
  if ((now_ms - last_tel_ms) >= TEL_PERIOD_MS) {
    unsigned long dt_tel_ms = now_ms - last_tel_ms;
    last_tel_ms = now_ms;

    int32_t c_fl, c_fr, c_rl, c_rr;
    noInterrupts();
    c_fl = g_enc_fl; c_fr = g_enc_fr; c_rl = g_enc_rl; c_rr = g_enc_rr;
    interrupts();

    int estop_i = estop_latched ? 1 : 0;
    Serial.print("ENC,");
    Serial.print(dt_tel_ms); Serial.print(",");
    Serial.print(c_fl); Serial.print(",");
    Serial.print(c_fr); Serial.print(",");
    Serial.print(c_rl); Serial.print(",");
    Serial.print(c_rr); Serial.print(",");
    Serial.print(meas_v_fl, 4); Serial.print(",");
    Serial.print(meas_v_fr, 4); Serial.print(",");
    Serial.print(meas_v_rl, 4); Serial.print(",");
    Serial.print(meas_v_rr, 4); Serial.print(",");
    Serial.println(estop_i);

    float v_left = 0.5f * (meas_v_fl + meas_v_rl);
    float v_right = 0.5f * (meas_v_fr + meas_v_rr);
    float v_enc = 0.5f * (v_left + v_right);
    float w_enc = (TRACK_WIDTH_M > 0.0f) ? ((v_right - v_left) / TRACK_WIDTH_M) : 0.0f;

    Serial.print("TEL,");
    Serial.print(v_enc, 4); Serial.print(",");
    Serial.print(w_enc, 4); Serial.print(",");
    // Unsupported sensors are invalid, never fabricated healthy measurements.
    Serial.print("nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,");
    Serial.print(estop_i); Serial.println(",nan,nan");
  }
}
