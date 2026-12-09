/*
 * Arduino Mega 2560 Firmware for 4WD Skid-Steer Caterpillar Rover
 * Real-World Pin-to-Pin Hardware + ROS 2 Autonomy Bridge Compatibility
 *
 * Hardware & Pin Map (Arduino Mega 2560):
 *   - M1 Front Left  BTS7960: RPWM=10, LPWM=11, EN(R_EN+L_EN)=22, INVERT=false
 *   - M2 Rear Left   BTS7960: RPWM=6,  LPWM=7,  EN(R_EN+L_EN)=23, INVERT=false
 *   - M3 Front Right BTS7960: RPWM=8,  LPWM=9,  EN(R_EN+L_EN)=24, INVERT=true
 *   - M4 Rear Right  BTS7960: RPWM=45, LPWM=44, EN(R_EN+L_EN)=46, INVERT=true
 *   - Conveyor       BTS7960: RPWM=12, LPWM=13 (LOW / fwd only), EN(R_EN+L_EN)=31
 *   - Excavator Servo (RKI-1248): Signal=5 (external 6-8.4V + common GND)
 *       Driven via hardware Timer3 OC3A @ 50 Hz (16-bit, 0.5 us resolution)
 *       instead of <Servo.h>, because <Servo.h> hijacks Timer5 on Mega 2560
 *       and disables analogWrite() PWM on M4 Rear Right pins 44 & 45!
 *   - Wheel Encoders (Ch A interrupts: 2, 3, 18, 19; Ch B: 25, 27, 29, 37)
 *   - Physical E-STOP auxiliary monitor: Pin 30 (INPUT_PULLUP)
 *   - I2C ToF bus: SDA=20, SCL=21 (XSHUT: 32..36); SPI IMU: 50..53
 *
 * Serial Protocols (@ 19200 baud, 350 ms failsafe):
 *   1) Direct Ares/Python teleop:  D,<left>,<right>,<servo_deg>,<conveyor>\n
 *      - left, right in [-255..255]
 *      - servo_deg in [0..180] (starts at 90, held on failsafe)
 *      - conveyor: 0=OFF, 1=CONVEYOR_SPEED (80), 2..255=explicit forward PWM
 *   2) ROS 2 Autonomy Bridge:
 *      - CMD,<vx>,<wz>,<conv_duty>,<dump_flag>,<conv_angle>\n
 *      - WCMD,<fl>,<fr>,<rl>,<rr>\n
 *      - PWM,<fl>,<fr>,<rl>,<rr>\n  (raised-wheel test only)
 *      - RST\n / ESTOP_CLR\n
 *
 * IMPORTANT:
 *   Always verify wheel directions with wheels raised and hardware E-stop ready.
 *   Keep ENCODER_CPR_* == 0 until measured on the physical rover (blocks closed-loop CMD/WCMD).
 */

#include <Arduino.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

// ======================== HARDWARE PIN CONFIGURATION ====================
// 4x Drive Motor BTS7960 Drivers (R_EN + L_EN jumpered to each EN pin)
#define M1_FL_RPWM_PIN  10
#define M1_FL_LPWM_PIN  11
#define M1_FL_EN_PIN    22

#define M2_RL_RPWM_PIN  6
#define M2_RL_LPWM_PIN  7
#define M2_RL_EN_PIN    23

#define M3_FR_RPWM_PIN  8
#define M3_FR_LPWM_PIN  9
#define M3_FR_EN_PIN    24

#define M4_RR_RPWM_PIN  45
#define M4_RR_LPWM_PIN  44
#define M4_RR_EN_PIN    46

// Provisional motor orientation inversions (verify with wheels raised)
const bool M1_INVERT = false;
const bool M2_INVERT = false;
const bool M3_INVERT = true;
const bool M4_INVERT = true;

// Conveyor Motor BTS7960 Driver (forward only: RPWM=12, LPWM=13 kept LOW)
#define CONVEYOR_RPWM_PIN  12
#define CONVEYOR_LPWM_PIN  13
#define CONVEYOR_EN_PIN    31
const int CONVEYOR_SPEED = 80;       // Default PWM (0..255) for binary D,...,1
const int CONVEYOR_MAX_PWM = 160;    // Safety cap for proportional ROS duty (0..1)

// Excavator Servo (ROBOKITS RKI-1248 digital servo on Mega Pin 5 / OC3A)
#define SERVO_PIN         5
#define SERVO_MIN_DEG     0
#define SERVO_MAX_DEG     180
#define SERVO_INIT_DEG    90
#define SERVO_MIN_US      500        // 0 deg pulse width (us)
#define SERVO_MAX_US      2500       // 180 deg pulse width (us)
// ROS normalized hinge [0.0=raised .. 1.0=45 deg dig] mapped to servo degrees
#define SERVO_ROS_RAISED_DEG  90
#define SERVO_ROS_LOWERED_DEG 135

// Wheel Encoder Pins (Mega External Interrupts: 2, 3, 18, 19; I2C 20/21 free)
// Ch B moved to 25, 27, 29, 37 so pins 22, 23, 24 remain dedicated to M1..M3 EN.
#define ENC_FL_A_PIN  2
#define ENC_FL_B_PIN  25
#define ENC_FR_A_PIN  3
#define ENC_FR_B_PIN  27
#define ENC_RL_A_PIN  18
#define ENC_RL_B_PIN  29
#define ENC_RR_A_PIN  19
#define ENC_RR_B_PIN  37

// Physical Emergency Stop Auxiliary Monitor Pin (NC to GND with INPUT_PULLUP)
#define ESTOP_PIN         30
#define ESTOP_ACTIVE_HIGH 1   // 1 if NC switch opens to HIGH on press; 0 if NO switch pulls LOW

// Hopper dump actuator not yet wired in physical harness (0 = disabled, triggers fault if commanded)
#define HOPPER_DUMP_CONFIGURED 0

// ======================== CALIBRATION PARAMETERS ========================
// UNCALIBRATED DEFAULTS (0 = disabled until calibrated on physical rover)
#define WHEEL_RADIUS_M    0.100f  // 20 cm wheel diameter
#define TRACK_WIDTH_M     0.570f  // Nominal CAD track width (m) - MEASURE ACTUAL TRACK
#define GEAR_RATIO        1.0f    // Set if CPR below is motor-shaft CPR instead of wheel-shaft CPR

// Set exact counts per wheel-shaft revolution measured in Test 1 (0 blocks closed-loop CMD/WCMD)
#define ENCODER_CPR_FL    0L
#define ENCODER_CPR_FR    0L
#define ENCODER_CPR_RL    0L
#define ENCODER_CPR_RR    0L

// Sign adjustments (+1 or -1) verified during Test 1 & Test 2 (wheels raised)
#define ENC_DIR_FL        1
#define ENC_DIR_FR        1
#define ENC_DIR_RL        1
#define ENC_DIR_RR        1

// ======================== CONTROL & SAFETY LIMITS =======================
#define SERIAL_BAUD       19200
#define CONTROL_PERIOD_MS 20UL    // 50 Hz motor control loop
#define TEL_PERIOD_MS     80UL    // 12.5 Hz serial telemetry (safe within 19200 baud)
#define FAILSAFE_MS       350UL   // Stop drive motors & conveyor if no valid packet for 350 ms

#define MAX_WHEEL_MPS     0.25f   // Firmware hard ceiling for safety during encoder experiments
#define MAX_PWM_DUTY      180     // Cap closed-loop PWM duty (0..255) during initial testing
#define MAX_DIRECT_PWM    255     // Direct D,left,right teleop PWM limit (-255..255)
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
  MODE_RAW_PWM_TEST = 2,
  MODE_DIRECT_DRIVE = 3
};

ControlMode ctrl_mode = MODE_IDLE;
float target_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};   // FL, FR, RL, RR (m/s)
int16_t test_pwm[4] = {0, 0, 0, 0};              // FL, FR, RL, RR (-255..255)
int16_t direct_pwm[4] = {0, 0, 0, 0};            // FL, FR, RL, RR (-255..255)
int16_t conveyor_pwm = 0;                        // 0..255 forward
int servoAngle = SERVO_INIT_DEG;                 // 0..180 deg, held across failsafe
float integral_err[4] = {0.0f, 0.0f, 0.0f, 0.0f};

bool estop_latched = false;
unsigned long last_cmd_ms = 0;
unsigned long last_ctrl_ms = 0;
unsigned long last_tel_ms = 0;

char rx_buf[128];
uint8_t rx_len = 0;

// ====================== HARDWARE SERVO ON TIMER3 (PIN 5) ================
// Uses Timer3 (OC3A = Mega Pin 5) so Timer5 (pins 44, 45, 46 = M4 Rear Right)
// remains 100% available for analogWrite() PWM.
void initServoTimer3() {
#if defined(TCCR3A) && defined(OCR3A) && defined(ICR3)
  pinMode(SERVO_PIN, OUTPUT);
  TCCR3A = _BV(COM3A1) | _BV(WGM31);             // Clear OC3A on match, Fast PWM (mode 14)
  TCCR3B = _BV(WGM33) | _BV(WGM32) | _BV(CS31);  // Prescaler = 8 -> 0.5 us/tick @ 16 MHz
  ICR3 = 39999;                                   // 20,000 us = 50 Hz
#endif
}

void writeServoDeg(int deg) {
  if (deg < SERVO_MIN_DEG) deg = SERVO_MIN_DEG;
  if (deg > SERVO_MAX_DEG) deg = SERVO_MAX_DEG;
  servoAngle = deg;
  long us = SERVO_MIN_US + ((long)deg * (long)(SERVO_MAX_US - SERVO_MIN_US)) / 180L;
  if (us < 500L) us = 500L;
  if (us > 2500L) us = 2500L;
#if defined(OCR3A)
  OCR3A = (uint16_t)(us * 2L);
#endif
}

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
void setBTS7960(uint8_t rpwm_pin, uint8_t lpwm_pin, uint8_t en_pin,
                int16_t pwm, bool invert, int16_t max_duty) {
  int16_t cmd = invert ? (int16_t)(-pwm) : pwm;
  if (cmd > max_duty) cmd = max_duty;
  if (cmd < -max_duty) cmd = -max_duty;

  digitalWrite(en_pin, HIGH);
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

void setConveyorPWM(int16_t pwm) {
  if (pwm <= 0 || estop_latched) {
    conveyor_pwm = 0;
    analogWrite(CONVEYOR_RPWM_PIN, 0);
    digitalWrite(CONVEYOR_LPWM_PIN, LOW);
    digitalWrite(CONVEYOR_EN_PIN, LOW);
    return;
  }
  if (pwm > 255) pwm = 255;
  conveyor_pwm = pwm;
  digitalWrite(CONVEYOR_EN_PIN, HIGH);
  digitalWrite(CONVEYOR_LPWM_PIN, LOW);
  analogWrite(CONVEYOR_RPWM_PIN, (uint8_t)conveyor_pwm);
}

void stopAllMotors() {
  ctrl_mode = MODE_IDLE;
  for (int i = 0; i < 4; ++i) {
    target_v[i] = 0.0f;
    test_pwm[i] = 0;
    direct_pwm[i] = 0;
    integral_err[i] = 0.0f;
  }
  analogWrite(M1_FL_RPWM_PIN, 0); analogWrite(M1_FL_LPWM_PIN, 0); digitalWrite(M1_FL_EN_PIN, LOW);
  analogWrite(M2_RL_RPWM_PIN, 0); analogWrite(M2_RL_LPWM_PIN, 0); digitalWrite(M2_RL_EN_PIN, LOW);
  analogWrite(M3_FR_RPWM_PIN, 0); analogWrite(M3_FR_LPWM_PIN, 0); digitalWrite(M3_FR_EN_PIN, LOW);
  analogWrite(M4_RR_RPWM_PIN, 0); analogWrite(M4_RR_LPWM_PIN, 0); digitalWrite(M4_RR_EN_PIN, LOW);
  setConveyorPWM(0);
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

  // Direct Ares/Python protocol: D,<left>,<right>,<servo_deg>,<conveyor>
  if (strncmp(line, "D,", 2) == 0) {
    char *tok = strtok(line + 2, ",");
    if (!tok) return;
    int left_cmd = constrain(atoi(tok), -MAX_DIRECT_PWM, MAX_DIRECT_PWM);
    tok = strtok(NULL, ",");
    if (!tok) return;
    int right_cmd = constrain(atoi(tok), -MAX_DIRECT_PWM, MAX_DIRECT_PWM);
    tok = strtok(NULL, ",");
    if (!tok) return;
    int srv_deg = constrain(atoi(tok), SERVO_MIN_DEG, SERVO_MAX_DEG);
    tok = strtok(NULL, ",");
    if (!tok) return;
    int conv_cmd = atoi(tok);

    last_cmd_ms = millis();
    if (estop_latched || readPhysicalEstop()) {
      estop_latched = true;
      stopAllMotors();
      return;
    }

    direct_pwm[0] = (int16_t)left_cmd;   // M1 FL
    direct_pwm[1] = (int16_t)right_cmd;  // M3 FR
    direct_pwm[2] = (int16_t)left_cmd;   // M2 RL
    direct_pwm[3] = (int16_t)right_cmd;  // M4 RR
    ctrl_mode = MODE_DIRECT_DRIVE;

    writeServoDeg(srv_deg);
    if (conv_cmd <= 0) {
      setConveyorPWM(0);
    } else if (conv_cmd == 1) {
      setConveyorPWM(CONVEYOR_SPEED);
    } else {
      setConveyorPWM(constrain(conv_cmd, 0, 255));
    }
    return;
  }

  if (strncmp(line, "CMD,", 4) == 0) {
    // ROS 2 bridge protocol: CMD,<vx>,<wz>,<conv_duty>,<dump_flag>,<conv_angle>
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
    if (dump && !HOPPER_DUMP_CONFIGURED) {
      stopAllMotors();
      Serial.println("ERR,HOPPER_DUMP_UNCONFIGURED");
      return;
    }

    last_cmd_ms = millis();
    if (estop_latched || readPhysicalEstop()) {
      estop_latched = true;
      stopAllMotors();
      return;
    }

    // Drive conveyor forward on BTS7960 (12/13/31) and servo on Pin 5
    if (conveyor > 0.02f) {
      int c_pwm = (int)lroundf(constrain(conveyor, 0.0f, 1.0f) * (float)CONVEYOR_MAX_PWM);
      if (c_pwm < CONVEYOR_SPEED) c_pwm = CONVEYOR_SPEED;
      setConveyorPWM(c_pwm);
    } else {
      setConveyorPWM(0);
    }
    float h_pos = constrain(hinge, 0.0f, 1.0f);
    int target_deg = (int)lroundf((float)SERVO_ROS_RAISED_DEG +
                                  h_pos * (float)(SERVO_ROS_LOWERED_DEG - SERVO_ROS_RAISED_DEG));
    writeServoDeg(target_deg);

    if (!encodersCalibrated()) {
      // Closed-loop velocity drive stays locked at 0 until ENCODER_CPR_* is calibrated
      ctrl_mode = MODE_IDLE;
      analogWrite(M1_FL_RPWM_PIN, 0); analogWrite(M1_FL_LPWM_PIN, 0); digitalWrite(M1_FL_EN_PIN, LOW);
      analogWrite(M2_RL_RPWM_PIN, 0); analogWrite(M2_RL_LPWM_PIN, 0); digitalWrite(M2_RL_EN_PIN, LOW);
      analogWrite(M3_FR_RPWM_PIN, 0); analogWrite(M3_FR_LPWM_PIN, 0); digitalWrite(M3_FR_EN_PIN, LOW);
      analogWrite(M4_RR_RPWM_PIN, 0); analogWrite(M4_RR_LPWM_PIN, 0); digitalWrite(M4_RR_EN_PIN, LOW);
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
  initServoTimer3();
  writeServoDeg(SERVO_INIT_DEG);

  Serial.begin(SERIAL_BAUD);

  pinMode(M1_FL_RPWM_PIN, OUTPUT); pinMode(M1_FL_LPWM_PIN, OUTPUT); pinMode(M1_FL_EN_PIN, OUTPUT);
  pinMode(M2_RL_RPWM_PIN, OUTPUT); pinMode(M2_RL_LPWM_PIN, OUTPUT); pinMode(M2_RL_EN_PIN, OUTPUT);
  pinMode(M3_FR_RPWM_PIN, OUTPUT); pinMode(M3_FR_LPWM_PIN, OUTPUT); pinMode(M3_FR_EN_PIN, OUTPUT);
  pinMode(M4_RR_RPWM_PIN, OUTPUT); pinMode(M4_RR_LPWM_PIN, OUTPUT); pinMode(M4_RR_EN_PIN, OUTPUT);

  pinMode(CONVEYOR_RPWM_PIN, OUTPUT);
  pinMode(CONVEYOR_LPWM_PIN, OUTPUT);
  pinMode(CONVEYOR_EN_PIN, OUTPUT);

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

  if ((now_ms - last_cmd_ms) > FAILSAFE_MS) {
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
    } else if (ctrl_mode == MODE_DIRECT_DRIVE) {
      setBTS7960(M1_FL_RPWM_PIN, M1_FL_LPWM_PIN, M1_FL_EN_PIN, direct_pwm[0], M1_INVERT, MAX_DIRECT_PWM);
      setBTS7960(M3_FR_RPWM_PIN, M3_FR_LPWM_PIN, M3_FR_EN_PIN, direct_pwm[1], M3_INVERT, MAX_DIRECT_PWM);
      setBTS7960(M2_RL_RPWM_PIN, M2_RL_LPWM_PIN, M2_RL_EN_PIN, direct_pwm[2], M2_INVERT, MAX_DIRECT_PWM);
      setBTS7960(M4_RR_RPWM_PIN, M4_RR_LPWM_PIN, M4_RR_EN_PIN, direct_pwm[3], M4_INVERT, MAX_DIRECT_PWM);
    } else if (ctrl_mode == MODE_RAW_PWM_TEST) {
      setBTS7960(M1_FL_RPWM_PIN, M1_FL_LPWM_PIN, M1_FL_EN_PIN, test_pwm[0], M1_INVERT, MAX_TEST_PWM);
      setBTS7960(M3_FR_RPWM_PIN, M3_FR_LPWM_PIN, M3_FR_EN_PIN, test_pwm[1], M3_INVERT, MAX_TEST_PWM);
      setBTS7960(M2_RL_RPWM_PIN, M2_RL_LPWM_PIN, M2_RL_EN_PIN, test_pwm[2], M2_INVERT, MAX_TEST_PWM);
      setBTS7960(M4_RR_RPWM_PIN, M4_RR_LPWM_PIN, M4_RR_EN_PIN, test_pwm[3], M4_INVERT, MAX_TEST_PWM);
    } else if (ctrl_mode == MODE_VELOCITY_CLOSED_LOOP && encodersCalibrated()) {
      int16_t p0 = runWheelPI(0, target_v[0], meas_v_fl, dt_s);
      int16_t p1 = runWheelPI(1, target_v[1], meas_v_fr, dt_s);
      int16_t p2 = runWheelPI(2, target_v[2], meas_v_rl, dt_s);
      int16_t p3 = runWheelPI(3, target_v[3], meas_v_rr, dt_s);
      setBTS7960(M1_FL_RPWM_PIN, M1_FL_LPWM_PIN, M1_FL_EN_PIN, p0, M1_INVERT, MAX_PWM_DUTY);
      setBTS7960(M3_FR_RPWM_PIN, M3_FR_LPWM_PIN, M3_FR_EN_PIN, p1, M3_INVERT, MAX_PWM_DUTY);
      setBTS7960(M2_RL_RPWM_PIN, M2_RL_LPWM_PIN, M2_RL_EN_PIN, p2, M2_INVERT, MAX_PWM_DUTY);
      setBTS7960(M4_RR_RPWM_PIN, M4_RR_LPWM_PIN, M4_RR_EN_PIN, p3, M4_INVERT, MAX_PWM_DUTY);
    } else {
      stopAllMotors();
    }
  }

  // Serial telemetry (ENC packet + legacy TEL packet)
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
    // Unsupported sensors remain nan, never fabricated healthy measurements.
    Serial.print("nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,");
    Serial.print(estop_i); Serial.println(",nan,nan");
  }
}
