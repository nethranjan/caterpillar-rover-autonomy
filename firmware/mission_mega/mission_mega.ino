/*
 * mission_mega.ino — Single-file Arduino MEGA 2560 firmware for the simple
 * ArUco-localise -> turn -> encoder-drive mission.
 *
 * Upload ONLY this file. Requires Pololu "VL53L1X" library (already installed
 * in Arduino/libraries/VL53L1X). Do NOT include <Servo.h>: on ATmega2560
 * <Servo.h> hijacks Timer5 and kills analogWrite() PWM on M4 pins 44 and 45.
 * Servo pin 5 is driven directly by hardware Timer3 (OC3A) at 50 Hz.
 *
 * EXACT PIN MAP (M1=front left, M2=rear left, M3=front right, M4=rear right)
 * Format: RPWM, LPWM, EN, encoder A, encoder B
 *   M1 (FL): 10, 11, 22, 18, 25
 *   M2 (RL):  6,  7, 23, 19, 27
 *   M3 (FR):  8,  9, 24,  2, 28
 *   M4 (RR): 45, 44, 46,  3, 29
 *   Conveyor: RPWM=12, LPWM=13, EN=31  (kept OFF in this mission)
 *   Servo: 5 (Timer3 OC3A @ 50 Hz)
 *   ToF I2C: SDA=20, SCL=21
 *   ToF XSHUT: 32..37  *** PROVISIONAL mapping {fl, fr, l, r, rl, rr} — CONFIRM BEFORE DRIVING! ***
 *   IMU: MPU-6050 on shared I2C SDA=20, SCL=21 (addr 0x68, NO extra library needed, gyro Z only — no compass!)
 *   E-stop: 30 (INPUT_PULLUP — DO NOT DISABLE)
 *   ESP on 15/16: NOT USED in this mission (left unconfigured)
 *
 * USB SERIAL PROTOCOL (@ 115200 baud, newline-terminated, 350 ms watchdog)
 *   Host -> Mega:
 *     P,<left_pwm>,<right_pwm>          Open-loop PWM [-255..255] (raised-wheel test / SEARCH)
 *     V,<vx_mps>,<wz_rad_s>             Closed-loop velocity (REFUSED while any CPR == 0)
 *     S                                 Immediate stop
 *     SERVO,<deg>                       Move servo [0..180] via Timer3 OC3A
 *     PING                              Heartbeat (refreshes watchdog)
 *     ESTOP_CLR                         Clear latched E-stop (only if pin 30 reads safe)
 *     CAL_RESET                         Zero all 4 encoder tick counters (for CPR measurement)
 *     CAL_READ                          Print raw counts: CAL,<fl>,<rl>,<fr>,<rr>
 *     GYRO_CAL                          Re-calibrate MPU-6050 gyro Z bias while stationary
 *     CPR,<fl>,<rl>,<fr>,<rr>           Temporarily set CPR in RAM (does not persist on reboot)
 *   Mega -> Host (20 Hz):
 *     ENC,<t_ms>,<fl>,<rl>,<fr>,<rr>,<estop>
 *     TOF,<t_ms>,<fl>,<fr>,<l>,<r>,<rl>,<rr>       (metres, nan = invalid/timeout)
 *     IMU,<t_ms>,<yaw_rad>,<gz_rad_s>,<ok>         (integrated gyro Z yaw, rad; 0=missing/fault)
 *     STAT,<t_ms>,<estop>,<cpr_ok>,<tof_mask>,<wd_tripped>
 *
 * HOW TO MEASURE ENCODER CPR (NEVER GUESS):
 *   1. Upload this sketch, open Serial Monitor @ 115200 (or run `mission.py --real /dev/ttyACM0 --measure-cpr`).
 *   2. Mark each tire with tape against the chassis.
 *   3. Send `CAL_RESET`.
 *   4. Slowly rotate ONE wheel by hand exactly 10 full revolutions (more revs = lower error).
 *   5. Send `CAL_READ` -> divide that wheel's count by 10 (round to nearest integer).
 *   6. Also check sign: rolling forward must make all 4 counts INCREASE (flip ENC_*_DIR if negative).
 *   7. Put the measured integers in ENCODER_CPR_* below AND in arena.yaml, then re-upload.
 */

#include <Arduino.h>
#include <Wire.h>
#include <VL53L1X.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

// ======================= PIN CONFIGURATION ==============================
#define M1_RPWM_PIN  10
#define M1_LPWM_PIN  11
#define M1_EN_PIN    22
#define M1_ENC_A     18   // Mega INT3
#define M1_ENC_B     25

#define M2_RPWM_PIN   6
#define M2_LPWM_PIN   7
#define M2_EN_PIN    23
#define M2_ENC_A     19   // Mega INT2
#define M2_ENC_B     27

#define M3_RPWM_PIN   8
#define M3_LPWM_PIN   9
#define M3_EN_PIN    24
#define M3_ENC_A      2   // Mega INT4
#define M3_ENC_B     28

#define M4_RPWM_PIN  45
#define M4_LPWM_PIN  44
#define M4_EN_PIN    46
#define M4_ENC_A      3   // Mega INT5
#define M4_ENC_B     29

// Conveyor (kept safely OFF/disabled during this mission)
#define CONV_RPWM_PIN 12
#define CONV_LPWM_PIN 13
#define CONV_EN_PIN   31

// Servo on Pin 5 (OC3A hardware PWM — Timer3, leaves Timer5 free for M4 pins 44/45!)
#define SERVO_PIN      5
#define SERVO_INIT_DEG 90
#define SERVO_MIN_US   500
#define SERVO_MAX_US   2500

// E-stop on Pin 30 (keep wired; never disable!)
// Set ESTOP_ACTIVE_HIGH = 1 for NC switch to GND (opening pulls pin HIGH on press).
// Set ESTOP_ACTIVE_HIGH = 0 for NO switch to GND (closing pulls pin LOW on press).
#define ESTOP_PIN         30
#define ESTOP_ACTIVE_HIGH  1

// ToF I2C = SDA 20 / SCL 21; XSHUT = pins 32..37
// *** PROVISIONAL ORDER {fl, fr, l, r, rl, rr} — UPDATE ONCE CONFIRMED! ***
#define TOF_COUNT 6
const uint8_t TOF_XSHUT_PIN[TOF_COUNT] = {32, 33, 34, 35, 36, 37};
const uint8_t TOF_ADDR[TOF_COUNT]      = {0x30, 0x31, 0x32, 0x33, 0x34, 0x35};

// Motor & encoder directions (verify on raised wheels before driving on ground!)
const bool M1_INVERT = false;   // FL
const bool M2_INVERT = false;   // RL
const bool M3_INVERT = true;    // FR
const bool M4_INVERT = true;    // RR

const int8_t ENC_DIR_M1 =  1;   // FL: must count + when wheel spins forward
const int8_t ENC_DIR_M2 =  1;   // RL
const int8_t ENC_DIR_M3 = -1;   // FR
const int8_t ENC_DIR_M4 = -1;   // RR

// ======================= CALIBRATION (UNKNOWN — DO NOT GUESS) ===========
// Keep at 0 until measured with CAL_RESET / CAL_READ on the physical rover.
// Closed-loop V,<vx>,<wz> commands are BLOCKED while any CPR == 0.
long ENCODER_CPR_FL = 0;
long ENCODER_CPR_RL = 0;
long ENCODER_CPR_FR = 0;
long ENCODER_CPR_RR = 0;

// Physical rover geometry (verify track width with tape measure!)
const float WHEEL_RADIUS_M  = 0.100f;
const float TRACK_WIDTH_M   = 0.430f;
const float MAX_WHEEL_MPS   = 0.55f;    // conservative ceiling for velocity->PWM feedforward
const int   MAX_CMD_PWM     = 180;      // safety cap [-180..180]
const float WHEEL_KP_PWM    = 140.0f;   // proportional trim (PWM per m/s error)

// Timing & watchdogs
const unsigned long SERIAL_BAUD       = 115200UL;
const unsigned long SERIAL_TIMEOUT_MS = 350UL;
const unsigned long TELEM_PERIOD_MS   = 50UL;     // 20 Hz telemetry
const unsigned long TOF_PERIOD_MS     = 80UL;     // continuous VL53L1X inter-measurement

// ======================= RUNTIME STATE ==================================
volatile long g_enc_fl = 0;
volatile long g_enc_rl = 0;
volatile long g_enc_fr = 0;
volatile long g_enc_rr = 0;

VL53L1X g_tof[TOF_COUNT];
bool    g_tof_ok[TOF_COUNT] = {false, false, false, false, false, false};
float   g_tof_m[TOF_COUNT]  = {NAN, NAN, NAN, NAN, NAN, NAN};
uint8_t g_tof_mask = 0;

bool g_estop_latched = false;
bool g_wd_tripped    = false;
unsigned long g_last_cmd_ms = 0;
unsigned long g_last_telem_ms = 0;
unsigned long g_last_ctrl_ms = 0;
long g_prev_fl = 0, g_prev_rl = 0, g_prev_fr = 0, g_prev_rr = 0;

// MPU-6050 IMU on shared I2C (SDA=20, SCL=21, addr=0x68; gyro Z only, no compass)
#define MPU_ADDR            0x68
#define MPU_REG_CONFIG      0x1A
#define MPU_REG_GYRO_CONFIG 0x1B
#define MPU_REG_GYRO_ZOUT_H 0x47
#define MPU_REG_PWR_MGMT_1  0x6B
#define MPU_REG_WHO_AM_I    0x75
// FS_SEL=1 (+/-500 deg/s) -> 65.5 LSB per deg/s
const float MPU_LSB_PER_DPS = 65.5f;
const float DEG2RAD         = 0.01745329252f;
const unsigned long IMU_POLL_MS = 10UL;   // 100 Hz gyro integration on Mega

bool  g_imu_ok         = false;
float g_gz_bias_rad_s  = 0.0f;
float g_gz_rad_s       = 0.0f;
float g_imu_yaw_rad    = 0.0f;
unsigned long g_last_imu_ms = 0;

// Active command state
enum CmdMode { MODE_STOP = 0, MODE_PWM = 1, MODE_VEL = 2 };
CmdMode g_mode = MODE_STOP;
int   g_cmd_pwm_l = 0, g_cmd_pwm_r = 0;
float g_cmd_vx = 0.0f, g_cmd_wz = 0.0f;

// Serial line buffer
char g_rx_buf[96];
uint8_t g_rx_len = 0;

// ======================= ENCODER ISRs (Mega hardware INT pins) ==========
// Rising edge on Ch A, read Ch B for direction (1x decoding — counts match CPR!).
void isr_m1_fl() { g_enc_fl += (digitalRead(M1_ENC_B) ? 1 : -1) * ENC_DIR_M1; }
void isr_m2_rl() { g_enc_rl += (digitalRead(M2_ENC_B) ? 1 : -1) * ENC_DIR_M2; }
void isr_m3_fr() { g_enc_fr += (digitalRead(M3_ENC_B) ? 1 : -1) * ENC_DIR_M3; }
void isr_m4_rr() { g_enc_rr += (digitalRead(M4_ENC_B) ? 1 : -1) * ENC_DIR_M4; }

static void read_encoders_atomic(long &fl, long &rl, long &fr, long &rr) {
  noInterrupts();
  fl = g_enc_fl; rl = g_enc_rl; fr = g_enc_fr; rr = g_enc_rr;
  interrupts();
}

static bool cpr_all_set() {
  return ENCODER_CPR_FL > 0 && ENCODER_CPR_RL > 0 && ENCODER_CPR_FR > 0 && ENCODER_CPR_RR > 0;
}

// ======================= HARDWARE TIMER3 SERVO (Pin 5 / OC3A) ===========
static void servo_init() {
  pinMode(SERVO_PIN, OUTPUT);
  // Fast PWM mode 14 (TOP = ICR3), prescaler = 8 -> 2 MHz (0.5 us tick), 50 Hz (ICR3 = 40000 - 1)
  TCCR3A = _BV(COM3A1) | _BV(WGM31);
  TCCR3B = _BV(WGM33) | _BV(WGM32) | _BV(CS31);
  ICR3 = 39999;
  OCR3A = 3000;  // 1500 us = 90 deg
}

static void servo_write_deg(int deg) {
  if (deg < 0) deg = 0;
  if (deg > 180) deg = 180;
  long us = map(deg, 0, 180, SERVO_MIN_US, SERVO_MAX_US);
  OCR3A = (uint16_t)(us * 2L);  // 0.5 us per tick
}

// ======================= BTS7960 MOTOR HELPERS ==========================
static void set_bts7960(uint8_t rpwm_pin, uint8_t lpwm_pin, uint8_t en_pin, int pwm, bool invert) {
  if (invert) pwm = -pwm;
  if (pwm > MAX_CMD_PWM)  pwm = MAX_CMD_PWM;
  if (pwm < -MAX_CMD_PWM) pwm = -MAX_CMD_PWM;
  if (pwm == 0) {
    analogWrite(rpwm_pin, 0);
    analogWrite(lpwm_pin, 0);
    digitalWrite(en_pin, LOW);
  } else if (pwm > 0) {
    digitalWrite(en_pin, HIGH);
    analogWrite(lpwm_pin, 0);
    analogWrite(rpwm_pin, pwm);
  } else {
    digitalWrite(en_pin, HIGH);
    analogWrite(rpwm_pin, 0);
    analogWrite(lpwm_pin, -pwm);
  }
}

static void disable_all_motors() {
  set_bts7960(M1_RPWM_PIN, M1_LPWM_PIN, M1_EN_PIN, 0, false);
  set_bts7960(M2_RPWM_PIN, M2_LPWM_PIN, M2_EN_PIN, 0, false);
  set_bts7960(M3_RPWM_PIN, M3_LPWM_PIN, M3_EN_PIN, 0, false);
  set_bts7960(M4_RPWM_PIN, M4_LPWM_PIN, M4_EN_PIN, 0, false);
  // Conveyor always OFF in this mission
  analogWrite(CONV_RPWM_PIN, 0);
  analogWrite(CONV_LPWM_PIN, 0);
  digitalWrite(CONV_EN_PIN, LOW);
}

static void apply_drive_pwm(int fl, int rl, int fr, int rr) {
  if (g_estop_latched) {
    disable_all_motors();
    return;
  }
  set_bts7960(M1_RPWM_PIN, M1_LPWM_PIN, M1_EN_PIN, fl, M1_INVERT);
  set_bts7960(M2_RPWM_PIN, M2_LPWM_PIN, M2_EN_PIN, rl, M2_INVERT);
  set_bts7960(M3_RPWM_PIN, M3_LPWM_PIN, M3_EN_PIN, fr, M3_INVERT);
  set_bts7960(M4_RPWM_PIN, M4_LPWM_PIN, M4_EN_PIN, rr, M4_INVERT);
}

static bool estop_pin_active() {
  int v = digitalRead(ESTOP_PIN);
  return ESTOP_ACTIVE_HIGH ? (v == HIGH) : (v == LOW);
}

// ======================= VL53L1X 6x ToF INIT & READ =====================
static void tof_init() {
  Wire.begin();
  Wire.setClock(400000UL);
  // Hold all sensors in reset first
  for (uint8_t i = 0; i < TOF_COUNT; i++) {
    pinMode(TOF_XSHUT_PIN[i], OUTPUT);
    digitalWrite(TOF_XSHUT_PIN[i], LOW);
  }
  delay(20);
  g_tof_mask = 0;
  for (uint8_t i = 0; i < TOF_COUNT; i++) {
    // Release pin i to INPUT (external pull-up lets sensor boot)
    pinMode(TOF_XSHUT_PIN[i], INPUT);
    delay(15);
    g_tof[i].setTimeout(40);
    if (g_tof[i].init()) {
      g_tof[i].setAddress(TOF_ADDR[i]);
      g_tof[i].setDistanceMode(VL53L1X::Long);
      g_tof[i].setMeasurementTimingBudget(20000);
      g_tof[i].startContinuous(TOF_PERIOD_MS);
      g_tof_ok[i] = true;
      g_tof_mask |= (1 << i);
    } else {
      g_tof_ok[i] = false;
      g_tof_m[i] = NAN;
    }
  }
}

static void tof_poll() {
  for (uint8_t i = 0; i < TOF_COUNT; i++) {
    if (!g_tof_ok[i]) {
      g_tof_m[i] = NAN;
      continue;
    }
    if (g_tof[i].dataReady()) {
      uint16_t mm = g_tof[i].read(false);
      if (g_tof[i].timeoutOccurred() || g_tof[i].ranging_data.range_status != VL53L1X::RangeValid || mm < 50 || mm > 4000) {
        g_tof_m[i] = NAN;
      } else {
        g_tof_m[i] = mm * 0.001f;
      }
    }
  }
}

// ======================= MPU-6050 RAW I2C DRIVER (no extra library) =====
static void mpu_write_reg(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission();
}

static bool mpu_read_gz_raw(int16_t &gz_raw) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(MPU_REG_GYRO_ZOUT_H);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((uint8_t)MPU_ADDR, (uint8_t)2, (uint8_t)true) != 2) return false;
  uint8_t hi = Wire.read();
  uint8_t lo = Wire.read();
  gz_raw = (int16_t)((hi << 8) | lo);
  return true;
}

static void imu_calibrate_bias() {
  if (!g_imu_ok) return;
  double sum = 0.0;
  int good = 0;
  for (int i = 0; i < 200; i++) {
    int16_t raw = 0;
    if (mpu_read_gz_raw(raw)) {
      sum += ((float)raw / MPU_LSB_PER_DPS) * DEG2RAD;
      good++;
    }
    delay(2);
  }
  if (good >= 50) {
    g_gz_bias_rad_s = (float)(sum / (double)good);
    g_imu_yaw_rad = 0.0f;
  }
}

static void imu_init() {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(MPU_REG_WHO_AM_I);
  if (Wire.endTransmission(false) != 0 || Wire.requestFrom((uint8_t)MPU_ADDR, (uint8_t)1, (uint8_t)true) != 1) {
    g_imu_ok = false;
    return;
  }
  uint8_t who = Wire.read();
  if (who != 0x68 && who != 0x70 && who != 0x71) {  // accept MPU-6050 / MPU-6500 clones
    g_imu_ok = false;
    return;
  }
  mpu_write_reg(MPU_REG_PWR_MGMT_1, 0x00);   // wake up
  delay(15);
  mpu_write_reg(MPU_REG_CONFIG, 0x03);       // DLPF ~42 Hz
  mpu_write_reg(MPU_REG_GYRO_CONFIG, 0x08);  // FS_SEL=1 (+/-500 deg/s)
  g_imu_ok = true;
  imu_calibrate_bias();
  g_last_imu_ms = millis();
}

static void imu_poll(unsigned long now) {
  if (!g_imu_ok) return;
  if ((now - g_last_imu_ms) < IMU_POLL_MS) return;
  float dt = (now - g_last_imu_ms) * 0.001f;
  g_last_imu_ms = now;
  if (dt <= 0.0f || dt > 0.25f) return;
  int16_t raw = 0;
  if (mpu_read_gz_raw(raw)) {
    float gz = ((float)raw / MPU_LSB_PER_DPS) * DEG2RAD - g_gz_bias_rad_s;
    if (fabsf(gz) < 0.008f) gz = 0.0f;  // tiny deadband kills stationary drift
    g_gz_rad_s = gz;
    g_imu_yaw_rad += gz * dt;
  }
}

// ======================= COMMAND PARSER =================================
static void print_float_or_nan(float v) {
  if (isnan(v) || isinf(v)) Serial.print("nan");
  else Serial.print(v, 3);
}

static void handle_command(char *line) {
  // Trim leading spaces
  while (*line == ' ' || *line == '\t') line++;
  if (*line == '\0') return;

  unsigned long now = millis();

  if (strcmp(line, "PING") == 0) {
    g_last_cmd_ms = now;
    g_wd_tripped = false;
    return;
  }
  if (strcmp(line, "S") == 0) {
    g_last_cmd_ms = now;
    g_mode = MODE_STOP;
    g_cmd_pwm_l = g_cmd_pwm_r = 0;
    g_cmd_vx = g_cmd_wz = 0.0f;
    disable_all_motors();
    return;
  }
  if (strcmp(line, "ESTOP_CLR") == 0) {
    if (!estop_pin_active()) {
      g_estop_latched = false;
      g_wd_tripped = false;
      g_last_cmd_ms = now;
      Serial.println("OK,ESTOP_CLEARED");
    } else {
      Serial.println("ERR,ESTOP_STILL_ACTIVE");
    }
    return;
  }
  if (strcmp(line, "CAL_RESET") == 0) {
    noInterrupts();
    g_enc_fl = g_enc_rl = g_enc_fr = g_enc_rr = 0;
    interrupts();
    g_prev_fl = g_prev_rl = g_prev_fr = g_prev_rr = 0;
    Serial.println("OK,CAL_RESET");
    return;
  }
  if (strcmp(line, "CAL_READ") == 0) {
    long fl, rl, fr, rr;
    read_encoders_atomic(fl, rl, fr, rr);
    Serial.print("CAL,");
    Serial.print(fl); Serial.print(',');
    Serial.print(rl); Serial.print(',');
    Serial.print(fr); Serial.print(',');
    Serial.println(rr);
    return;
  }
  if (strcmp(line, "GYRO_CAL") == 0) {
    disable_all_motors();
    imu_calibrate_bias();
    Serial.println(g_imu_ok ? "OK,GYRO_CAL" : "ERR,IMU_MISSING");
    return;
  }
  if (strncmp(line, "CPR,", 4) == 0) {
    long a, b, c, d;
    if (sscanf(line + 4, "%ld,%ld,%ld,%ld", &a, &b, &c, &d) == 4 && a > 0 && b > 0 && c > 0 && d > 0) {
      ENCODER_CPR_FL = a; ENCODER_CPR_RL = b; ENCODER_CPR_FR = c; ENCODER_CPR_RR = d;
      Serial.println("OK,CPR_SET");
    } else {
      Serial.println("ERR,BAD_CPR");
    }
    return;
  }
  if (strncmp(line, "SERVO,", 6) == 0) {
    int deg = atoi(line + 6);
    servo_write_deg(deg);
    g_last_cmd_ms = now;
    return;
  }
  if (strncmp(line, "P,", 2) == 0) {
    int l = 0, r = 0;
    if (sscanf(line + 2, "%d,%d", &l, &r) == 2) {
      g_last_cmd_ms = now;
      g_wd_tripped = false;
      if (g_estop_latched) {
        disable_all_motors();
        Serial.println("ERR,ESTOP_ACTIVE");
        return;
      }
      g_mode = MODE_PWM;
      g_cmd_pwm_l = constrain(l, -MAX_CMD_PWM, MAX_CMD_PWM);
      g_cmd_pwm_r = constrain(r, -MAX_CMD_PWM, MAX_CMD_PWM);
      apply_drive_pwm(g_cmd_pwm_l, g_cmd_pwm_l, g_cmd_pwm_r, g_cmd_pwm_r);
    } else {
      Serial.println("ERR,BAD_P");
    }
    return;
  }
  if (strncmp(line, "V,", 2) == 0) {
    char *comma = strchr(line + 2, ',');
    if (!comma) {
      Serial.println("ERR,BAD_V");
      return;
    }
    float vx = atof(line + 2);
    float wz = atof(comma + 1);
    g_last_cmd_ms = now;
    g_wd_tripped = false;
    if (g_estop_latched) {
      disable_all_motors();
      Serial.println("ERR,ESTOP_ACTIVE");
      return;
    }
    if (!cpr_all_set()) {
      g_mode = MODE_STOP;
      disable_all_motors();
      Serial.println("ERR,ENCODER_CPR_UNSET");
      return;
    }
    g_mode = MODE_VEL;
    g_cmd_vx = vx;
    g_cmd_wz = wz;
    return;
  }
  Serial.println("ERR,UNKNOWN_CMD");
}

static void poll_serial() {
  while (Serial.available() > 0) {
    char ch = (char)Serial.read();
    if (ch == '\r') continue;
    if (ch == '\n') {
      g_rx_buf[g_rx_len] = '\0';
      if (g_rx_len > 0) handle_command(g_rx_buf);
      g_rx_len = 0;
    } else if (g_rx_len < sizeof(g_rx_buf) - 1) {
      g_rx_buf[g_rx_len++] = ch;
    } else {
      g_rx_len = 0;  // overflow guard
    }
  }
}

// ======================= VELOCITY LOOP ==================================
static int vel_to_pwm(float target_mps, float meas_mps) {
  if (fabsf(target_mps) < 0.005f) return 0;
  float ff = (target_mps / MAX_WHEEL_MPS) * (float)MAX_CMD_PWM;
  float fb = WHEEL_KP_PWM * (target_mps - meas_mps);
  int pwm = (int)lroundf(ff + fb);
  return constrain(pwm, -MAX_CMD_PWM, MAX_CMD_PWM);
}

static void update_velocity_control(unsigned long now, long fl, long rl, long fr, long rr) {
  float dt = (now - g_last_ctrl_ms) * 0.001f;
  if (dt < 0.001f) dt = 0.001f;
  g_last_ctrl_ms = now;

  float circ = 2.0f * (float)M_PI * WHEEL_RADIUS_M;
  float v_fl = ((fl - g_prev_fl) / (float)ENCODER_CPR_FL) * circ / dt;
  float v_rl = ((rl - g_prev_rl) / (float)ENCODER_CPR_RL) * circ / dt;
  float v_fr = ((fr - g_prev_fr) / (float)ENCODER_CPR_FR) * circ / dt;
  float v_rr = ((rr - g_prev_rr) / (float)ENCODER_CPR_RR) * circ / dt;
  g_prev_fl = fl; g_prev_rl = rl; g_prev_fr = fr; g_prev_rr = rr;

  float tgt_l = g_cmd_vx - 0.5f * g_cmd_wz * TRACK_WIDTH_M;
  float tgt_r = g_cmd_vx + 0.5f * g_cmd_wz * TRACK_WIDTH_M;
  apply_drive_pwm(
    vel_to_pwm(tgt_l, v_fl),
    vel_to_pwm(tgt_l, v_rl),
    vel_to_pwm(tgt_r, v_fr),
    vel_to_pwm(tgt_r, v_rr)
  );
}

// ======================= SETUP & LOOP ===================================
void setup() {
  Serial.begin(SERIAL_BAUD);

  pinMode(ESTOP_PIN, INPUT_PULLUP);
  pinMode(M1_EN_PIN, OUTPUT); pinMode(M1_RPWM_PIN, OUTPUT); pinMode(M1_LPWM_PIN, OUTPUT);
  pinMode(M2_EN_PIN, OUTPUT); pinMode(M2_RPWM_PIN, OUTPUT); pinMode(M2_LPWM_PIN, OUTPUT);
  pinMode(M3_EN_PIN, OUTPUT); pinMode(M3_RPWM_PIN, OUTPUT); pinMode(M3_LPWM_PIN, OUTPUT);
  pinMode(M4_EN_PIN, OUTPUT); pinMode(M4_RPWM_PIN, OUTPUT); pinMode(M4_LPWM_PIN, OUTPUT);
  pinMode(CONV_EN_PIN, OUTPUT); pinMode(CONV_RPWM_PIN, OUTPUT); pinMode(CONV_LPWM_PIN, OUTPUT);
  disable_all_motors();

  pinMode(M1_ENC_A, INPUT_PULLUP); pinMode(M1_ENC_B, INPUT_PULLUP);
  pinMode(M2_ENC_A, INPUT_PULLUP); pinMode(M2_ENC_B, INPUT_PULLUP);
  pinMode(M3_ENC_A, INPUT_PULLUP); pinMode(M3_ENC_B, INPUT_PULLUP);
  pinMode(M4_ENC_A, INPUT_PULLUP); pinMode(M4_ENC_B, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(M1_ENC_A), isr_m1_fl, RISING);
  attachInterrupt(digitalPinToInterrupt(M2_ENC_A), isr_m2_rl, RISING);
  attachInterrupt(digitalPinToInterrupt(M3_ENC_A), isr_m3_fr, RISING);
  attachInterrupt(digitalPinToInterrupt(M4_ENC_A), isr_m4_rr, RISING);

  servo_init();
  servo_write_deg(SERVO_INIT_DEG);
  tof_init();
  imu_init();

  g_estop_latched = estop_pin_active();
  g_last_cmd_ms = millis();
  g_last_telem_ms = millis();
  g_last_ctrl_ms = millis();

  Serial.print("READY,mission_mega,baud=");
  Serial.print(SERIAL_BAUD);
  Serial.print(",cpr_set=");
  Serial.print(cpr_all_set() ? 1 : 0);
  Serial.print(",imu_ok=");
  Serial.print(g_imu_ok ? 1 : 0);
  Serial.print(",tof_mask=0x");
  Serial.println(g_tof_mask, HEX);
}

void loop() {
  unsigned long now = millis();

  // 1. Hardware E-stop ALWAYS has highest priority (latched until ESTOP_CLR + pin safe)
  if (estop_pin_active()) {
    g_estop_latched = true;
    g_mode = MODE_STOP;
    disable_all_motors();
  }

  // 2. Process incoming USB serial commands
  poll_serial();

  // 3. Serial watchdog failsafe
  if ((now - g_last_cmd_ms) > SERIAL_TIMEOUT_MS) {
    if (g_mode != MODE_STOP) {
      g_wd_tripped = true;
      g_mode = MODE_STOP;
    }
    disable_all_motors();
  }

  // 4. Poll VL53L1X sensors + MPU-6050 gyro Z (non-blocking)
  tof_poll();
  imu_poll(now);

  // 5. 20 Hz telemetry + closed-loop velocity update
  if ((now - g_last_telem_ms) >= TELEM_PERIOD_MS) {
    g_last_telem_ms = now;
    long fl, rl, fr, rr;
    read_encoders_atomic(fl, rl, fr, rr);

    if (g_mode == MODE_VEL && !g_estop_latched && cpr_all_set()) {
      update_velocity_control(now, fl, rl, fr, rr);
    } else if (g_mode == MODE_STOP || g_estop_latched) {
      disable_all_motors();
      g_prev_fl = fl; g_prev_rl = rl; g_prev_fr = fr; g_prev_rr = rr;
      g_last_ctrl_ms = now;
    }

    Serial.print("ENC,"); Serial.print(now); Serial.print(',');
    Serial.print(fl); Serial.print(','); Serial.print(rl); Serial.print(',');
    Serial.print(fr); Serial.print(','); Serial.print(rr); Serial.print(',');
    Serial.println(g_estop_latched ? 1 : 0);

    Serial.print("TOF,"); Serial.print(now);
    for (uint8_t i = 0; i < TOF_COUNT; i++) {
      Serial.print(',');
      print_float_or_nan(g_tof_m[i]);
    }
    Serial.println();

    Serial.print("IMU,"); Serial.print(now); Serial.print(',');
    Serial.print(g_imu_yaw_rad, 4); Serial.print(',');
    Serial.print(g_gz_rad_s, 4); Serial.print(',');
    Serial.println(g_imu_ok ? 1 : 0);

    Serial.print("STAT,"); Serial.print(now); Serial.print(',');
    Serial.print(g_estop_latched ? 1 : 0); Serial.print(',');
    Serial.print(cpr_all_set() ? 1 : 0); Serial.print(',');
    Serial.print(g_tof_mask); Serial.print(',');
    Serial.println(g_wd_tripped ? 1 : 0);
  }
}
