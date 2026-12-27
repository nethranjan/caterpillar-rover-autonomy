/*
 * aruco_turn180_5m_mega.ino — Arduino MEGA 2560 firmware for:
 *   Scan ArUco -> Turn 180 deg -> Drive 5.0 m forward with obstacle avoidance
 *
 * Pairs with PC program: simple_nav/aruco_turn180_5m.py (also compatible with simple_nav.py)
 *
 * EXACT LATEST PIN MAP (2026-12-27)
 *   M1 FL: RPWM=10 LPWM=11 EN=22   enc A=18 B=36
 *   M2 RL: RPWM= 6 LPWM= 7 EN=23   enc A=19 B=37
 *   M3 FR: RPWM= 8 LPWM= 9 EN=24   enc A= 2 B=38
 *   M4 RR: RPWM=12 LPWM=13 EN=31   enc A= 3 B=39
 *   Servos: S1=47 S2=48 S3=49 (Servo.h uses Timer5 on Mega; M1-M4 PWM pins 6-13 stay safe!)
 *   E-stop: pin 30, INPUT_PULLUP, HIGH = pressed (jumper 30->GND on desk)
 *   I2C (SDA 20 / SCL 21):
 *     - MPU-6050 IMU: auto-detected at 0x69, 0x68, or behind any TCA9548A mux (0x70-0x77)
 *     - VL53L1X ToF sensors (up to 6: fl, fr, l, r, rl, rr):
 *         * Auto-detected behind TCA9548A mux (0x70-0x77, channels 0..7 at addr 0x29), OR
 *         * Direct I2C if already addressed at 0x29..0x35.
 *         * NOTE: Pins 36-39 are NOW Encoder B pins and are NEVER touched as XSHUT!
 *                 If your 6 ToFs use direct XSHUT pins (NOT a TCA9548A mux), define
 *                 USE_TOF_XSHUT 1 and enter your verified 6 free XSHUT pins below.
 *
 * USB SERIAL PROTOCOL (115200 baud, newline-terminated)
 *   Host -> Mega:
 *     V,<v_mps>,<w_radps>   Closed-loop velocity (+w = turn LEFT / CCW)
 *     S                     Immediate stop
 *     L,0 / L,1             Lift servos REST (70/0) / DUMP (0/70)
 *     A,<deg>               Servo 3 angle [0..180]
 *     PING                  Keep watchdog alive
 *     CLR                   Clear latched E-stop / stall fault (if pin 30 safe)
 *     ZERO                  Zero odometry x, y, yaw
 *     GYRO_CAL              Re-calibrate MPU-6050 gyro Z bias (keep still!)
 *   Mega -> Host (20 Hz):
 *     O,<ms>,<x>,<y>,<yaw>,<v>,<w>,<imu_ok>,<estop>,<fault>
 *     TOF,<ms>,<fl>,<fr>,<l>,<r>,<rl>,<rr>   (metres, nan = not present/timeout)
 *
 * Keep the rover STILL for 2 s after power-up/reset for MPU-6050 gyro calibration.
 */
#include <Arduino.h>
#include <Servo.h>
#include <Wire.h>
#include <VL53L1X.h>
#include <avr/wdt.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

// ---------------- pins (exact 2026-12-27 wiring) ----------------
#define M1_RPWM 10
#define M1_LPWM 11
#define M1_EN   22
#define M2_RPWM  6
#define M2_LPWM  7
#define M2_EN   23
#define M3_RPWM  8
#define M3_LPWM  9
#define M3_EN   24
#define M4_RPWM 12
#define M4_LPWM 13
#define M4_EN   31

#define ENC_FL_A 18
#define ENC_FL_B 36
#define ENC_RL_A 19
#define ENC_RL_B 37
#define ENC_FR_A  2
#define ENC_FR_B 38
#define ENC_RR_A  3
#define ENC_RR_B 39

// Hardware E-stop pin 30 disabled per user request (2026-12-27).
// Software stops remain active: SPACE/q/Esc on PC, 'S' command, 500 ms watchdog, 1.5 s stall fault.
#define USE_ESTOP_PIN 0
#define ESTOP_PIN 30
#define ESTOP_ACTIVE_HIGH 0

// Optional direct-XSHUT mode (only if NOT using a TCA9548A I2C mux!)
// NEVER put pins 36, 37, 38, or 39 here — they are Encoder B inputs!
#define USE_TOF_XSHUT 0
#if USE_TOF_XSHUT
const uint8_t TOF_XSHUT_PINS[6] = {32, 33, 34, 35, 40, 41}; // CONFIRM before enabling!
#endif

// ---------------- servos ----------------
const byte SERVO_PIN[3] = {47, 48, 49};
const int S1_REST = 70, S2_REST = 0;
const int S1_DUMP = 0,  S2_DUMP = 70;
const unsigned long SERVO_STEP_MS = 15;
Servo servos[3];
int sv_cur[3] = {S1_REST, S2_REST, 90};
int sv_tgt[3] = {S1_REST, S2_REST, 90};
unsigned long last_servo = 0;

static void servo_update(unsigned long now) {
  if (now - last_servo < SERVO_STEP_MS) return;
  last_servo = now;
  for (int i = 0; i < 3; i++) {
    if (sv_cur[i] < sv_tgt[i]) servos[i].write(++sv_cur[i]);
    else if (sv_cur[i] > sv_tgt[i]) servos[i].write(--sv_cur[i]);
  }
}

// ---------------- geometry (synced with sim / 2026-12-24 calibration) ----------------
const bool M1_INVERT = false, M2_INVERT = false, M3_INVERT = true, M4_INVERT = true;
const int8_t ENC_DIR_FL = 1, ENC_DIR_RL = 1, ENC_DIR_FR = -1, ENC_DIR_RR = -1;
const float CPR = 1295.0f;
const float WHEEL_R = 0.100f;
const float TRACK = 0.430f;
const float SKID = 1.6f;
const float M_PER_COUNT = 2.0f * 3.14159265f * WHEEL_R / CPR;
const float IMU_SIGN = 1.0f;   // flip to -1.0f if MPU-6050 board is upside down

// ---------------- speed loop (slow-start skid-steer ramp to cut EMI spikes!) ----------------
const float MAX_V = 0.25f;               // low debug speed cap (m/s)
const int   PWM_MIN = 30;                // gentle initial start (was 48/55)
const float K_FF = 280.0f;
const float K_P = 220.0f;
const float K_I = 400.0f;
const int   PWM_MAX = 175;               // enough torque once ramped up, still below full 255
const int   PWM_RAMP_LOW = 2;            // slow start 0..90 PWM (+2 / 25ms -> ~1.1 s glide!)
const int   PWM_RAMP_HIGH = 5;           // faster climb >=90 PWM (+5 / 25ms)
const int   PWM_RAMP_DOWN = 8;           // smooth ramp down on decel / reversal
const unsigned long CTRL_MS = 25, ODOM_MS = 50, TOF_MS = 50, CMD_TIMEOUT_MS = 500, STALL_MS = 3000;

volatile long g_fl = 0, g_rl = 0, g_fr = 0, g_rr = 0;
void isr_fl() { g_fl += (digitalRead(ENC_FL_B) ? 1 : -1) * ENC_DIR_FL; }
void isr_rl() { g_rl += (digitalRead(ENC_RL_B) ? 1 : -1) * ENC_DIR_RL; }
void isr_fr() { g_fr += (digitalRead(ENC_FR_B) ? 1 : -1) * ENC_DIR_FR; }
void isr_rr() { g_rr += (digitalRead(ENC_RR_B) ? 1 : -1) * ENC_DIR_RR; }

float tgt_v = 0, tgt_w = 0;
float int_l = 0, int_r = 0;
int pwm_l = 0, pwm_r = 0;
float meas_vl = 0, meas_vr = 0;
long last_l = 0, last_r = 0, odo_fl, odo_rl, odo_fr, odo_rr;
double odo_x = 0, odo_y = 0;
float odo_yaw = 0, odo_v = 0, odo_w = 0, enc_yaw = 0;
bool estop_latched = false;
uint8_t fault = 0;
unsigned long last_cmd = 0, last_ctrl = 0, last_odom = 0, last_tof = 0, stall_l_t = 0, stall_r_t = 0;
char rx[48];
uint8_t rx_n = 0;

// ---------------- I2C helpers & auto-detect (MPU-6050 + VL53L1X) ----------------
uint8_t mux_addr = 0;          // 0 if no TCA9548A mux detected
uint8_t MPU_ADDR = 0x68;
uint8_t mpu_whoami = 0;
int8_t  mpu_ch = -1;           // -1 = direct bus, 0..7 = mux channel
bool imu_ok = false;
float gz_bias = 0, gyro_yaw = 0;
unsigned long last_imu = 0;

VL53L1X tof_dev[6];
bool    tof_ok[6] = {false, false, false, false, false, false};
int8_t  tof_ch[6] = {-1, -1, -1, -1, -1, -1};
uint8_t tof_mask = 0;
float   tof_m[6] = {NAN, NAN, NAN, NAN, NAN, NAN};

static bool i2c_present(uint8_t a) {
  Wire.beginTransmission(a);
  return Wire.endTransmission() == 0;
}
static void mux_select(uint8_t m, int8_t ch) {
  if (!m) return;
  Wire.beginTransmission(m);
  Wire.write(ch < 0 ? 0 : (1 << ch));
  Wire.endTransmission();
}
static bool is_mpu_at(uint8_t a) {
  if (!i2c_present(a)) return false;
  Wire.beginTransmission(a);
  Wire.write(0x75);  // WHO_AM_I
  if (Wire.endTransmission(false) != 0 || Wire.requestFrom(a, (uint8_t)1) != 1) return false;
  uint8_t w = Wire.read();
  // 0x68/0x69=MPU-6050, 0x70=MPU-6500, 0x71=MPU-9250, 0x73=MPU-9255, 0x74=MPU-6515!
  if (w == 0x68 || w == 0x69 || w == 0x70 || w == 0x71 || w == 0x72 || w == 0x73 || w == 0x74 || w == 0x98 || w == 0x19) {
    mpu_whoami = w;
    return true;
  }
  return false;
}
static bool mpu_write(uint8_t reg, uint8_t val) {
  if (mux_addr && mpu_ch >= 0) mux_select(mux_addr, mpu_ch);
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(val);
  return Wire.endTransmission() == 0;
}
static bool mpu_gz(float &dps) {
  if (mux_addr && mpu_ch >= 0) mux_select(mux_addr, mpu_ch);
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x47);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(MPU_ADDR, (uint8_t)2) != 2) return false;
  int16_t raw = (int16_t)((Wire.read() << 8) | Wire.read());
  dps = raw / 65.5f;  // +/-500 deg/s scale
  return true;
}

static bool find_mux_and_imu() {
  // 1) Read-only probe on direct bus FIRST (never write mux control byte to an IMU!)
  //    Supports MPU-6515 (WHO_AM_I=0x74) & MPU-6050/6500/9250 at 0x68, 0x69, or 0x74.
  const uint8_t direct_addrs[3] = {0x69, 0x68, 0x74};
  for (uint8_t i = 0; i < 3; i++) {
    if (is_mpu_at(direct_addrs[i])) { MPU_ADDR = direct_addrs[i]; mpu_ch = -1; return true; }
  }
  // 2) Detect TCA9548A mux on 0x70..0x77 (skipping any address that answered as an IMU)
  for (uint8_t m = 0x70; m <= 0x77; m++) {
    if (i2c_present(m) && !is_mpu_at(m)) { mux_addr = m; mux_select(m, -1); break; }
  }
  // 3) Probe behind TCA9548A mux if present
  if (mux_addr) {
    for (int8_t ch = 0; ch < 8; ch++) {
      mux_select(mux_addr, ch);
      for (uint8_t i = 0; i < 3; i++) {
        if (is_mpu_at(direct_addrs[i])) { MPU_ADDR = direct_addrs[i]; mpu_ch = ch; return true; }
      }
      wdt_reset();
    }
    mux_select(mux_addr, -1);
  }
  return false;
}

static void init_tof_sensors() {
  tof_mask = 0;
#if USE_TOF_XSHUT
  for (int i = 0; i < 6; i++) {
    pinMode(TOF_XSHUT_PINS[i], OUTPUT);
    digitalWrite(TOF_XSHUT_PINS[i], LOW);
  }
  delay(10);
  for (int i = 0; i < 6; i++) {
    wdt_reset();
    digitalWrite(TOF_XSHUT_PINS[i], HIGH);
    delay(10);
    tof_dev[i].setTimeout(40);
    if (tof_dev[i].init()) {
      tof_dev[i].setAddress(0x30 + i);
      tof_dev[i].setDistanceMode(VL53L1X::Medium);
      tof_dev[i].setMeasurementTimingBudget(33000);
      tof_dev[i].startContinuous(50);
      tof_ok[i] = true;
      tof_ch[i] = -1;
      tof_mask |= (1 << i);
    }
  }
  return;
#endif

  // Auto-detect behind TCA9548A mux (assigns up to 6 sensors found on channels 0..7)
  if (mux_addr) {
    int slot = 0;
    for (int8_t ch = 0; ch < 8 && slot < 6; ch++) {
      wdt_reset();
      mux_select(mux_addr, ch);
      if (!i2c_present(0x29)) continue;
      tof_dev[slot].setTimeout(40);
      tof_dev[slot].setAddress(0x29);
      if (tof_dev[slot].init()) {
        tof_dev[slot].setDistanceMode(VL53L1X::Medium);
        tof_dev[slot].setMeasurementTimingBudget(33000);
        tof_dev[slot].startContinuous(50);
        tof_ok[slot] = true;
        tof_ch[slot] = ch;
        tof_mask |= (1 << slot);
        slot++;
      }
    }
    mux_select(mux_addr, -1);
    return;
  }

  // Fallback without mux: probe single direct 0x29 or pre-addressed 0x30..0x35
  const uint8_t addrs[6] = {0x30, 0x31, 0x32, 0x33, 0x34, 0x35};
  for (int i = 0; i < 6; i++) {
    wdt_reset();
    if (!i2c_present(addrs[i])) continue;
    tof_dev[i].setTimeout(40);
    tof_dev[i].setAddress(addrs[i]);
    if (tof_dev[i].init()) {
      tof_dev[i].setDistanceMode(VL53L1X::Medium);
      tof_dev[i].setMeasurementTimingBudget(33000);
      tof_dev[i].startContinuous(50);
      tof_ok[i] = true;
      tof_ch[i] = -1;
      tof_mask |= (1 << i);
    }
  }
  if (tof_mask == 0 && i2c_present(0x29)) {
    tof_dev[0].setTimeout(40);
    tof_dev[0].setAddress(0x29);
    if (tof_dev[0].init()) {
      tof_dev[0].setDistanceMode(VL53L1X::Medium);
      tof_dev[0].setMeasurementTimingBudget(33000);
      tof_dev[0].startContinuous(50);
      tof_ok[0] = true;
      tof_ch[0] = -1;
      tof_mask |= 1;
    }
  }
}

static void gyro_cal() {
  if (!imu_ok) return;
  float s = 0;
  int n = 0;
  for (int i = 0; i < 300; i++) {
    float d;
    if (mpu_gz(d)) { s += d; n++; }
    delay(3);
    wdt_reset();
  }
  if (n > 100) gz_bias = s / n;
  else imu_ok = false;
}

static void imu_poll(unsigned long now) {
  if (!imu_ok || now - last_imu < 5) return;
  float dt = (now - last_imu) * 0.001f;
  last_imu = now;
  float d;
  if (!mpu_gz(d)) return;
  d = IMU_SIGN * (d - gz_bias);
  if (fabs(d) < 0.3f) d = 0;
  gyro_yaw += d * dt * 0.01745329f;
}

static void tof_poll(unsigned long now) {
  if (now - last_tof < TOF_MS) return;
  last_tof = now;
  Serial.print("TOF,"); Serial.print(now);
  for (int i = 0; i < 6; i++) {
    Serial.print(',');
    if (!tof_ok[i]) { Serial.print("nan"); continue; }
    if (mux_addr && tof_ch[i] >= 0) mux_select(mux_addr, tof_ch[i]);
    if (tof_dev[i].dataReady()) {
      uint16_t mm = tof_dev[i].read(false);
      if (tof_dev[i].timeoutOccurred() || mm == 0 || mm > 4000) tof_m[i] = NAN;
      else tof_m[i] = mm * 0.001f;
    }
    if (isnan(tof_m[i])) Serial.print("nan");
    else Serial.print(tof_m[i], 3);
  }
  Serial.println();
}

// ---------------- motors ----------------
static void bts(uint8_t rp, uint8_t lp, uint8_t en, int pwm, bool inv) {
  if (inv) pwm = -pwm;
  pwm = constrain(pwm, -255, 255);
  if (pwm == 0) { analogWrite(rp, 0); analogWrite(lp, 0); digitalWrite(en, LOW); }
  else if (pwm > 0) { digitalWrite(en, HIGH); analogWrite(lp, 0); analogWrite(rp, pwm); }
  else { digitalWrite(en, HIGH); analogWrite(rp, 0); analogWrite(lp, -pwm); }
}
static void drive(int l, int r) {
  pwm_l = l; pwm_r = r;
  bts(M1_RPWM, M1_LPWM, M1_EN, l, M1_INVERT);
  bts(M2_RPWM, M2_LPWM, M2_EN, l, M2_INVERT);
  bts(M3_RPWM, M3_LPWM, M3_EN, r, M3_INVERT);
  bts(M4_RPWM, M4_LPWM, M4_EN, r, M4_INVERT);
}
static void halt() {
  tgt_v = tgt_w = 0; int_l = int_r = 0;
  drive(0, 0);
}
static bool estop() {
#if USE_ESTOP_PIN
  int v = digitalRead(ESTOP_PIN);
  bool pressed = ESTOP_ACTIVE_HIGH ? (v == HIGH) : (v == LOW);
  if (!pressed) return false;
  delay(10);
  v = digitalRead(ESTOP_PIN);
  return ESTOP_ACTIVE_HIGH ? (v == HIGH) : (v == LOW);
#else
  return false;
#endif
}
static void counts(long &a, long &b, long &c, long &d) { noInterrupts(); a = g_fl; b = g_rl; c = g_fr; d = g_rr; interrupts(); }

static int side_pi(float target, float meas, float &integ, float dt) {
  if (fabs(target) < 0.005f) { integ = 0; return 0; }
  float err = target - meas;
  integ = constrain(integ + err * dt, -0.25f, 0.25f);
  float u = (target > 0 ? PWM_MIN : -PWM_MIN) + K_FF * target + K_P * err + K_I * integ;
  return (int)constrain(u, -PWM_MAX, PWM_MAX);
}

static int ramp_pwm(int cur, int tgt) {
  // Accelerate gently from 0 (PWM_RAMP_LOW), then climb faster (PWM_RAMP_HIGH);
  // ramp smoothly down through 0 before reversing direction.
  bool speeding_up = (tgt > 0 && cur >= 0 && tgt > cur) || (tgt < 0 && cur <= 0 && tgt < cur);
  int step = speeding_up ? (abs(cur) < 90 ? PWM_RAMP_LOW : PWM_RAMP_HIGH) : PWM_RAMP_DOWN;
  return constrain(tgt, cur - step, cur + step);
}

static void control(unsigned long now) {
  float dt = (now - last_ctrl) * 0.001f;
  if (dt <= 0.0f) return;
  last_ctrl = now;
  long fl, rl, fr, rr;
  counts(fl, rl, fr, rr);
  long l = fl + rl, r = fr + rr;
  float vl = (l - last_l) * 0.5f * M_PER_COUNT / dt;
  float vr = (r - last_r) * 0.5f * M_PER_COUNT / dt;
  bool moved_l = labs(l - last_l) > 0, moved_r = labs(r - last_r) > 0;
  last_l = l; last_r = r;
  meas_vl = 0.6f * meas_vl + 0.4f * vl;
  meas_vr = 0.6f * meas_vr + 0.4f * vr;
  if (fault || estop_latched) { drive(0, 0); return; }
  float half = 0.5f * TRACK * SKID * tgt_w;
  float tl = constrain(tgt_v - half, -MAX_V, MAX_V);
  float tr = constrain(tgt_v + half, -MAX_V, MAX_V);
  int pl_tgt = side_pi(tl, meas_vl, int_l, dt);
  int pr_tgt = side_pi(tr, meas_vr, int_r, dt);
  // Slow-start skid-steer ramp: starts very gently, then increases speed
  int pl = ramp_pwm(pwm_l, pl_tgt);
  int pr = ramp_pwm(pwm_r, pr_tgt);
  if (abs(pl) >= 115 && !moved_l) { if (!stall_l_t) stall_l_t = now; } else stall_l_t = 0;
  if (abs(pr) >= 115 && !moved_r) { if (!stall_r_t) stall_r_t = now; } else stall_r_t = 0;
  if ((stall_l_t && now - stall_l_t > STALL_MS) || (stall_r_t && now - stall_r_t > STALL_MS)) {
    fault = 1; halt(); Serial.println("ERR,STALL_wheels_powered_but_encoders_not_moving"); return;
  }
  drive(pl, pr);
}

static void odometry(unsigned long now) {
  long fl, rl, fr, rr;
  counts(fl, rl, fr, rr);
  float dl = 0.5f * ((fl - odo_fl) + (rl - odo_rl)) * M_PER_COUNT;
  float dr = 0.5f * ((fr - odo_fr) + (rr - odo_rr)) * M_PER_COUNT;
  odo_fl = fl; odo_rl = rl; odo_fr = fr; odo_rr = rr;
  float ds = 0.5f * (dl + dr);
  enc_yaw += (dr - dl) / (TRACK * SKID);
  float new_yaw = imu_ok ? gyro_yaw : enc_yaw;
  float mid = 0.5f * (odo_yaw + new_yaw);
  odo_x += ds * cos(mid);
  odo_y += ds * sin(mid);
  float dt = ODOM_MS * 0.001f;
  odo_w = (new_yaw - odo_yaw) / dt;
  odo_v = ds / dt;
  odo_yaw = new_yaw;
  Serial.print("O,"); Serial.print(now); Serial.print(',');
  Serial.print(odo_x, 4); Serial.print(','); Serial.print(odo_y, 4); Serial.print(',');
  Serial.print(odo_yaw, 4); Serial.print(','); Serial.print(odo_v, 3); Serial.print(',');
  Serial.print(odo_w, 3); Serial.print(','); Serial.print(imu_ok ? 1 : 0); Serial.print(',');
  Serial.print(estop_latched ? 1 : 0); Serial.print(','); Serial.println(fault);
}

static void handle(char *s) {
  last_cmd = millis();
  if (s[0] == 'V' && s[1] == ',') {
    char *c = strchr(s + 2, ',');
    if (!c) return;
    *c = 0;
    float v = atof(s + 2), w = atof(c + 1);
    if (estop_latched || fault) { tgt_v = tgt_w = 0; return; }
    tgt_v = constrain(v, -MAX_V, MAX_V);
    tgt_w = constrain(w, -1.5f, 1.5f);
    return;
  }
  if (s[0] == 'L' && s[1] == ',') {
    if (atoi(s + 2) == 1) { sv_tgt[0] = S1_DUMP; sv_tgt[1] = S2_DUMP; Serial.println("OK,L,DUMP"); }
    else                  { sv_tgt[0] = S1_REST; sv_tgt[1] = S2_REST; Serial.println("OK,L,REST"); }
    return;
  }
  if (s[0] == 'A' && s[1] == ',') {
    sv_tgt[2] = constrain(atoi(s + 2), 0, 180);
    Serial.print("OK,A,"); Serial.println(sv_tgt[2]);
    return;
  }
  if (!strcmp(s, "PING")) return;
  if (!strcmp(s, "S")) { halt(); return; }
  if (!strcmp(s, "CLR")) { if (!estop()) { estop_latched = false; fault = 0; Serial.println("OK,CLR"); } else Serial.println("ERR,ESTOP_ACTIVE"); return; }
  if (!strcmp(s, "ZERO")) { odo_x = odo_y = 0; odo_yaw = gyro_yaw = enc_yaw = 0; Serial.println("OK,ZERO"); return; }
  if (!strcmp(s, "GYRO_CAL")) { halt(); gyro_cal(); gyro_yaw = odo_yaw; Serial.println(imu_ok ? "OK,GYRO_CAL" : "ERR,NO_IMU"); return; }
  Serial.println("ERR,UNKNOWN_CMD");
}

void setup() {
  MCUSR = 0; wdt_disable();
  uint8_t outs[] = {M1_EN, M1_RPWM, M1_LPWM, M2_EN, M2_RPWM, M2_LPWM, M3_EN, M3_RPWM, M3_LPWM,
                    M4_EN, M4_RPWM, M4_LPWM};
  for (uint8_t i = 0; i < sizeof(outs); i++) pinMode(outs[i], OUTPUT);
  halt();
  Serial.begin(115200);
#if USE_ESTOP_PIN
  pinMode(ESTOP_PIN, INPUT_PULLUP);
#endif
  uint8_t ins[] = {ENC_FL_A, ENC_FL_B, ENC_RL_A, ENC_RL_B, ENC_FR_A, ENC_FR_B, ENC_RR_A, ENC_RR_B};
  for (uint8_t i = 0; i < sizeof(ins); i++) pinMode(ins[i], INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(ENC_FL_A), isr_fl, RISING);
  attachInterrupt(digitalPinToInterrupt(ENC_RL_A), isr_rl, RISING);
  attachInterrupt(digitalPinToInterrupt(ENC_FR_A), isr_fr, RISING);
  attachInterrupt(digitalPinToInterrupt(ENC_RR_A), isr_rr, RISING);

  for (int i = 0; i < 3; i++) servos[i].write(sv_cur[i]);
  for (int i = 0; i < 3; i++) servos[i].attach(SERVO_PIN[i], 500, 2500);

  wdt_enable(WDTO_500MS);
  Wire.begin();
  Wire.setClock(100000UL);
  Wire.setWireTimeout(3000, true);

  imu_ok = find_mux_and_imu();
  if (imu_ok) imu_ok = mpu_write(0x6B, 0x01) && mpu_write(0x1A, 0x03) && mpu_write(0x1B, 0x08);
  if (imu_ok) { delay(100); gyro_cal(); }

  init_tof_sensors();

  counts(odo_fl, odo_rl, odo_fr, odo_rr);
  last_l = odo_fl + odo_rl; last_r = odo_fr + odo_rr;
  estop_latched = estop();
  last_cmd = last_ctrl = last_odom = last_imu = last_tof = last_servo = millis();

  Serial.print("READY,aruco_turn180_5m_mega,cpr=1295,servos=3,imu="); Serial.print(imu_ok ? 1 : 0);
  Serial.print(",imu_addr=0x"); Serial.print(MPU_ADDR, HEX);
  Serial.print(",imu_whoami=0x"); Serial.print(mpu_whoami, HEX);
  Serial.print(",estop="); Serial.print(estop_latched ? 1 : 0);
  Serial.print(",mux=0x"); Serial.print(mux_addr, HEX);
  Serial.print(",tof_mask=0x"); Serial.println(tof_mask, HEX);
}

void loop() {
  wdt_reset();
  unsigned long now = millis();
  imu_poll(now);
  if (estop()) { if (!estop_latched) Serial.println("ERR,ESTOP_PRESSED"); estop_latched = true; halt(); }
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\r') continue;
    if (c == '\n') { rx[rx_n] = 0; if (rx_n) handle(rx); rx_n = 0; }
    else if (rx_n < sizeof(rx) - 1) rx[rx_n++] = c;
    else rx_n = 0;
  }
  if (now - last_cmd > CMD_TIMEOUT_MS && (tgt_v != 0 || tgt_w != 0)) halt();
  if (now - last_ctrl >= CTRL_MS) control(now);
  if (now - last_odom >= ODOM_MS) { last_odom = now; odometry(now); }
  tof_poll(now);
  servo_update(now);
}
