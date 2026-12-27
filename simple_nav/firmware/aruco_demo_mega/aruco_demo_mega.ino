/*
 * aruco_demo_mega.ino - Arduino MEGA 2560, velocity control + odometry + lift servos
 *
 * Commands (115200 baud, newline):
 *   V,v,w     forward m/s, turn rad/s (+w = left)
 *   S         stop drive
 *   L,0       lift REST  (S1=70, S2=0)
 *   L,1       lift DUMP  (S1=0,  S2=70)
 *   A,<deg>   servo 3 to angle 0-180
 *   PING  CLR  ZERO
 * Streams O,<ms>,<x>,<y>,<yaw>,<v>,<w>,<imu_ok>,<estop>,<fault> at 20 Hz
 *
 * PIN MAP
 *   M1 FL: RPWM=10 LPWM=11 EN=22  enc A=18 B=36
 *   M2 RL: RPWM= 6 LPWM= 7 EN=23  enc A=19 B=37
 *   M3 FR: RPWM= 8 LPWM= 9 EN=24  enc A= 2 B=38
 *   M4 RR: RPWM=12 LPWM=13 EN=31  enc A= 3 B=39
 *   Servos: S1=47 S2=48 S3=49
 *   E-stop pin 30, INPUT_PULLUP, HIGH = pressed (jumper 30->GND to run)
 *   Free for IMU: SDA 20 / SCL 21
 */
#include <Arduino.h>
#include <Servo.h>
#include <avr/wdt.h>

// ---------------- pins ----------------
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
#define ESTOP_PIN 30
#define ESTOP_ACTIVE_HIGH 1

const byte SERVO_PIN[3] = {47, 48, 49};

const bool M1_INVERT = false, M2_INVERT = false, M3_INVERT = true, M4_INVERT = true;
const int8_t ENC_DIR_FL = 1, ENC_DIR_RL = 1, ENC_DIR_FR = -1, ENC_DIR_RR = -1;

// ---------------- servos ----------------
const int S1_REST = 70, S2_REST = 0;
const int S1_DUMP = 0,  S2_DUMP = 70;
const unsigned long SERVO_STEP_MS = 15;   // 1 deg per step (smooth motion)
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

// ---------------- geometry ----------------
const float CPR = 1295.0f;
const float WHEEL_R = 0.100f;
const float TRACK = 0.430f;
const float SKID = 1.6f;
const float M_PER_COUNT = 2.0f * 3.14159265f * WHEEL_R / CPR;

// ---------------- speed loop ----------------
const float MAX_V = 0.40f;
const int   PWM_MIN = 55;
const float K_FF = 300.0f;
const float K_P = 250.0f;
const float K_I = 500.0f;
const int   PWM_MAX = 210;
const unsigned long CTRL_MS = 25, ODOM_MS = 50, CMD_TIMEOUT_MS = 500, STALL_MS = 1500;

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
unsigned long last_cmd = 0, last_ctrl = 0, last_odom = 0, stall_l_t = 0, stall_r_t = 0;
char rx[48];
uint8_t rx_n = 0;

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
static bool estop() { int v = digitalRead(ESTOP_PIN); return ESTOP_ACTIVE_HIGH ? v == HIGH : v == LOW; }
static void counts(long &a, long &b, long &c, long &d) { noInterrupts(); a = g_fl; b = g_rl; c = g_fr; d = g_rr; interrupts(); }

static int side_pi(float target, float meas, float &integ, float dt) {
  if (fabs(target) < 0.005f) { integ = 0; return 0; }
  float err = target - meas;
  integ = constrain(integ + err * dt, -0.25f, 0.25f);
  float u = (target > 0 ? PWM_MIN : -PWM_MIN) + K_FF * target + K_P * err + K_I * integ;
  return (int)constrain(u, -PWM_MAX, PWM_MAX);
}

static void control(unsigned long now) {
  float dt = (now - last_ctrl) * 0.001f;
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
  int pl = side_pi(tl, meas_vl, int_l, dt);
  int pr = side_pi(tr, meas_vr, int_r, dt);
  if (abs(pl) >= 120 && !moved_l) { if (!stall_l_t) stall_l_t = now; } else stall_l_t = 0;
  if (abs(pr) >= 120 && !moved_r) { if (!stall_r_t) stall_r_t = now; } else stall_r_t = 0;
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
  float new_yaw = enc_yaw;               // IMU not added yet: yaw from encoders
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
  Serial.print(odo_w, 3); Serial.print(','); Serial.print(0); Serial.print(',');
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
  if (!strcmp(s, "ZERO")) { odo_x = odo_y = 0; odo_yaw = enc_yaw = 0; Serial.println("OK,ZERO"); return; }
  if (!strcmp(s, "GYRO_CAL")) { Serial.println("ERR,NO_IMU"); return; }
  Serial.println("ERR,UNKNOWN_CMD");
}

void setup() {
  MCUSR = 0; wdt_disable();
  uint8_t outs[] = {M1_EN, M1_RPWM, M1_LPWM, M2_EN, M2_RPWM, M2_LPWM, M3_EN, M3_RPWM, M3_LPWM,
                    M4_EN, M4_RPWM, M4_LPWM};
  for (uint8_t i = 0; i < sizeof(outs); i++) pinMode(outs[i], OUTPUT);
  halt();
  Serial.begin(115200);
  pinMode(ESTOP_PIN, INPUT_PULLUP);
  uint8_t ins[] = {ENC_FL_A, ENC_FL_B, ENC_RL_A, ENC_RL_B, ENC_FR_A, ENC_FR_B, ENC_RR_A, ENC_RR_B};
  for (uint8_t i = 0; i < sizeof(ins); i++) pinMode(ins[i], INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(ENC_FL_A), isr_fl, RISING);
  attachInterrupt(digitalPinToInterrupt(ENC_RL_A), isr_rl, RISING);
  attachInterrupt(digitalPinToInterrupt(ENC_FR_A), isr_fr, RISING);
  attachInterrupt(digitalPinToInterrupt(ENC_RR_A), isr_rr, RISING);

  // servos: write rest angle before attach so they start at rest
  for (int i = 0; i < 3; i++) servos[i].write(sv_cur[i]);
  for (int i = 0; i < 3; i++) servos[i].attach(SERVO_PIN[i], 500, 2500);

  wdt_enable(WDTO_500MS);
  counts(odo_fl, odo_rl, odo_fr, odo_rr);
  last_l = odo_fl + odo_rl; last_r = odo_fr + odo_rr;
  estop_latched = estop();
  last_cmd = last_ctrl = last_odom = last_servo = millis();
  Serial.println("READY,aruco_demo_mega,cpr=1295,imu=0,servos=3");
}

void loop() {
  wdt_reset();
  unsigned long now = millis();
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
  servo_update(now);
}
