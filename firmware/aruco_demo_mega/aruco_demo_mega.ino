/*
 * aruco_demo_mega.ino — Simple standalone bench demo for Arduino MEGA 2560.
 * Pairs with PC script: scripts/aruco_webcam_demo.py (integrated webcam index 0).
 *
 * Requires NO extra libraries (just built-in Arduino core).
 * Upload ONLY this file to test ArUco tracking -> motor control.
 *
 * EXACT PIN MAP (M1=FL, M2=RL, M3=FR, M4=RR)
 *   M1 (FL): RPWM=10, LPWM=11, EN=22
 *   M2 (RL): RPWM= 6, LPWM= 7, EN=23
 *   M3 (FR): RPWM= 8, LPWM= 9, EN=24
 *   M4 (RR): RPWM=45, LPWM=44, EN=46
 *   Conveyor (kept OFF): RPWM=12, LPWM=13, EN=31
 *   E-stop: pin 30 (INPUT_PULLUP; active HIGH for NC switch to GND)
 *     -> For a desk demo before wiring the switch, jumper pin 30 to GND.
 *     -> Removing the jumper immediately stops all 4 motors.
 *
 * USB Serial @ 115200 baud (newline-terminated, 500 ms watchdog):
 *   F         -> Slow forward
 *   B         -> Slow reverse
 *   L         -> Turn left in place
 *   R         -> Turn right in place
 *   S         -> Stop immediately
 *   PING      -> Heartbeat (keeps watchdog alive)
 *   ESTOP_CLR -> Clear latched E-stop (only when pin 30 is safe)
 */

#include <Arduino.h>

// ======================= MOTOR PINS =====================================
#define M1_RPWM 10
#define M1_LPWM 11
#define M1_EN   22

#define M2_RPWM  6
#define M2_LPWM  7
#define M2_EN   23

#define M3_RPWM  8
#define M3_LPWM  9
#define M3_EN   24

#define M4_RPWM 45
#define M4_LPWM 44
#define M4_EN   46

// Conveyor (kept safely OFF — note pin 13 is CONV_LPWM, not an LED!)
#define CONV_RPWM 12
#define CONV_LPWM 13
#define CONV_EN   31

// Hardware E-stop (kept active; NC switch to GND pulls pin LOW when safe)
#define ESTOP_PIN         30
#define ESTOP_ACTIVE_HIGH  1

// Direction signs (flip if any wheel spins backward when 'F' is sent)
const bool M1_INVERT = false;   // FL
const bool M2_INVERT = false;   // RL
const bool M3_INVERT = true;    // FR
const bool M4_INVERT = true;    // RR

// Safe bench demo speed (0..255)
const int DEMO_PWM = 90;

const unsigned long SERIAL_BAUD       = 115200UL;
const unsigned long SERIAL_TIMEOUT_MS = 500UL;
const unsigned long STAT_PERIOD_MS    = 250UL;

char g_rx_buf[32];
uint8_t g_rx_len = 0;
char g_active_cmd = 'S';
bool g_estop_latched = false;
unsigned long g_last_cmd_ms = 0;
unsigned long g_last_stat_ms = 0;

static bool estop_active() {
  int v = digitalRead(ESTOP_PIN);
  return ESTOP_ACTIVE_HIGH ? (v == HIGH) : (v == LOW);
}

static void set_bts(uint8_t rpwm, uint8_t lpwm, uint8_t en, int pwm, bool invert) {
  if (invert) pwm = -pwm;
  pwm = constrain(pwm, -255, 255);
  if (pwm == 0) {
    analogWrite(rpwm, 0);
    analogWrite(lpwm, 0);
    digitalWrite(en, LOW);
  } else if (pwm > 0) {
    digitalWrite(en, HIGH);
    analogWrite(lpwm, 0);
    analogWrite(rpwm, pwm);
  } else {
    digitalWrite(en, HIGH);
    analogWrite(rpwm, 0);
    analogWrite(lpwm, -pwm);
  }
}

static void stop_all() {
  set_bts(M1_RPWM, M1_LPWM, M1_EN, 0, false);
  set_bts(M2_RPWM, M2_LPWM, M2_EN, 0, false);
  set_bts(M3_RPWM, M3_LPWM, M3_EN, 0, false);
  set_bts(M4_RPWM, M4_LPWM, M4_EN, 0, false);
  analogWrite(CONV_RPWM, 0);
  analogWrite(CONV_LPWM, 0);
  digitalWrite(CONV_EN, LOW);
}

static void apply_cmd(char c) {
  if (g_estop_latched) {
    g_active_cmd = 'S';
    stop_all();
    return;
  }
  g_active_cmd = c;
  int l = 0, r = 0;
  if (c == 'F')      { l =  DEMO_PWM; r =  DEMO_PWM; }
  else if (c == 'B') { l = -DEMO_PWM; r = -DEMO_PWM; }
  else if (c == 'L') { l = -DEMO_PWM; r =  DEMO_PWM; }
  else if (c == 'R') { l =  DEMO_PWM; r = -DEMO_PWM; }
  else               { g_active_cmd = 'S'; stop_all(); return; }

  set_bts(M1_RPWM, M1_LPWM, M1_EN, l, M1_INVERT);
  set_bts(M2_RPWM, M2_LPWM, M2_EN, l, M2_INVERT);
  set_bts(M3_RPWM, M3_LPWM, M3_EN, r, M3_INVERT);
  set_bts(M4_RPWM, M4_LPWM, M4_EN, r, M4_INVERT);
}

static void handle_line(char *line) {
  while (*line == ' ' || *line == '\t') line++;
  if (*line == '\0') return;
  unsigned long now = millis();

  if (strcmp(line, "PING") == 0) {
    g_last_cmd_ms = now;
    return;
  }
  if (strcmp(line, "ESTOP_CLR") == 0) {
    if (!estop_active()) {
      g_estop_latched = false;
      g_last_cmd_ms = now;
      Serial.println("OK,ESTOP_CLEARED");
    } else {
      Serial.println("ERR,ESTOP_ACTIVE");
    }
    return;
  }
  if (strlen(line) == 1) {
    char c = line[0];
    if (c == 'F' || c == 'B' || c == 'L' || c == 'R' || c == 'S') {
      g_last_cmd_ms = now;
      apply_cmd(c);
      return;
    }
  }
  Serial.println("ERR,UNKNOWN_CMD");
}

void setup() {
  Serial.begin(SERIAL_BAUD);
  pinMode(ESTOP_PIN, INPUT_PULLUP);
  pinMode(M1_EN, OUTPUT); pinMode(M1_RPWM, OUTPUT); pinMode(M1_LPWM, OUTPUT);
  pinMode(M2_EN, OUTPUT); pinMode(M2_RPWM, OUTPUT); pinMode(M2_LPWM, OUTPUT);
  pinMode(M3_EN, OUTPUT); pinMode(M3_RPWM, OUTPUT); pinMode(M3_LPWM, OUTPUT);
  pinMode(M4_EN, OUTPUT); pinMode(M4_RPWM, OUTPUT); pinMode(M4_LPWM, OUTPUT);
  pinMode(CONV_EN, OUTPUT); pinMode(CONV_RPWM, OUTPUT); pinMode(CONV_LPWM, OUTPUT);
  stop_all();
  g_estop_latched = estop_active();
  g_last_cmd_ms = millis();
  g_last_stat_ms = millis();
  Serial.println("READY,aruco_demo_mega,baud=115200");
}

void loop() {
  unsigned long now = millis();

  // E-stop always wins
  if (estop_active()) {
    g_estop_latched = true;
    g_active_cmd = 'S';
    stop_all();
  }

  // Serial parser
  while (Serial.available() > 0) {
    char ch = (char)Serial.read();
    if (ch == '\r') continue;
    if (ch == '\n') {
      g_rx_buf[g_rx_len] = '\0';
      if (g_rx_len > 0) handle_line(g_rx_buf);
      g_rx_len = 0;
    } else if (g_rx_len < sizeof(g_rx_buf) - 1) {
      g_rx_buf[g_rx_len++] = ch;
    } else {
      g_rx_len = 0;
    }
  }

  // Watchdog failsafe: stop if PC stops talking for 500 ms
  if ((now - g_last_cmd_ms) > SERIAL_TIMEOUT_MS && g_active_cmd != 'S') {
    g_active_cmd = 'S';
    stop_all();
  }

  // 4 Hz status heartbeat back to PC
  if ((now - g_last_stat_ms) >= STAT_PERIOD_MS) {
    g_last_stat_ms = now;
    Serial.print("STAT,");
    Serial.print(g_active_cmd);
    Serial.print(',');
    Serial.println(g_estop_latched ? 1 : 0);
  }
}
