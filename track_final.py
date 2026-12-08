import math
import platform
import re
import time

import cv2
import serial
from ultralytics import YOLO

# ======================= НАСТРОЙКИ =======================
COM_PORT = "COM5"
BAUD = 115200
GRBL_VERSION = "auto"

CAM_INDEX = 0
TARGET = "bottle"
CONF = 0.4
MODEL_PATH = r"C:\yolov8n.pt"
IMGSZ = 320

HFOV_DEG = 60.0
GAIN = 0.7
DEADBAND = 1.5
MAX_STEP_DEG = 15.0

INVERT_PAN = False
INVERT_TILT = False

# ======================= МЕХАНИКА =======================
MOTOR_FULL_STEPS = 200     # 1.8 град/шаг (NEMA17)
MICROSTEP = 16             # джамперы M0-M2 на драйвере

# Редукторы для осей X и Y
GEAR_BIG_X = 102           # зубья на оси X (горизонталь)
GEAR_SMALL_X = 21          # зубья на моторе X
GEAR_RATIO_X = GEAR_BIG_X / GEAR_SMALL_X

GEAR_BIG_Y = 140           # зубья на оси Y (вертикаль)
GEAR_SMALL_Y = 30          # зубья на моторе Y
GEAR_RATIO_Y = GEAR_BIG_Y / GEAR_SMALL_Y

# Шагов на 1 градус выходной оси (GRBL считает "1 мм" = 1 градус)
STEPS_PER_DEG_X = MOTOR_FULL_STEPS * MICROSTEP * GEAR_RATIO_X / 360.0
STEPS_PER_DEG_Y = MOTOR_FULL_STEPS * MICROSTEP * GEAR_RATIO_Y / 360.0

# Скорость в градусах/мин (в GRBL "мм/мин")
FEED = 500
MAX_RATE = 3000            # $110/$111
ACCEL = 100                # $120/$121
WRITE_GRBL_SETTINGS = True # Записать настройки в GRBL при старте
HOLD_MOTORS = True         # Держать моторы под током ($1=255)

SETTLE = 0.12

# ======================= ПОИСК (ПАТРУЛЬ) =======================
PATROL_ENABLED = True
PATROL_LIMIT_DEG = 180.0
PATROL_STEP_DEG = 1.0
PATROL_DELAY = 1
# ==================================================================

# ======================= СПУСК (СЕРВОПРИВОД) =======================
# Серво на пине D11 (Z-STEP на CNC Shield). Управляется через M3 S...
FIRE_ENABLED = True        
SERVO_PRESS_S = 1000       # Значение S для нажатия (1280 - подобрано под GRBL-Servo, обычно около 90 град)
SERVO_REST_S = 0           # Исходное положение
SERVO_HOLD = 0.25          # Сколько секунд держать спуск нажатым
FIRE_TOL_DEG = 1.5         # Цель должна быть ближе к центру для выстрела
FIRE_LOCK_TIME = 1.0       # Сколько секунд цель должна быть в центре
FIRE_MIN_CONF = 0.6        # Минимальная уверенность YOLO
FIRE_COOLDOWN = 4.0        # Пауза между выстрелами
FIRE_MAX_SHOTS = 3         # Лимит выстрелов до предохранителя
FORBIDDEN_TARGETS = {"person"}   # По людям не стреляем
# ====================================================================

class Turret:
    """Arduino + CNC Shield: наведение камеры и поиск цели."""

    def __init__(self):
        self.ser = serial.Serial(COM_PORT, BAUD, timeout=0)
        self.rx = b""
        self.state = "?"
        self.busy = False
        self.moved_at = 0.0
        self.free_at = 0.0
        self.last_poll = 0.0
        self.last_unlock = 0.0
        self.pan_deg = 0.0
        self.patrol_dir = 1
        self.press_until = 0.0
        self.lost = False      
        self.lost_at = 0.0
        self.v09 = GRBL_VERSION == "0.9"
        
        time.sleep(2.0)
        banner = " ".join(self.read_lines())
        if GRBL_VERSION == "auto":
            if "Grbl 0.9" in banner:
                self.v09 = True
            elif "Grbl 1." not in banner:
                print("Не увидел приветствие GRBL, считаю версию 1.1.")
        print("Версия GRBL:", "0.9 (старая)" if self.v09 else "1.1")
        print(f"Шагов на градус (X): {STEPS_PER_DEG_X:.3f} (редукция {GEAR_RATIO_X:.3f})")
        print(f"Шагов на градус (Y): {STEPS_PER_DEG_Y:.3f} (редукция {GEAR_RATIO_Y:.3f})")
        
        self.ser.reset_input_buffer()
        self.write(b"\r\n\r\n")
        time.sleep(0.3)
        self.ser.reset_input_buffer()
        self.write(b"$X\n")
        time.sleep(0.3)
        
        if WRITE_GRBL_SETTINGS:
            for cmd in (
                f"$100={STEPS_PER_DEG_X:.4f}",  # Шаги на градус для X
                f"$101={STEPS_PER_DEG_Y:.4f}",  # Шаги на градус для Y
                f"$110={MAX_RATE}",
                f"$111={MAX_RATE}",
                f"$120={ACCEL}",
                f"$121={ACCEL}",
                f"$1={255 if HOLD_MOTORS else 25}",
            ):
                self.write((cmd + "\n").encode())
                time.sleep(0.1)
                
        self.write(b"G91\n")
        self.servo_rest()  
        time.sleep(0.2)
        self.hold()
        for line in self.read_lines():
            print("GRBL:", line)

    def hold(self):
        if not HOLD_MOTORS:
            return
        if self.v09:
            self.write(b"G1X0.05Y0.05F200\n")
            self.write(b"G1X-0.05Y-0.05F200\n")
        else:
            self.write(b"$J=G21G91X0.05Y0.05F200\n")
            self.write(b"$J=G21G91X-0.05Y-0.05F200\n")
        time.sleep(0.5)

    def write(self, data: bytes):
        if self.lost:
            return
        try:
            self.ser.write(data)
        except Exception as e:
            self.lost = True
            self.lost_at = time.time()
            self.state = "LOST"
            self.busy = False
            self.press_until = 0.0
            print("СВЯЗЬ С ПЛАТОЙ ПОТЕРЯНА:", e)

    def reconnect(self):
        try:
            self.ser.close()
        except Exception:
            pass
        try:
            self.ser = serial.Serial(COM_PORT, BAUD, timeout=0)
        except Exception:
            return False 
        self.lost = False
        self.rx = b""
        self.state = "?"
        self.busy = False
        self.press_until = 0.0
        self.pan_deg = 0.0
        time.sleep(2.0)
        try:
            self.ser.reset_input_buffer()
        except Exception:
            pass
        self.write(b"$X\n")
        time.sleep(0.3)
        self.write(b"G91\n")
        self.servo_rest()
        time.sleep(0.2)
        return not self.lost

    def read_lines(self):
        lines = []
        try:
            self.rx += self.ser.read(self.ser.in_waiting)
        except Exception:
            return lines
        while b"\n" in self.rx:
            raw, self.rx = self.rx.split(b"\n", 1)
            line = raw.decode(errors="ignore").strip()
            if line:
                lines.append(line)
        return lines

    def update(self):
        now = time.time()
        if self.lost:
            if now - self.lost_at > 2.0:
                self.lost_at = now
                if self.reconnect():
                    print("Связь с платой восстановлена.")
            return
        if now - self.last_poll > 0.03:
            self.write(b"?")
            self.last_poll = now
        for line in self.read_lines():
            if line.startswith("<"):
                self.state = re.split(r"[|,>]", line[1:])[0]
                if self.busy and self.state == "Idle" and now - self.moved_at > 0.05:
                    self.busy = False
                    self.free_at = now + SETTLE
            elif line.lower().startswith("error") or "alarm" in line.lower():
                print("GRBL:", line)
        if self.state.startswith("Alarm") and now - self.last_unlock > 1.0:
            self.write(b"$X\n")
            self.last_unlock = now
            self.busy = False
        if self.busy and now - self.moved_at > 2.0:
            self.busy = False
        if self.press_until and now >= self.press_until:
            self.servo_rest()  
            self.press_until = 0.0

    def ready(self) -> bool:
        return (not self.lost) and (not self.busy) and (time.time() >= self.free_at) and self.press_until == 0.0

    def move(self, dx: float, dy: float):
        self.pan_deg += dx
        if INVERT_PAN:
            dx = -dx
        if INVERT_TILT:
            dy = -dy
        if self.v09:
            cmd = f"G1X{dx:.3f}Y{dy:.3f}F{FEED}\n"
        else:
            cmd = f"$J=G21G91X{dx:.3f}Y{dy:.3f}F{FEED}\n"
        self.write(cmd.encode())
        self.busy = True
        self.moved_at = time.time()

    def patrol_step(self):
        next_pan = self.pan_deg + (PATROL_STEP_DEG * self.patrol_dir)
        if next_pan >= PATROL_LIMIT_DEG:
            self.patrol_dir = -1
        elif next_pan <= -PATROL_LIMIT_DEG:
            self.patrol_dir = 1
        self.move(PATROL_STEP_DEG * self.patrol_dir, 0.0)

    def servo_rest(self):
        self.write(f"M3 S{SERVO_REST_S}\n".encode())

    def press(self):
        self.write(f"M3 S{SERVO_PRESS_S}\n".encode())
        self.press_until = time.time() + SERVO_HOLD

    def release(self):
        self.servo_rest()
        self.press_until = 0.0

    def stop(self):
        if self.v09:
            self.write(b"!")
            time.sleep(0.05)
            self.write(b"\x18")
            time.sleep(0.4)
            try:
                self.ser.reset_input_buffer()
            except Exception:
                pass
            self.rx = b""
            self.write(b"G91\n")
            self.hold()
        else:
            self.write(b"\x85")
        self.busy = False
        self.servo_rest()  
        self.press_until = 0.0

    def zero(self):
        self.pan_deg = 0.0
        self.write(b"G92X0Y0\n")

    def close(self):
        try:
            self.stop()
            time.sleep(0.4)          
            self.write(b"M5\n")      
            time.sleep(0.1)
            self.ser.close()
        except Exception:
            pass


def open_camera():
    print("Поиск камеры...")
    for index in [CAM_INDEX, 0, 1, 2]:
        if platform.system() == "Windows":
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(index)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                print(f"Камера найдена на индексе {index}")
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                return cap
        cap.release()
    return None


def main():
    try:
        turret = Turret()
        print(f"Порт {COM_PORT} открыт.")
    except Exception as e:
        print(f"ОШИБКА: не открылся порт {COM_PORT}. Закрой Serial Monitor в Arduino IDE.\n{e}")
        return

    cap = open_camera()
    if cap is None:
        print("ОШИБКА: камера не найдена. Проверь USB и CAM_INDEX.")
        turret.close()
        return

    print("Загрузка модели YOLO...")
    model = YOLO(MODEL_PATH)
    target_id = None
    for i, name in model.names.items():
        if name == TARGET:
            target_id = i
            break
    if target_id is None:
        print(f"ОШИБКА: класс '{TARGET}' не найден в модели.")
        turret.close()
        cap.release()
        return

    fire_ok = FIRE_ENABLED and TARGET.lower() not in FORBIDDEN_TARGETS
    if FIRE_ENABLED and not fire_ok:
        print(f"По цели '{TARGET}' стрельба запрещена, спуск отключён.")
    armed = False          
    lock_since = None
    last_fire = 0.0
    shots = 0
    tracking = False
    patrolling = False
    last_seen_time = 0.0
    prev = time.time()
    fps = 0.0
    print("Готово. 'a' - слежение, 'f' - взвести/снять СПУСК, ПРОБЕЛ - нажать на спуск вручную, 's' - стоп, 'z' - обнулить, j/l/i/k - ручное, q - выход.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Не удалось прочитать кадр с камеры.")
                break

            turret.update()

            h, w = frame.shape[:2]
            cx0, cy0 = w // 2, h // 2
            focal = (w / 2) / math.tan(math.radians(HFOV_DEG) / 2)

            res = model(frame, classes=[target_id], conf=CONF, imgsz=IMGSZ, verbose=False)[0]

            best, best_d = None, 1e12
            for b in res.boxes:
                x1, y1, x2, y2 = map(int, b.xyxy[0])
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                d = (cx - cx0) ** 2 + (cy - cy0) ** 2
                if d < best_d:
                    best_d, best = d, (x1, y1, x2, y2, cx, cy, float(b.conf[0]))

            cv2.line(frame, (cx0 - 15, cy0), (cx0 + 15, cy0), (0, 255, 255), 1)
            cv2.line(frame, (cx0, cy0 - 15), (cx0, cy0 + 15), (0, 255, 255), 1)

            target_locked = False
            if best:
                last_seen_time = time.time()
                if patrolling:
                    turret.stop()
                    patrolling = False

                x1, y1, x2, y2, cx, cy, conf = best
                ang_x = math.degrees(math.atan((cx - cx0) / focal))
                ang_y = math.degrees(math.atan((cy - cy0) / focal))
                target_locked = (abs(ang_x) < FIRE_TOL_DEG and abs(ang_y) < FIRE_TOL_DEG
                                 and conf >= FIRE_MIN_CONF)

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
                cv2.putText(frame, f"err deg: {ang_x:+.1f}, {ang_y:+.1f}", (10, h - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

                if tracking and turret.ready():
                    dx = 0.0 if abs(ang_x) < DEADBAND else ang_x * GAIN
                    dy = 0.0 if abs(ang_y) < DEADBAND else -ang_y * GAIN
                    dx = max(-MAX_STEP_DEG, min(MAX_STEP_DEG, dx))
                    dy = max(-MAX_STEP_DEG, min(MAX_STEP_DEG, dy))
                    if dx != 0.0 or dy != 0.0:
                        turret.move(dx, dy)
                    else:
                        cv2.putText(frame, "CENTERED", (cx0 - 40, cy0 - 25),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                if tracking and PATROL_ENABLED and (time.time() - last_seen_time >= PATROL_DELAY):
                    patrolling = True
                    cv2.putText(frame, f"SEARCHING... ({turret.pan_deg:+.0f} deg)", (cx0 - 95, cy0 - 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 165, 255), 2)
                    if turret.ready():
                        turret.patrol_step()

            # ---------- СПУСК ----------
            now_f = time.time()
            if armed and tracking and target_locked and turret.ready():
                if lock_since is None:
                    lock_since = now_f
                elif now_f - lock_since >= FIRE_LOCK_TIME and now_f - last_fire >= FIRE_COOLDOWN:
                    turret.press()
                    shots += 1
                    last_fire = now_f
                    lock_since = None
                    print(f"ВЫСТРЕЛ {shots}/{FIRE_MAX_SHOTS}")
                    if shots >= FIRE_MAX_SHOTS:
                        armed = False
                        print("Лимит выстрелов: спуск снова на предохранителе.")
            elif not (armed and tracking and target_locked):
                lock_since = None
            if fire_ok:
                if armed:
                    lock_txt = f"  LOCK {now_f - lock_since:.1f}/{FIRE_LOCK_TIME:.1f}" if lock_since else ""
                    cv2.putText(frame, f"ARMED {shots}/{FIRE_MAX_SHOTS}{lock_txt}", (10, 44),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                else:
                    cv2.putText(frame, "SAFE (press f to arm)", (10, 44),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 0), 1)

            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - prev, 1e-6)
            prev = now
            status = "SEARCHING" if (tracking and patrolling) else ("TRACKING ON" if tracking else "tracking off (press a)")
            color = (0, 165, 255) if (tracking and patrolling) else ((0, 0, 255) if tracking else (0, 255, 255))
            cv2.putText(frame, f"FPS {fps:.0f}  {status}  pan:{turret.pan_deg:+.0f} [{turret.state}]", (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            cv2.imshow("track", frame)

            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord("q")):
                break
            elif k == ord("a"):
                tracking = not tracking
                patrolling = False
                armed = False
                lock_since = None
                if tracking:
                    last_seen_time = time.time() - PATROL_DELAY
                else:
                    turret.stop()
            elif k == ord("s"):
                tracking = False
                patrolling = False
                armed = False
                lock_since = None
                turret.stop()
            elif k == ord("f"):
                if not fire_ok:
                    print("Спуск выключен настройками (FIRE_ENABLED / запрещённая цель).")
                else:
                    armed = not armed
                    shots = 0
                    lock_since = None
                    print("СПУСК ВЗВЕДЁН (ARMED)" if armed else "Спуск на предохранителе (SAFE)")
            elif k == 32:  
                if not fire_ok:
                    print("Спуск выключен настройками (FIRE_ENABLED / запрещённая цель).")
                elif turret.press_until == 0.0:
                    turret.press()
                    last_fire = time.time()  
                    lock_since = None
                    print("РУЧНОЙ ВЫСТРЕЛ (пробел)")
            elif k == ord("z"):
                turret.zero()
            elif k == ord("j"):
                turret.move(-2.0, 0.0)
            elif k == ord("l"):
                turret.move(2.0, 0.0)
            elif k == ord("i"):
                turret.move(0.0, 2.0)
            elif k == ord("k"):
                turret.move(0.0, -2.0)
    finally:
        print("Завершение работы...")
        turret.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()