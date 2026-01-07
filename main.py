import pygame
import random
import time
import cv2
import threading
import warnings
warnings.filterwarnings("ignore")

# ===================== INIT =====================
pygame.init()

WIDTH, HEIGHT = 800, 600
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Jet Shooting Game with Emotion Detection")

clock = pygame.time.Clock()

# ===================== ASSETS =====================
try:
    jet_img = pygame.image.load("jet.png")
    jet_img = pygame.transform.scale(jet_img, (60, 80))
except:
    print("jet.png not found — using rectangle")
    jet_img = None

# ===================== COLORS =====================
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
GREEN = (0, 255, 0)

# ===================== GAME VARIABLES =====================
jet_x = WIDTH // 2
jet_y = HEIGHT - 100
jet_speed = 5

bullets = []
stars = []
score = 0

difficulty_level = 2
current_mood = "Neutral"
game_running = True

# ===================== TIMER =====================
GAME_DURATION = 30
timer_start = time.time()

# ===================== FIRING =====================
FIRE_COOLDOWN = 0.2
last_fire_time = 0

# ===================== CAMERA =====================
latest_frame = None
frame_lock = threading.Lock()

CAM_PANEL_W, CAM_PANEL_H = 200, 150
CAM_PANEL_POS = (WIDTH - CAM_PANEL_W - 10, 10)

# ===================== FACE DATA =====================
face_box = None
face_emotion = ""

# ===================== EMOTION THREAD =====================
def detect_emotion(check_interval=5):
    global difficulty_level, current_mood, game_running
    global latest_frame, face_box, face_emotion

    from deepface import DeepFace
    last_check = 0

    while game_running:
        if time.time() - last_check < check_interval:
            time.sleep(0.1)
            continue
        last_check = time.time()

        with frame_lock:
            frame_copy = None if latest_frame is None else latest_frame.copy()

        if frame_copy is None:
            continue

        small = cv2.resize(frame_copy, (0, 0), fx=0.5, fy=0.5)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        try:
            faces = DeepFace.extract_faces(
                img_path=rgb,
                detector_backend="retinaface",
                enforce_detection=False
            )

            if faces:
                region = faces[0]["facial_area"]
                face_box = {
                    "x": int(region["x"] * 2),
                    "y": int(region["y"] * 2),
                    "w": int(region["w"] * 2),
                    "h": int(region["h"] * 2),
                }

                analysis = DeepFace.analyze(
                    img_path=rgb,
                    actions=["emotion"],
                    enforce_detection=False
                )

                emotion = analysis[0]["dominant_emotion"]
                face_emotion = emotion.capitalize()
                current_mood = face_emotion

                if emotion == "happy":
                    difficulty_level = 3
                elif emotion in ["sad", "angry", "fear", "disgust"]:
                    difficulty_level = 1
                else:
                    difficulty_level = 2

                print("Detected emotion:", emotion)
            else:
                face_box = None
                face_emotion = "Neutral"
                difficulty_level = 2
                current_mood = "Neutral"

        except Exception as e:
            print("Emotion error:", e)
            face_box = None
            face_emotion = "Neutral"
            difficulty_level = 2
            current_mood = "Neutral"

    print("Emotion thread stopped")

# ===================== DRAW FUNCTIONS =====================
def draw_jet(x, y):
    if jet_img:
        screen.blit(jet_img, (x, y))
    else:
        pygame.draw.rect(screen, WHITE, (x, y, 60, 80))

def frame_to_surface(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (CAM_PANEL_W, CAM_PANEL_H))
    return pygame.image.frombuffer(resized.tobytes(), (CAM_PANEL_W, CAM_PANEL_H), "RGB")

# ===================== MAIN =====================
def main():
    global jet_x, score, game_running, latest_frame, last_fire_time

    cap = cv2.VideoCapture(0)
    camera_available = cap.isOpened()

    if not camera_available:
        print("Camera not available")

    emotion_thread = threading.Thread(target=detect_emotion, daemon=True)
    emotion_thread.start()

    running = True
    timer_start = time.time()

    while running:
        screen.fill(BLACK)

        # -------- Camera --------
        cam_surf = None
        frame = None
        if camera_available:
            ret, frame = cap.read()
            if ret:
                with frame_lock:
                    latest_frame = frame.copy()
                cam_surf = frame_to_surface(frame)

        # -------- Timer --------
        elapsed = time.time() - timer_start
        if elapsed >= GAME_DURATION:
            print("Time's up!")
            running = False
            game_running = False

        # -------- Events --------
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                game_running = False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                if time.time() - last_fire_time >= FIRE_COOLDOWN:
                    bullets.append([jet_x + 27, jet_y])
                    last_fire_time = time.time()

        keys = pygame.key.get_pressed()
        if keys[pygame.K_LEFT] and jet_x > 0:
            jet_x -= jet_speed
        if keys[pygame.K_RIGHT] and jet_x < WIDTH - 60:
            jet_x += jet_speed

        # -------- Game Logic --------
        if random.randint(1, 40) <= difficulty_level:
            stars.append([random.randint(0, WIDTH - 30), 0])

        for star in stars[:]:
            star[1] += difficulty_level
            pygame.draw.rect(screen, RED, (*star, 30, 30))
            if star[1] > HEIGHT:
                stars.remove(star)

        for bullet in bullets[:]:
            bullet[1] -= 7
            pygame.draw.rect(screen, WHITE, (*bullet, 5, 10))
            if bullet[1] < 0:
                bullets.remove(bullet)

        for star in stars[:]:
            for bullet in bullets[:]:
                if bullet[0] in range(star[0], star[0] + 30) and bullet[1] in range(star[1], star[1] + 30):
                    stars.remove(star)
                    bullets.remove(bullet)
                    score += 10

        draw_jet(jet_x, jet_y)

        # -------- Camera Panel --------
        pygame.draw.rect(screen, (30, 30, 30),
                         (CAM_PANEL_POS[0] - 2, CAM_PANEL_POS[1] - 2, CAM_PANEL_W + 4, CAM_PANEL_H + 4))

        if cam_surf:
            screen.blit(cam_surf, CAM_PANEL_POS)

            if face_box:
                sx = CAM_PANEL_W / frame.shape[1]
                sy = CAM_PANEL_H / frame.shape[0]

                x = int(face_box["x"] * sx) + CAM_PANEL_POS[0]
                y = int(face_box["y"] * sy) + CAM_PANEL_POS[1]
                w = int(face_box["w"] * sx)
                h = int(face_box["h"] * sy)

                pygame.draw.rect(screen, GREEN, (x, y, w, h), 2)
                font_cam = pygame.font.SysFont(None, 20)
                emo = font_cam.render(face_emotion, True, GREEN)
                screen.blit(emo, (x, y - 18))

        # -------- UI --------
        font = pygame.font.SysFont(None, 28)
        screen.blit(font.render(f"Score: {score}", True, WHITE), (10, 10))
        screen.blit(font.render(f"Mood: {current_mood}", True, WHITE), (10, 40))
        screen.blit(font.render(f"Level: {difficulty_level}", True, WHITE), (10, 70))
        screen.blit(font.render(f"Time: {int(GAME_DURATION - elapsed)}s", True, WHITE), (10, 100))

        pygame.display.flip()
        clock.tick(30)

    # -------- Cleanup --------
    game_running = False
    if camera_available:
        cap.release()
    pygame.quit()
    print("Game exited cleanly")

# ===================== RUN =====================
if __name__ == "__main__":
    main()
