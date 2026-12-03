import argparse
import os
import time

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

try:
    import pygame
    from renderer import render_frame
    from timeline import story_state
except ModuleNotFoundError as error:
    if error.name not in {"pygame", "numpy"}:
        raise
    raise SystemExit(
        f"Missing dependency `{error.name}` for this Python interpreter. "
        "Install dependencies with `python -m pip install -r requirements.txt`, "
        "then run `python main.py` using the same interpreter."
    ) from error




WIDTH, HEIGHT = 960, 540
FONT_SIZE = 10
FPS = 30
DEFAULT_DURATION = 18.0
DEFAULT_FINALE_HOLD = 30.0
BACKGROUND = (3, 7, 14)


def parse_args():
    parser = argparse.ArgumentParser(description="A Christmas story in ASCII.")
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION,
                        help="story duration before the finale hold in seconds (default: %(default)s)")
    parser.add_argument("--finale-hold", type=float, default=DEFAULT_FINALE_HOLD,
                        help="finale celebration hold in seconds (default: %(default)s)")
    parser.add_argument("--record", action="store_true",
                        help="save one PNG per frame to the frames folder")
    parser.add_argument("--output", default="frames",
                        help="recording folder (default: %(default)s)")
    args = parser.parse_args()
    if args.duration <= 0:
        parser.error("--duration must be greater than zero")
    if args.finale_hold < 0:
        parser.error("--finale-hold must be zero or greater")
    return args


def main():
    args = parse_args()
    if args.record:
        os.makedirs(args.output, exist_ok=True)

    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("A Little Christmas Gift")
    font = pygame.font.SysFont(
        "consolas,menlo,dejavusansmono,liberationmono,couriernew",
        FONT_SIZE,
        bold=True,
    )
    clock = pygame.time.Clock()
    started_at = time.perf_counter()
    frame = 0
    running = True
    total_duration = args.duration + args.finale_hold

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    started_at = time.perf_counter()
                    frame = 0

        if not running:
            break

        elapsed = frame / FPS if args.record else min(
            time.perf_counter() - started_at, total_duration
        )
        state = story_state(elapsed, args.duration, args.finale_hold)
        screen.fill(BACKGROUND)
        render_frame(screen, font, elapsed, state)
        pygame.display.flip()

        if args.record:
            pygame.image.save(screen, os.path.join(args.output, f"frame_{frame:05d}.png"))
            frame += 1
            if frame >= int(total_duration * FPS):
                running = False
        else:
            clock.tick(60)
            frame += 1

    pygame.quit()


if __name__ == "__main__":
    main()
