"""Shared facts about the film, so every part and the join agree."""
FPS, SECONDS, WIDTH, HEIGHT = 24, 20, 3840, 2160
FRAMES = FPS * SECONDS

def frames_of(part, parts):
    """Contiguous block of frame numbers for one part; blocks cover the film exactly once."""
    if not 0 <= part < parts: raise ValueError(f"part {part} outside 0..{parts-1}")
    return range(part * FRAMES // parts, (part + 1) * FRAMES // parts)
