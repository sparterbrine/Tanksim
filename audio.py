import pygame
import os

class MusicPlayer:
    def __init__(self):
        # Initialize the mixer specifically for audio
        pygame.mixer.init()
        self.current_track = None

    def play_background(self, filepath="assets/combat_bgm.ogg"):
        """Plays the main background track on an infinite loop."""
        if not os.path.exists(filepath):
            print(f"[Audio] Warning: Music file '{filepath}' not found.")
            return
        
        try:
            pygame.mixer.music.load(filepath)
            pygame.mixer.music.play(-1) # -1 means loop indefinitely
            self.current_track = "background"
        except pygame.error as e:
            print(f"[Audio] Error loading music '{filepath}': {e}")

    def play_event_music(self, filepath, loop=0):
        """Plays a one-off track (like a victory or game over theme)."""
        if not os.path.exists(filepath):
            print(f"[Audio] Warning: Event music '{filepath}' not found.")
            return
        
        try:
            pygame.mixer.music.load(filepath)
            pygame.mixer.music.play(loop)
            self.current_track = "event"
        except pygame.error as e:
            print(f"[Audio] Error loading event music '{filepath}': {e}")

    def stop(self):
        """Stops the current music immediately."""
        pygame.mixer.music.stop()
        self.current_track = None