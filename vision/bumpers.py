"""Limit switches used as front bumpers (Pi GPIO, internal pull-ups).

Wiring per switch: COM -> GND, NO -> GPIO. Pressed reads low.
    Left = GPIO17 (pin 11), Center = GPIO27 (pin 13), Right = GPIO22 (pin 15)
Unwired pins read high (not pressed), so this is safe to enable before wiring.
"""


class Bumpers:
    NAMES = ("L", "C", "R")

    def __init__(self, pins=(17, 27, 22), chip=0):
        import lgpio
        self.lg = lgpio
        self.h = lgpio.gpiochip_open(chip)
        self.pins = pins
        for p in pins:
            lgpio.gpio_claim_input(self.h, p, lgpio.SET_PULL_UP)

    def pressed(self):
        return tuple(self.lg.gpio_read(self.h, p) == 0 for p in self.pins)

    def hit(self):
        """'C', 'L' or 'R' for the pressed bumper (center wins), else None."""
        l, c, r = self.pressed()
        return "C" if c or (l and r) else "L" if l else "R" if r else None

    def close(self):
        for p in self.pins:
            self.lg.gpio_free(self.h, p)
        self.lg.gpiochip_close(self.h)
