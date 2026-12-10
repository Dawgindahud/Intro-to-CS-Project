"""Live preview window with a clickable pause/play button.

Controls: click the button (top-left) or press Space to pause/play, q or Esc to quit.
The button is drawn on a copy of the frame, so it never ends up in the saved video.
"""
import cv2
import numpy as np

WINDOW = "result"


class Player:
    def __init__(self):
        self.paused = False
        self.quit = False
        self._button = (0, 0, 0, 0)  # x1, y1, x2, y2 in image pixels
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)  # raises cv2.error on headless OpenCV
        cv2.setMouseCallback(WINDOW, self._on_mouse)

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            x1, y1, x2, y2 = self._button
            if x1 <= x <= x2 and y1 <= y <= y2:
                self.paused = not self.paused

    def _draw(self, frame):
        view = frame.copy()
        h = view.shape[0]
        size = max(40, h // 12)
        pad = size // 4
        x1, y1, x2, y2 = pad, pad, pad + size, pad + size
        self._button = (x1, y1, x2, y2)

        overlay = view.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (40, 40, 40), -1)
        cv2.addWeighted(overlay, 0.6, view, 0.4, 0, view)
        cv2.rectangle(view, (x1, y1), (x2, y2), (255, 255, 255), 2)

        m = size // 4  # icon margin inside the button
        if self.paused:  # show a "play" triangle
            pts = [[x1 + m, y1 + m], [x1 + m, y2 - m], [x2 - m, (y1 + y2) // 2]]
            cv2.fillPoly(view, [np.array(pts, np.int32)], (255, 255, 255))
            org, scale = (x2 + pad, (y1 + y2) // 2 + 8), max(0.6, size / 80)
            text = "PAUSED - click or Space to play"
            cv2.putText(view, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5)  # outline
            cv2.putText(view, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 255), 2)
        else:  # show a "pause" double bar
            bw = max(4, size // 6)
            cv2.rectangle(view, (x1 + m, y1 + m), (x1 + m + bw, y2 - m), (255, 255, 255), -1)
            cv2.rectangle(view, (x2 - m - bw, y1 + m), (x2 - m, y2 - m), (255, 255, 255), -1)
        return view

    def _handle_key(self, key):
        if key in (ord("q"), 27):
            self.quit = True
        elif key == ord(" "):
            self.paused = not self.paused

    def _window_closed(self):
        try:
            return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:
            return True

    def show(self, frame):
        """Show one frame. While paused, keep the window responsive until play or quit."""
        cv2.imshow(WINDOW, self._draw(frame))
        self._handle_key(cv2.waitKey(1) & 0xFF)
        while self.paused and not self.quit:
            cv2.imshow(WINDOW, self._draw(frame))
            self._handle_key(cv2.waitKey(30) & 0xFF)
            if self._window_closed():
                self.quit = True
        if self._window_closed():
            self.quit = True
