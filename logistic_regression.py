# logistic_regression_clean_white.py
import math
import pandas as pd
from manim import *

class LogisticRegressionScene(Scene):
    def construct(self):
        self.camera.background_color = WHITE

        data = pd.read_csv(
            "https://raw.githubusercontent.com/thomasnield/machine-learning-demo-data/master/classification/simple_logistic_regression.csv"
        )

        # Axes (black lines)
        ax = Axes(
            x_range=[-0.5, 10],
            y_range=[-0.1, 1.1, 0.2],
            axis_config={"include_tip": False, "stroke_width": 2, "color": BLACK},
            y_axis_config={"include_numbers": True, "decimal_number_config": {"color": BLACK}, "font_size": 28, "numbers_to_include": [0, 1]},
        ).set_width(8).to_edge(DOWN)

        # Labels
        x_label = Text("Dependent var.", color=BLACK).scale(0.6).next_to(ax.x_axis, DOWN, buff=0.4)
        y_label = Text("Independent var.", color=BLACK).scale(0.6).rotate(90 * DEGREES).next_to(ax.y_axis, LEFT, buff=0.4)

        self.play(Create(ax), Write(x_label), Write(y_label), run_time=1)

        # Logistic regression function
        m, b = 0.69, -3.18
        logistic = lambda x: 1 / (1 + math.exp(-(b + m * x)))

        # Logistic curve
        curve = ax.plot(logistic, color=BLACK, stroke_width=3)
        max_line = DashedLine(
            ax.c2p(-0.5, 1),
            ax.c2p(10, 1),
            color=BLACK,
            dash_length=0.15,
            stroke_width=2
        )
        self.play(Create(curve), Create(max_line), run_time=1.2)

        # Data points (grayscale)
        true_points = [
            Dot(ax.c2p(row.x, row.y), color=BLACK, radius=0.08)
            for row in data.itertuples() if row.y == 1.0
        ]
        false_points = [
            Dot(ax.c2p(row.x, row.y), color=GRAY, radius=0.08)
            for row in data.itertuples() if row.y == 0.0
        ]
        self.play(
            LaggedStartMap(FadeIn, VGroup(*false_points), lag_ratio=0.05),
            LaggedStartMap(FadeIn, VGroup(*true_points), lag_ratio=0.05),
            run_time=1.0
        )

        # Moving point along curve
        x_tracker = ValueTracker(0.0)
        moving_dot = always_redraw(
            lambda: Dot(
                ax.c2p(x_tracker.get_value(), logistic(x_tracker.get_value())),
                color=BLACK, radius=0.12
            )
        )

        prob_label = always_redraw(
            lambda: MathTex(
                f"P = {logistic(x_tracker.get_value()):.2f}",
                color=BLACK
            ).scale(0.7).next_to(moving_dot, UP, buff=0.3)
        )

        self.play(FadeIn(moving_dot), FadeIn(prob_label))
        self.wait(0.5)
        self.play(x_tracker.animate.set_value(10.0), rate_func=smooth, run_time=5)
        self.wait(0.5)

        self.play(
            FadeOut(moving_dot),
            FadeOut(prob_label),
            FadeOut(curve),
            FadeOut(VGroup(*true_points, *false_points)),
            run_time=1.0
        )
        self.wait(0.5)


if __name__ == "__main__":
    import os
    os.system("manim -pql logistic_regression.py LogisticRegressionScene")
