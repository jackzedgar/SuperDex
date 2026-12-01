"""Stage 4 evaluation protocol, the nominal-xi rollout (plan, 评估协议: "另单独报告 1 次名义 ξ"): s4_eval.py's deterministic
rollout from the reference's first frame, with every physical parameter at its nominal value (a1_batched_env.draw_context
with enabled=False: friction 0.8 / 0.6, object mass x1, no COM / inertia / actuator-gain / joint-offset perturbation,
command delays wrist 1 / finger 0 controls) and the registered perception channel. --rollouts per trajectory (plan: 1).
Writes OUT_JSON in s4_eval.py's format (summary + records) with summary.xi = "nominal".
Usage: s4_eval_nominal.py CHECKPOINT TASKS_JSON OUT_JSON [--rollouts 1] [--chunk 40] [--goal-object] [--object-only-task]
"""
import sys

import s4_eval  # noqa: E402  (sets sys.path and the registered patches)
import a1_batched_env  # noqa: E402

_draw = a1_batched_env.draw_context


def nominal_draw(m, task, nominal, seed, hand_geom, floor_geom, object_body, enabled=True):
    return _draw(m, task, nominal, seed, hand_geom, floor_geom, object_body, enabled=False)


a1_batched_env.draw_context = nominal_draw

if __name__ == "__main__":
    if "--rollouts" not in sys.argv:
        sys.argv += ["--rollouts", "1"]
    _write = s4_eval.Path.write_text

    def tagged(self, text, *args, **kw):  # mark the output as the nominal-xi evaluation
        if str(self).endswith(".json") and text.startswith('{"summary": {'):
            text = '{"summary": {"xi": "nominal", ' + text[len('{"summary": {'):]
        return _write(self, text, *args, **kw)
    s4_eval.Path.write_text = tagged
    s4_eval.main()
