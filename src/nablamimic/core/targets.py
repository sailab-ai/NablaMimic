"""PODS-style action targets: a_t + eta dJ/da_t from each window's action gradients (clipped per sample to the batch
median), eta set by a target RMS step in task action units, and M regression minibatch steps over the last K windows."""

import jax
import jax.numpy as jnp
import optax

from .schedules import cosine_fraction


def init_buffer(cfg, horizon, n, hist_dim, goal_dim, nu, opt_state, it0=0):
    """Ring buffer of the last cfg.windows windows' (history, goal, target, weight), the regression optimizer state
    and the update counter of the step schedule."""
    k = cfg.windows
    buf = dict(hist=jnp.zeros((k, horizon, n, hist_dim), jnp.bfloat16),
               goal=jnp.zeros((k, horizon, n, goal_dim), jnp.bfloat16),
               tgt=jnp.zeros((k, horizon, n, nu)), w=jnp.zeros((k, horizon, n)),
               count=jnp.int32(0), it=jnp.int32(it0), opt=opt_state)
    return buf


def make_update(cfg, horizon, n, cot_clip, decay_steps, action_scale, actor_apply, opt, decay_start=0):
    """update(actor, buf, grad_a, outs, key) -> (actor, buf, mean regression loss, stats). grad_a: dJ/da_t of the
    window (H, n, nu), as the gradient of -J (so the ascent direction is -grad_a)."""
    kappa = cot_clip if cfg.clip < 0 else cfg.clip
    bound = cfg.action_bound

    def update(actor, buf, grad_a, outs, key):
        delta = cfg.step_rms
        if cfg.step_floor < 1.0 and decay_steps > 0:
            delta = delta * cosine_fraction(buf["it"], decay_steps, cfg.step_floor, decay_start)
        g = -grad_a
        nonfin = jnp.any(~jnp.isfinite(g), -1)
        g = jnp.where(jnp.isfinite(g), g, 0.0)
        nrm = jnp.sqrt(jnp.sum(g ** 2, -1))
        live = nrm > 0
        sc = jnp.ones_like(nrm)
        if kappa > 0:
            thr = kappa * jnp.nanmedian(jnp.where(live, nrm, jnp.nan))
            thr = jnp.where(jnp.isfinite(thr), thr, jnp.inf)
            sc = jnp.minimum(1.0, thr / (nrm + 1e-30))
            g = g * sc[..., None]
        cl = live & (sc < 1.0)
        nlive = jnp.maximum(jnp.sum(live), 1)
        med_raw = jnp.nanmedian(jnp.where(live, nrm, jnp.nan))
        # [share of live rows clipped, mean shrink over live rows, share above 100 x the median, rows zeroed]
        stats = jnp.stack([jnp.sum(cl) / nlive, jnp.sum(jnp.where(live, 1.0 - sc, 0.0)) / nlive,
                           jnp.sum(live & (nrm > 100.0 * med_raw)) / nlive, jnp.sum(nonfin).astype(g.dtype)])
        s2 = action_scale ** 2
        ss = jnp.sum(jnp.where(live[..., None], g ** 2 * s2, 0.0))
        cnt = jnp.maximum(jnp.sum(live), 1).astype(g.dtype) * g.shape[-1]
        eta = delta / jnp.sqrt(ss / cnt + 1e-30)
        a_pi = outs["a_pi"]
        w_rows = live
        if bound > 0:  # step from the applied action; targets inside the range; saturated rows regress to it
            tgt = jnp.clip(jnp.clip(a_pi, -bound, bound) + eta * g, -bound, bound)
            w_rows = live | jnp.any(jnp.abs(a_pi) > bound, -1)
        else:
            tgt = a_pi + eta * g
        j = buf["count"] % cfg.windows
        buf = {**buf, "hist": buf["hist"].at[j].set(outs["hist"]), "goal": buf["goal"].at[j].set(outs["goal"]),
               "tgt": buf["tgt"].at[j].set(tgt), "w": buf["w"].at[j].set(w_rows.astype(g.dtype)),
               "count": buf["count"] + 1, "it": buf["it"] + 1}
        nfill = jnp.minimum(buf["count"], cfg.windows)

        def reg(carry, kk):
            p, st = carry
            ka, kb, kc = jax.random.split(kk, 3)
            si = jax.random.randint(ka, (cfg.batch,), 0, nfill)
            ti = jax.random.randint(kb, (cfg.batch,), 0, horizon)
            ei = jax.random.randint(kc, (cfg.batch,), 0, n)
            hb, gb = buf["hist"][si, ti, ei].astype(jnp.float32), buf["goal"][si, ti, ei].astype(jnp.float32)
            yb, wb = buf["tgt"][si, ti, ei], buf["w"][si, ti, ei]

            def lf(q):
                out = actor_apply(q, hb, gb)
                err = (out - yb) * action_scale
                return jnp.sum(wb * jnp.mean(err ** 2, -1)) / jnp.maximum(jnp.sum(wb), 1.0)

            lb, gr = jax.value_and_grad(lf)(p)
            u, st = opt.update(gr, st, p)
            return (optax.apply_updates(p, u), st), lb

        (actor, st), ls = jax.lax.scan(reg, (actor, buf["opt"]), jax.random.split(key, cfg.steps))
        return actor, {**buf, "opt": st}, jnp.mean(ls), stats

    return update
