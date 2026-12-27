/* Native C passive-force callback for Afterimage hidden-effect language + random smooth fields.
 *
 * Hooks directly into mujoco.dll's exported `mjcb_passive` and `mj_applyFT` so multithreaded
 * `mujoco.rollout.Rollout(nthread=N)` evaluates arbitrary 0..4 compositional terms + random
 * Fourier force fields at 100% native C speed with ZERO Python GIL overhead and exact double-
 * precision parity with `hidden/effects.py`.
 *
 * Thread safety: the hash table is populated BEFORE `rollout()` and strictly read-only DURING
 * `rollout()`. No locks or heap allocations occur inside `afterimage_passive_cb`.
 */
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#define __declspec(x) __attribute__((visibility("default")))
#endif
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "mujoco/mujoco.h"

#define MAX_TERMS 4
#define MAX_RFF 8
#define MAX_RFF_DOFS 16
#define TABLE_CAP 4096
#define TABLE_MASK (TABLE_CAP - 1)

/* Enumerations matching hidden/effects.py */
#define WHERE_JOINT  0
#define WHERE_BODY   1
#define WHERE_PAIR   2
#define WHERE_REGION 3

#define WHEN_ALWAYS  0
#define WHEN_POS     1
#define WHEN_SPEED   2
#define WHEN_TIME    3
#define WHEN_CONTACT 4

#define WHAT_PULL    0
#define WHAT_RESIST  1
#define WHAT_PUSH    2
#define WHAT_TWIST   3
#define WHAT_FIELD   4

typedef struct {
    int32_t where_id;
    int32_t when_id;
    int32_t what_id;
    int32_t idx;
    int32_t idx2;
    int32_t axis;
    int32_t qa;
    int32_t da;
    double side;
    double threshold;
    double strength;
    double width;
    double extra;
} CTerm;

typedef struct {
    int32_t n_terms;
    int32_t n_rff_dofs;
    int32_t n_rff_feat;
    int32_t _pad;
    CTerm terms[MAX_TERMS];
    int32_t rff_dofs[MAX_RFF_DOFS];
    int32_t rff_qaddrs[MAX_RFF_DOFS];
    double rff_amp[MAX_RFF_DOFS * MAX_RFF];
    double rff_wq[MAX_RFF_DOFS * MAX_RFF];
    double rff_wv[MAX_RFF_DOFS * MAX_RFF];
    double rff_wt[MAX_RFF_DOFS * MAX_RFF];
    double rff_phase[MAX_RFF_DOFS * MAX_RFF];
} CEffectSet;

typedef struct {
    uintptr_t key;   /* (uintptr_t)mjModel* or 0 if empty */
    CEffectSet fx;
} TableSlot;

static TableSlot g_table[TABLE_CAP];
static int g_has_default = 0;
static CEffectSet g_default_fx;

typedef void (*applyft_fn)(const mjModel*, mjData*, const mjtNum[3], const mjtNum[3],
                           const mjtNum[3], int, mjtNum*);
static mjfGeneric* g_p_mjcb_passive = NULL;
static applyft_fn g_applyFT = NULL;

static int resolve_mujoco_symbols(void) {
    if (g_p_mjcb_passive && g_applyFT) return 1;
#ifndef _WIN32
    /* Linked against the libmujoco that Python already loaded. */
    g_p_mjcb_passive = &mjcb_passive;
    g_applyFT = mj_applyFT;
    return 1;
#else
    HMODULE h = GetModuleHandleA("mujoco.dll");
    if (!h) return 0;
    g_p_mjcb_passive = (mjfGeneric*)GetProcAddress(h, "mjcb_passive");
    g_applyFT = (applyft_fn)GetProcAddress(h, "mj_applyFT");
    return (g_p_mjcb_passive != NULL && g_applyFT != NULL) ? 1 : 0;
#endif
}

static inline uint32_t hash_ptr(uintptr_t p) {
    uint64_t x = (uint64_t)p;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return (uint32_t)(x & TABLE_MASK);
}

static inline int body_in_contact(const mjModel* m, const mjData* d, int body_id) {
    int ncon = d->ncon;
    for (int i = 0; i < ncon; ++i) {
        if (d->contact[i].dist <= 0.0) {
            int g1 = d->contact[i].geom1;
            int g2 = d->contact[i].geom2;
            if (m->geom_bodyid[g1] == body_id || m->geom_bodyid[g2] == body_id) {
                return 1;
            }
        }
    }
    return 0;
}

static inline void body_world_linvel(const mjModel* m, const mjData* d, int b, double out[3]) {
    const double* cv = d->cvel + 6 * b;
    double wx = cv[0], wy = cv[1], wz = cv[2];
    double vx = cv[3], vy = cv[4], vz = cv[5];
    int root = m->body_rootid[b];
    const double* xp = d->xipos + 3 * b;
    const double* sc = d->subtree_com + 3 * root;
    double rx = xp[0] - sc[0], ry = xp[1] - sc[1], rz = xp[2] - sc[2];
    out[0] = vx + (wy * rz - wz * ry);
    out[1] = vy + (wz * rx - wx * rz);
    out[2] = vz + (wx * ry - wy * rx);
}

static void eval_effect(const CEffectSet* fx, const mjModel* m, mjData* d) {
    for (int ti = 0; ti < fx->n_terms; ++ti) {
        const CTerm* t = &fx->terms[ti];
        double side = t->side;
        double thresh = t->threshold;
        double F = t->strength;
        double w = t->width;

        if (t->where_id == WHERE_JOINT) {
            int qa = (t->qa >= 0) ? t->qa : m->jnt_qposadr[t->idx];
            int da = (t->da >= 0) ? t->da : m->jnt_dofadr[t->idx];
            double q = d->qpos[qa];
            double v = d->qvel[da];
            int active = 0;
            if (t->when_id == WHEN_ALWAYS) active = 1;
            else if (t->when_id == WHEN_POS) active = (side * (q - thresh) > 0.0);
            else if (t->when_id == WHEN_SPEED) active = (fabs(v) > thresh);
            else if (t->when_id == WHEN_TIME) active = (d->time > thresh);
            else if (t->when_id == WHEN_CONTACT) active = body_in_contact(m, d, m->jnt_bodyid[t->idx]);
            if (!active) continue;

            double tau = 0.0;
            if (t->what_id == WHAT_PULL) {
                tau = -F * (q - thresh) / w;
            } else if (t->what_id == WHAT_RESIST) {
                if (t->when_id == WHEN_SPEED) {
                    double sgn = (v >= 0.0) ? 1.0 : -1.0;
                    tau = -F * (v - sgn * thresh) / w;
                } else {
                    tau = -F * v / w;
                }
            } else if (t->what_id == WHAT_PUSH) {
                tau = -side * F;
            } else if (t->what_id == WHAT_TWIST) {
                tau = side * F;
            } else if (t->what_id == WHAT_FIELD) {
                tau = F * sin(q / w + t->extra);
            }
            d->qfrc_passive[da] += tau;
        } else if (t->where_id == WHERE_BODY || t->where_id == WHERE_REGION) {
            int b = t->idx;
            int ax = t->axis;
            const double* pb = d->xipos + 3 * b;
            double vb[3];
            body_world_linvel(m, d, b, vb);
            double val_p = pb[ax];
            double spd = sqrt(vb[0] * vb[0] + vb[1] * vb[1] + vb[2] * vb[2]);
            int active = 0;
            if (t->when_id == WHEN_ALWAYS) active = 1;
            else if (t->when_id == WHEN_POS) active = (side * (val_p - thresh) > 0.0);
            else if (t->when_id == WHEN_SPEED) active = (spd > thresh);
            else if (t->when_id == WHEN_TIME) active = (d->time > thresh);
            else if (t->when_id == WHEN_CONTACT) active = body_in_contact(m, d, b);
            if (!active) continue;

            double force[3] = {0.0, 0.0, 0.0};
            double torque[3] = {0.0, 0.0, 0.0};
            if (t->what_id == WHAT_PULL) {
                force[ax] = -F * (val_p - thresh) / w;
            } else if (t->what_id == WHAT_RESIST) {
                if (t->when_id == WHEN_SPEED) {
                    if (spd > 1e-12) {
                        double c = -F * ((spd - thresh) / w) / spd;
                        force[0] = c * vb[0]; force[1] = c * vb[1]; force[2] = c * vb[2];
                    }
                } else {
                    double c = -F / w;
                    force[0] = c * vb[0]; force[1] = c * vb[1]; force[2] = c * vb[2];
                }
            } else if (t->what_id == WHAT_PUSH) {
                force[ax] = -side * F;
            } else if (t->what_id == WHAT_TWIST) {
                torque[ax] = side * F;
            } else if (t->what_id == WHAT_FIELD) {
                force[ax] = F * sin(val_p / w + t->extra);
            }
            g_applyFT(m, d, force, torque, pb, b, d->qfrc_passive);
        } else if (t->where_id == WHERE_PAIR) {
            int ba = t->idx, bb = t->idx2;
            const double* pa = d->xipos + 3 * ba;
            const double* pb = d->xipos + 3 * bb;
            double dx = pa[0] - pb[0], dy = pa[1] - pb[1], dz = pa[2] - pb[2];
            double dist = sqrt(dx * dx + dy * dy + dz * dz);
            if (dist < 1e-9) continue;
            double ux = dx / dist, uy = dy / dist, uz = dz / dist;
            double va[3], vb[3];
            body_world_linvel(m, d, ba, va);
            body_world_linvel(m, d, bb, vb);
            double vrel = (va[0] - vb[0]) * ux + (va[1] - vb[1]) * uy + (va[2] - vb[2]) * uz;
            int active = 0;
            if (t->when_id == WHEN_ALWAYS) active = 1;
            else if (t->when_id == WHEN_POS) active = (side * (dist - thresh) > 0.0);
            else if (t->when_id == WHEN_SPEED) active = (fabs(vrel) > thresh);
            else if (t->when_id == WHEN_TIME) active = (d->time > thresh);
            else if (t->when_id == WHEN_CONTACT) active = (body_in_contact(m, d, ba) || body_in_contact(m, d, bb));
            if (!active) continue;

            if (t->what_id == WHAT_TWIST) {
                double z3[3] = {0.0, 0.0, 0.0};
                double tq[3] = {0.0, 0.0, 0.0};
                double ntq[3] = {0.0, 0.0, 0.0};
                tq[t->axis] = side * F;
                ntq[t->axis] = -side * F;
                g_applyFT(m, d, z3, tq, pa, ba, d->qfrc_passive);
                g_applyFT(m, d, z3, ntq, pb, bb, d->qfrc_passive);
                continue;
            }
            double mag = 0.0;
            if (t->what_id == WHAT_PULL) {
                mag = -F * (dist - thresh) / w;
            } else if (t->what_id == WHAT_RESIST) {
                if (t->when_id == WHEN_SPEED) {
                    double sgn = (vrel >= 0.0) ? 1.0 : -1.0;
                    mag = -F * (vrel - sgn * thresh) / w;
                } else {
                    mag = -F * vrel / w;
                }
            } else if (t->what_id == WHAT_PUSH) {
                mag = side * F;
            } else if (t->what_id == WHAT_FIELD) {
                mag = F * sin(dist / w + t->extra);
            }
            double fv[3] = {mag * ux, mag * uy, mag * uz};
            double nfv[3] = {-fv[0], -fv[1], -fv[2]};
            double z3[3] = {0.0, 0.0, 0.0};
            g_applyFT(m, d, fv, z3, pa, ba, d->qfrc_passive);
            g_applyFT(m, d, nfv, z3, pb, bb, d->qfrc_passive);
        }
    }

    /* Random Smooth Fourier Field */
    if (fx->n_rff_dofs > 0 && fx->n_rff_feat > 0) {
        double tm = d->time;
        int nd = fx->n_rff_dofs;
        int kf = fx->n_rff_feat;
        for (int i = 0; i < nd; ++i) {
            int da = fx->rff_dofs[i];
            int qa = fx->rff_qaddrs[i];
            double q = (qa >= 0) ? d->qpos[qa] : 0.0;
            double v = d->qvel[da];
            double acc = 0.0;
            int base = i * MAX_RFF;
            for (int f = 0; f < kf; ++f) {
                int idx = base + f;
                acc += fx->rff_amp[idx] * sin(fx->rff_wq[idx] * q + fx->rff_wv[idx] * v + fx->rff_wt[idx] * tm + fx->rff_phase[idx]);
            }
            d->qfrc_passive[da] += acc;
        }
    }
}

static void afterimage_passive_cb(const mjModel* m, mjData* d) {
    uintptr_t k = (uintptr_t)m;
    uint32_t pos = hash_ptr(k);
    for (uint32_t probe = 0; probe < 32; ++probe) {
        uint32_t idx = (pos + probe) & TABLE_MASK;
        uintptr_t cur = g_table[idx].key;
        if (cur == k) {
            eval_effect(&g_table[idx].fx, m, d);
            return;
        }
        if (cur == 0) break;
    }
    if (g_has_default) {
        eval_effect(&g_default_fx, m, d);
    }
}

__declspec(dllexport) void clear_effects(void) {
    memset(g_table, 0, sizeof(g_table));
    g_has_default = 0;
}

__declspec(dllexport) int register_effect(uint64_t model_ptr, const CEffectSet* fx) {
    uintptr_t k = (uintptr_t)model_ptr;
    uint32_t pos = hash_ptr(k);
    for (uint32_t probe = 0; probe < 32; ++probe) {
        uint32_t idx = (pos + probe) & TABLE_MASK;
        if (g_table[idx].key == 0 || g_table[idx].key == k) {
            g_table[idx].key = k;
            g_table[idx].fx = *fx;
            return 1;
        }
    }
    return 0;
}

__declspec(dllexport) void set_default_effect(const CEffectSet* fx) {
    if (fx) {
        g_default_fx = *fx;
        g_has_default = 1;
    } else {
        g_has_default = 0;
    }
}

__declspec(dllexport) int install_passive_cb(void) {
    if (!resolve_mujoco_symbols()) return 0;
    *g_p_mjcb_passive = afterimage_passive_cb;
    return 1;
}

__declspec(dllexport) void uninstall_passive_cb(void) {
    if (g_p_mjcb_passive) {
        *g_p_mjcb_passive = NULL;
    }
}
