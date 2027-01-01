// State estimator for any floating-base humanoid: pose, velocity, command delay and calibration from joint encoders,
// one IMU on the floating base and the targets sent so far. The model and mjData are private to this episode.
#include <mujoco/mujoco.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "robot.h"

#define FOR(i, n) for (int i = 0; i < (n); i++)
#define REVERSE(i, n) for (int i = (n); i--;)
#define DT .005
#ifndef FILTER_ITER
#define FILTER_ITER 10 // with 5 the contacts have not settled, and the error goes into the estimates of drives and friction
#endif
#define SQUARE(x) ((x) * (x))
#define SAVED_STATE (mjSTATE_QPOS | mjSTATE_QVEL | mjSTATE_WARMSTART)

#define ACC_XY 1.268e-06
#define ACC_Z 1.441e-06
#define Q_LIN 0.0005463
#define Q_ANG 0.00235
#define Q_LEG 0.01142
#define Q_ARM 0.007857
#define Q_JUMP 0.2365
#define MIS_LIN 0.4572
#define MIS_ANG 2.756
#define MIS_JNT 7.628
#define R_TILT 1.628e-05
#define R_ROT 0.0006391
#define R_POS 0.0001491
#define R_GYRO 0.01498
#define R_RATE 0.1874
#define IMP_Z 2.533
#define IMP_XY 2.301
#define Q_MU 3.013e-06
#define SHOCK_AT .06
#define SHOCK .13
#define TILT_RATE 0.02844
#define DRIFT_RATE 0.08982
#define Q_GRAIN 1e-09
#define GRAIN_STD 0.02956
#ifndef ODOM_WHITE
#define ODOM_WHITE 9.372e-07
#endif
#ifndef ODOM_STEP
#define ODOM_STEP 0.008859
#endif
#ifndef ODOM_KEEP
#define ODOM_KEEP 0.2776
#endif
#ifndef ODOM_WALK
#define ODOM_WALK 2.59e-07
#endif
#define LOAD_STD .5
#define LOAD_FIRST .2
#ifndef DRAGS
#define DRAGS 29
#endif
#ifndef STIFFS
#define STIFFS 29
#endif
#define STIFF_STD .087
#ifndef WEARS
#define WEARS 15
#endif
#define WEAR_STD .087
#define DRAG_FIRST .1
#define DRAG_SHARED .4
#define DRAG_OWN .3
#define Q_DRAG 1e-6
#define DRAG_SOFT .1
#define Q_LOAD 1e-5
#ifndef START_BOX
#define START_BOX .05
#endif
#ifndef START_STD
#define START_STD .022
#endif
#define AGE_NOISE 0.0006871
#ifndef COM_X
#define COM_X 0.008644
#endif
#ifndef COM_Y
#define COM_Y 0.0116
#endif
#ifndef COM_Z
#define COM_Z 0.006966
#endif
#ifndef START_PUSH
#define START_PUSH 0.08766
#endif
#define PUSH_DRIFT 0.01382
#ifndef PLACE_RATE
#define PLACE_RATE 0.1
#endif
#ifndef START_SPEED
#define START_SPEED 0.2643
#endif
#define TRACK_DRIFT 0.00933
#define TRACK_TILT 0.2046
#define TURN_VAR 8.237e-07
#define AGE_DOUBT 0.04314
#define LEVEL_STD 0.003114
#define MOUNT_STD 0.001439
#define TRUST_HEIGHT 1.292
#define TRUST_SPEED 2.064
#define V0_XY 0.17
#define T0 .028
#define Z0 .006
#define V0_Z 0.075
#define MU_FROM 10
#define MU_VAR .0961

// One contiguous row of 10 + 2 NJ doubles from the Python wrapper.
typedef double Vec3[3];
typedef struct {
    Vec3 gyro, accel;
    double quat[4], position[NJ], rate[NJ];
} Sample;

// Tangent-state covariance. The V position errors use three rotation coordinates.
// OUTPUTS counts the V rates and three IMU velocities predicted together.
enum {
    NV = V, // velocity block, following V pose coordinates
    NQ = V + 1,
    OUTPUTS = V + 3,
    COM = 2 * V,          // torso center-of-mass displacement in body coordinates
    FRICTION = 2 * V + 3, // log of the foot coefficient relative to 0.6
    BIAS = 2 * V + 4,
    MODES = 6,
    IMU = BIAS + MODES, // three auxiliary site velocities
    GRAIN = IMU + 3,    // offset of the accelerometer, in its own frame
    LOAD = GRAIN + 3,     // kg in each palm beyond the model
    LEVEL = LOAD + 2,    // constant error of the odometry's orientation: about the body's x and y, and about the vertical
    MOUNT = LEVEL + 3,   // tilt of the IMU on the body
    DRAG = MOUNT + 2,    // dry friction of the driven joints, Nm
    WEAR = DRAG + DRAGS, // share by which the damping of these drives differs
    STIFF = WEAR + WEARS, // share by which the stiffness of these drives differs
    SIZE = (STIFF + STIFFS + 15) / 16 * 16
};

typedef float Row[SIZE];
#define VELOCITY_VARIANCE(i) P[NV + i][NV + i]
// One hypothesis about the odometry: how old its readings are (in half calls), and how many calls ago it was corrected.
enum { AGES = 7, SINCE = 6 };
typedef struct {
    double weight, mean[3][4], cov[4][4]; // for x, y, z: offset of the reading from the accelerometer's track, error of its velocity and of its
                                          // acceleration, held error
} Guess;
typedef struct {
    Row P[SIZE];
    double loss[11];        // relative cumulative costs for delays 0 through 10 ticks
    double com[3], bias[MODES + 1]; // bias[0] is always zero
    double half_yaw, drift, last_quat[4], log_friction;
    int lag, issued_at[8], jitter;
    double first_rate[NJ];
    int age;
    double grain[3], load[2], hand[2][4]; // hand: mass and mass centre of the empty hands
    int calls, shoved;
    double rough; // mean square of what the odometry's orientation shows beyond the filter's, rad^2
    double level[3], mount[2], doubt; // doubt: standard deviation of the age in calls
    double past[5][7]; // estimated position and orientation at the last calls, newest last
    double odom[7];    // the last reading
    double speed[3], track[5][3]; // velocity and, at the last calls, position from the accelerometer alone
    Guess guess[AGES][SINCE];
    double origin[2]; // constant error of the odometry, as far as the start shows it
    double drag[DRAGS + 1], wear[WEARS + 1], damping[WEARS + 1], stiff[STIFFS + 1], spring[STIFFS + 1];
} Filter;

// The states of the drives come last. They are constants, known after some seconds; then the filter goes on without most of them.
#ifndef DRIVES_UNTIL
#define DRIVES_UNTIL 400
#endif
enum { NARROW = (DRAG + 15) / 16 * 16 };
static int wide = SIZE;
// Covariance and corrections are floats. MuJoCo state and dynamics are doubles.
static inline void add_row(int width, float *restrict dest, float *src, float scale) {
    FOR (i, width)
        dest[i] += scale * src[i];
}

// Apply the factored inverse effective inertia to every right-hand side.
// Only the first NV rows need solving. The three IMU rows pass through.
static void solve(double factor[NV][NV], int width, int stride, float rhs[restrict][stride]) {
    REVERSE (i, NV) {
        FOR (j, i) {
            if (factor[i][j])
                add_row(width, rhs[j], rhs[i], factor[i][j]);
        }
        FOR (k, width)
            rhs[i][k] *= (float)factor[i][i];
    }
    FOR (i, NV) {
        FOR (j, i) {
            if (factor[i][j])
                add_row(width, rhs[i], rhs[j], factor[i][j]);
        }
    }
}

// Hip and ankle errors share two modes per side. Each knee has its own.
#define mode(j) (R->bias[j])

static void up(Row *P, float *delta, float *row, float residual, float variance) {
    Row projected = {0};
    FOR (j, wide)
        if (row[j]) {
            add_row(wide, projected, P[j], row[j]);
            residual -= delta[j] * row[j];
        }
    FOR (j, wide)
        variance += projected[j] * row[j];
    float precision = 1 / fmaxf(1e-10f, variance);
    add_row(wide, delta, projected, residual * precision);
    FOR (j, wide)
        add_row(wide, P[j], projected, -projected[j] * precision);
}

// Direct readings select one coordinate each. Defer covariance writes for
// four readings (fewer at the end), correcting the next column with all earlier innovations.
__attribute__((optimize("no-associative-math"))) static void observe(Row *restrict P, float *delta, int index, float z, float variance,
                    Row *restrict projections, int rank, int flush) {
    Row *gain = projections + 4;
    float *u = projections[rank];
    FOR (j, wide)
        u[j] = j < index ? P[j][index] : P[index][j];
    FOR (k, rank) {
        FOR (j, index)
            u[j] -= projections[k][index] * gain[k][j];
        for (int j = index; j < wide; j++)
            u[j] -= gain[k][index] * projections[k][j];
    }
    float precision = 1 / fmaxf(1e-10f, variance + u[index]);
    float residual = z - delta[index], increment = residual * precision;
    add_row(wide, delta, u, increment);
    FOR (j, wide)
        gain[rank][j] = precision * u[j];
    if (flush)
        FOR (j, wide)
            for (int t = j & ~7; t < wide; t++) {
                float x = P[j][t];
                FOR (k, rank + 1)
                    x -= gain[k][j] * projections[k][t];
                P[j][t] = x;
            }
}

static void lim(mjModel *model, Body R, double *velocity) {
    FOR (i, NJ) {
        double *range = model->actuator_forcerange + 2 * i, effort = R->effort[i], speed = velocity[i + 6];
        *range = -effort;
        range[1] = effort;
        double share = fmax(0, fmin(1, R->taper[i] * (1 - fabs(speed) / R->speed[i])));
        if (R->brake_limited)
            *range *= share, range[1] *= share;
        else
            range[speed > 0] *= share;
    }
}

static void align_yaw(double *out, double angle, const double *measured) {
    mju_mulQuat(out, (double[4]){cos(angle), 0, 0, sin(angle)}, measured);
}

static void imu_velocity(const double *qvel, const double *orientation, const double *arm, double *world, Row *jac, double *accel) {
    Vec3 local;
    mju_cross(local, qvel + 3, arm);
    if (accel)
        mju_addToScl3(local, accel, DT);
    mju_rotVecQuat(world, local, orientation);
    mju_addTo3(world, qvel);
    if (accel)
        world[2] -= DT * 9.81;
    if (jac) {
        FOR (i, 3) {
            Vec3 axis = {0}, cross, derivative;
            axis[i] = jac[i][NV + i] = 1;
            FOR (j, 2) {
                mju_cross(cross, axis, j ? arm : local);
                mju_rotVecQuat(derivative, cross, orientation);
                FOR (k, 3)
                    jac[k][NV * j + i + 3] = derivative[k];
            }
        }
    }
}

// Each row spans 5 ms. end_tick is exclusive, and targets contains all issued commands
// in encoder coordinates.
_Static_assert(sizeof(Sample) == (10 + 2 * NJ) * sizeof(double), "sensor layout");
// The global delta, turned back into the measured pelvis (x, y, z, quaternion). Its error is a constant that nothing reveals, 1 mm of white
// noise, and the error of the present correction: held for about 100 ms, heavy-tailed, 30 % of it left in the next one. Its height is off by up
// to 10 cm. Its orientation has constant offsets only.
#ifndef ODOM_YAW
#define ODOM_YAW 0.07209
#endif
// Turn about the vertical from orientation a to b. The yaw angle itself is singular on all fours, where the pelvis pitches by 90 degrees.
static double turned(const double *a, const double *b) {
    double inverse[4], d[4];
    mju_negQuat(inverse, a);
    mju_mulQuat(d, b, inverse);
    return 2 * atan2(d[0] < 0 ? -d[3] : d[3], fabs(d[0]));
}
static void remember(Filter *filter, const double *qpos) {
    memmove(filter->past, filter->past[1], 4 * sizeof *filter->past);
    mju_copy(filter->past[4], qpos, 7);
}
static void mix(Guess *to, const Guess *from) { // moment matching
    double sum = to->weight + from->weight, share = from->weight / fmax(sum, 1e-300), mean[3][4];
    if (from->weight <= 0) return;
    FOR (k, 3) FOR (i, 4) mean[k][i] = from->mean[k][i] - to->mean[k][i];
    FOR (i, 4) FOR (j, 4) {
        double spread = 0;
        FOR (k, 3) spread += mean[k][i] * mean[k][j] / 3;
        to->cov[i][j] += share * (from->cov[i][j] - to->cov[i][j]) + share * (1 - share) * spread;
    }
    FOR (k, 3) FOR (i, 4) to->mean[k][i] += share * mean[k][i];
    to->weight = sum;
}
// Every combination of age and time since the last correction, before any reading.
static void suppose(Filter *filter) {
    memset(filter->guess, 0, sizeof filter->guess);
    FOR (age, AGES) FOR (since, SINCE) {
        Guess *g = &filter->guess[age][since];
        g->weight = exp(-.5 * SQUARE(.5 * age - 1.2));
        FOR (i, 4) g->cov[i][i] = SQUARE(i == 1 ? START_SPEED : i == 2 ? START_PUSH : ODOM_STEP);
        g->cov[0][3] = g->cov[3][0] = -SQUARE(ODOM_STEP);
        g->cov[0][0] += 1e-6;
    }
}
// Finite-math flags remove isnan, so look at the exponent.
static int sound(double x) {
    uint64_t bits;
    memcpy(&bits, &x, 8);
    return (bits >> 52 & 2047) != 2047;
}
// The odometry against the accelerometer's own track. Between two corrections the readings follow the true path to a millimetre, so they
// show the velocity at once, if one knows when they jumped and how old they are. Every combination of both is a small Kalman filter.
// Returns the age; `best` is the mixture of all.
static double odometer(Filter *filter, const double *odom, double wander, Guess *best) {
    static const double hazard[SINCE] = {.01, .01, .02, .2, .9, .95}, size[3] = {.6, 2, 7}, part[3] = {.79, .2, .01};
    double turn[3], own[4][3], old = 0, sum = 0;
    mju_subQuat(turn, odom + 3, filter->odom + 3);
    FOR (i, 4) mju_subQuat(own[i], filter->past[4 - i] + 3, filter->past[3 - i] + 3);
    Guess next[AGES][SINCE];
    memset(next, 0, sizeof next);
    filter->calls++;
    FOR (age, AGES) {
        double *a = own[age / 2], *b = own[(age + 1) / 2], e = 0, off[3];
        FOR (k, 3) e += SQUARE(turn[k] - .5 * (a[k] + b[k]));
        double prior = pow(1 + e / SQUARE(AGE_NOISE), -.5), dt = .02 * mju_clip(filter->calls - .5 * age, 0, 1);
        FOR (k, 3) off[k] = odom[k] - .5 * (filter->track[4 - age / 2][k] + filter->track[4 - (age + 1) / 2][k]);
        FOR (since, SINCE) {
            Guess *g = &filter->guess[age][since];
            FOR (jump, 4) {
                Guess n = *g;
                double (*c)[4] = n.cov, chance = jump ? hazard[since] * part[jump - 1] : 1 - hazard[since];
                // offset += dt * velocity error
                FOR (k, 3) n.mean[k][0] += dt * n.mean[k][1], n.mean[k][1] += .02 * n.mean[k][2];
                FOR (i, 4) c[0][i] += dt * c[1][i], c[1][i] += .02 * c[2][i];
                FOR (i, 4) c[i][0] += dt * c[i][1], c[i][1] += .02 * c[i][2];
                c[0][0] += ODOM_WALK, c[1][1] += wander, c[2][2] += SQUARE(PUSH_DRIFT);
                if (jump) {
                    FOR (k, 3) n.mean[k][3] *= ODOM_KEEP;
                    FOR (i, 4) c[3][i] *= ODOM_KEEP;
                    FOR (i, 4) c[i][3] *= ODOM_KEEP;
                    c[3][3] += SQUARE(ODOM_STEP * size[jump - 1]);
                }
                double gain[4], var = c[0][0] + 2 * c[0][3] + c[3][3] + ODOM_WHITE, cost = 0;
                var = fmax(var, .5 * ODOM_WHITE);
                FOR (i, 4) gain[i] = (c[i][0] + c[i][3]) / var;
                FOR (k, 3) {
                    double r = off[k] - n.mean[k][0] - n.mean[k][3];
                    cost += r * r / var;
                    FOR (i, 4) n.mean[k][i] += gain[i] * r;
                }
                FOR (i, 4) FOR (j, 4) c[i][j] -= gain[i] * gain[j] * var;
                n.weight *= chance * prior * exp(-.5 * fmin(cost, 200)) / (var * sqrt(var)) * 1e-9;
                mix(&next[age][jump ? 0 : since < SINCE - 1 ? since + 1 : since], &n);
            }
        }
    }
    FOR (age, AGES) FOR (since, SINCE) sum += next[age][since].weight;
    int ok = sound(sum) && sum > 1e-200;
    FOR (age, AGES) FOR (since, SINCE) FOR (i, 4) ok &= sound(next[age][since].cov[i][i]) && sound(next[age][since].mean[0][i] + next[age][since].mean[1][i]);
    if (!ok) { // start again at the filter's present state
        suppose(filter);
        mju_copy(filter->odom, odom, 7);
        return -1;
    }
    memset(best, 0, sizeof *best);
    Guess *top = next[0];
    FOR (age, AGES) FOR (since, SINCE) if (next[age][since].weight > top->weight) top = &next[age][since];
    FOR (age, AGES) FOR (since, SINCE) {
        Guess *g = &next[age][since];
        g->weight /= sum;
        if (g->weight < 1e-9) *g = *top, g->weight = 1e-9; // a dead hypothesis would drift away: restart it from the best one
        old += .5 * age * g->weight;
        // where the robot is now: the track plus the offset at the reading's time and what the velocity error has added since
        Guess n = *g;
        double dt = .02 * fmin(.5 * age, filter->calls);
        FOR (k, 3) n.mean[k][0] += dt * n.mean[k][1];
        FOR (i, 4) n.cov[0][i] += dt * n.cov[1][i];
        FOR (i, 4) n.cov[i][0] += dt * n.cov[i][1];
        mix(best, &n);
    }
    double wide = 0;
    FOR (age, AGES) FOR (since, SINCE) wide += next[age][since].weight * SQUARE(.5 * age - old);
    filter->doubt = sqrt(wide);
    memcpy(filter->guess, next, sizeof next);
    mju_copy(filter->odom, odom, 7);
    return old;
}

// What the hands carry: a point mass in the palm, known only through what it does to the arms and to the balance.
static const double GRASP[2][3] = {{.0915, .003, 0}, {.0915, -.003, 0}};
static void carry(mjModel *model, Body R, Filter *filter, int b, double change) {
    int id = R->track[10 + 3 * b];
    double *empty = filter->hand[b], *at = model->body_ipos + 3 * id, was = filter->load[b];
    if (!*empty) {
        *empty = model->body_mass[id];
        mju_copy3(empty + 1, at);
    }
    double kg = filter->load[b] = mju_clip(was + change, 0, 2), all = *empty + kg, inertia = 0;
    FOR (k, 3) {
        double gap = GRASP[b][k] - empty[1 + k];
        inertia += gap * gap * *empty * (kg / all - was / (*empty + was));
        at[k] = (*empty * empty[1 + k] + kg * GRASP[b][k]) / all;
    }
    FOR (k, 3) model->body_inertia[3 * id + k] += .8 * inertia;
    model->body_mass[id] = all;
    for (int i = id; i; i = model->body_parentid[i]) model->body_subtreemass[i] += kg - was;
}
// Dry friction of the joints. The joints without a state get the mean of the others.
static void bear(mjModel *model, Body R, Filter *filter, const float *change) {
    double sum = 0;
    FOR (i, STIFFS) {
        int j = 10 * R->motor[i];
        filter->stiff[i] = mju_clip(filter->stiff[i] + change[DRAGS + WEARS + i], -.25, .25);
        model->actuator_gainprm[j] = filter->spring[i] * (1 + filter->stiff[i]);
        model->actuator_biasprm[j + 1] = -model->actuator_gainprm[j];
        model->actuator_biasprm[j] = -filter->bias[mode(R->motor[i])] * model->actuator_gainprm[j];
    }
    FOR (i, WEARS) {
        filter->wear[i] = mju_clip(filter->wear[i] + change[DRAGS + i], -.25, .25);
        model->actuator_biasprm[10 * R->motor[i] + 2] = filter->damping[i] * (1 + filter->wear[i]);
    }
    FOR (i, DRAGS) {
        double x = filter->drag[i] = mju_clip(filter->drag[i] + change[i], 0, 2.5);
        model->dof_frictionloss[6 + R->motor[i]] = x, sum += x;
    }
    if (DRAGS) FOR (j, NJ) if (R->column[j] >= DRAGS) model->dof_frictionloss[6 + j] = sum / DRAGS;
}
static void settle(mjModel *model, Body R, Filter *filter, double *qpos, double *qvel, const float *delta) {
    // Inject the correction into the private state. Remove encoder bias from
    // physical angles and apply the corresponding actuator offset to future targets.
    double dx[NV];
    FOR (i, NV) {
        dx[i] = delta[i];
        qvel[i] += delta[NV + i];
    }
    FOR (i, MODES)
        filter->bias[i + 1] += delta[BIAS + i];
    FOR (i, 3) filter->grain[i] += delta[GRAIN + i], filter->level[i] += delta[LEVEL + i];
    FOR (i, 2) filter->mount[i] += delta[MOUNT + i];
    FOR (b, 2) carry(model, R, filter, b, delta[LOAD + b]);
    bear(model, R, filter, delta + DRAG);
    FOR (j, NJ) {
        if (mode(j)) {
            dx[j + 6] -= delta[FRICTION + mode(j)];
            model->actuator_biasprm[10 * j] =
                -filter->bias[mode(j)] * model->actuator_gainprm[10 * j];
        }
    }
    mj_integratePos(model, qpos, dx, 1);

    // Update the private model, limiting both friction increments and total shift.
    filter->log_friction =
        mju_clip(filter->log_friction + mju_clip(delta[FRICTION], -.07, .07), -.7, .7);
    FOR (i, model->ngeom) {
        if (model->geom_priority[i])
            model->geom_friction[3 * i] = .6 * exp(filter->log_friction);
    }
    FOR (i, 3) {
        double offset = mju_clip(filter->com[i] + delta[COM + i], -.12, .12);
        model->body_ipos[3 * R->torso + i] += offset - filter->com[i];
        filter->com[i] = offset;
    }
}
#ifndef ROUGH
#define ROUGH 3.
#endif
#ifndef ROUGH_OK
#define ROUGH_OK 6e-6
#endif
static void locate(mjModel *model, Body R, double *qpos, double *qvel, Filter *filter, const double *odom) {
    remember(filter, qpos);
    Row *P = filter->P, delta = {0};
    Guess g;
    double tilt = P[3][3] + P[4][4] + P[5][5], age = odometer(filter, odom, SQUARE(TRACK_DRIFT) + TRACK_TILT * .02 * tilt, &g), then[7], dx[NV], frame[4];
    if (age < 0) {
        mju_copy3(filter->speed, qvel);
        FOR (i, 5) mju_copy3(filter->track[i], filter->past[i]);
        return;
    }
    int whole = mju_min(3, (int)age);
    double *a = filter->past[4 - whole], *b = filter->past[whole < 3 ? 3 - whole : 1];
    FOR (k, 7) then[k] = a[k] + (age - whole) * (b[k] - a[k]);
    mju_normalize4(then + 3);
    // Without the prior of the start: that is in the filter already.
    double speed = 1 / fmax(1e-3, 1 / g.cov[1][1] - 1 / SQUARE(START_SPEED));
    FOR (k, 3) {
        Row pick = {0};
        pick[NV + k] = 1;
        up(P, delta, pick, filter->speed[k] + g.mean[k][1] * (1 + speed / SQUARE(START_SPEED)) - qvel[k], fmin(k < 2 ? TRUST_SPEED : TRUST_HEIGHT, .2 + .25 * filter->calls) * speed + 1e-5);
    }
    // The odometry's orientation has no noise, only constant offsets and its age: it shows tilt and spin far better than the IMU does.
    {
        double now[9], past[9], e[3], gap[3], spin[3];
        mju_quat2Mat(now, qpos + 3);
        mju_quat2Mat(past, then + 3);
        mju_subQuat(e, odom + 3, then + 3);
        FOR (i, 2) e[i] -= filter->level[i];
        mju_mulMatVec3(gap, past, e);
        gap[2] -= filter->level[2];
        mju_subQuat(spin, filter->past[4 - whole] + 3, filter->past[3 - whole] + 3);
        double lag = .02 * fmin(age, filter->calls), late = SQUARE((filter->doubt + AGE_DOUBT) * mju_norm3(spin));
        // A real odometry does have noise here: what the gaps show beyond the usual counts as such.
        filter->rough += .03 * (fmax(0, mju_dot3(gap, gap) / 3 - late) - filter->rough);
        double var = TURN_VAR + late + ROUGH * fmax(0, filter->rough - ROUGH_OK);
        P[LEVEL + 2][LEVEL + 2] += 3e-7;
        FOR (i, 3) {
            Row pick = {0};
            FOR (j, 3) pick[3 + j] = now[3 * i + j], pick[NV + 3 + j] = -lag * now[3 * i + j];
            FOR (j, 2) pick[LEVEL + j] = past[3 * i + j];
            pick[LEVEL + 2] = i == 2;
            up(P, delta, pick, gap[i], var);
        }
    }
    mju_copy(dx, qpos, 2);
    settle(model, R, filter, qpos, qvel, delta);
    // The place follows slowly, as a jump of it shakes the robot.
    FOR (k, 2) qpos[k] += fmax(PLACE_RATE, filter->calls < 1 / PLACE_RATE ? 1. / filter->calls : 0) * (filter->track[4][k] + g.mean[k][0] - qpos[k]);
    FOR (k, 2) dx[k] = qpos[k] - dx[k];
    double turn[4], e = ODOM_YAW * turned(then + 3, odom + 3);
    filter->half_yaw += .5 * e;
    filter->level[2] -= e;
    mju_axisAngle2Quat(turn, (double[]){0, 0, 1}, e);
    mju_copy4(frame, qpos + 3);
    mju_mulQuat(qpos + 3, turn, frame);
    FOR (i, 5) {
        mju_addTo(filter->past[i], dx, 2);
        mju_copy4(frame, filter->past[i] + 3);
        mju_mulQuat(filter->past[i] + 3, turn, frame);
    }
}

// How far the start may be from the reference: base velocity (m/s) and joint rates (rad/s).
#ifndef START_JOINT
#define START_JOINT .04
#endif
// A strong shove: a force that lasts, so the base accelerates in the last two samples of a call as the model can not explain. (An instant
// jump of the speed, the ordinary shove, shows in one sample only.) [0] 1 while it lasts, [1] s since the last one.
#ifndef SHOVE_FIRST
#define SHOVE_FIRST 9. // m/s^2, in one call
#endif
#ifndef SHOVE_TWICE
#define SHOVE_TWICE 4.5 // in two calls in a row
#endif
#ifndef SHOVE_NEXT
#define SHOVE_NEXT 2.5
#endif
double shove[2];
size_t filter_size(void) { return sizeof(Filter); }
int f(mjModel *model, mjData *state, Body R, Filter *filter, Sample *sample,
      double targets[][NJ], int end_tick, int count, int issued, const double *reading) {
    double odom[7];
    mju_copy(odom, reading, 7);
    double *qvel = state->qvel, *qpos = state->qpos, *orientation = qpos + 3,
           *arm = model->site_pos + 3 * R->imu, *last_quat = filter->last_quat, *loss = filter->loss;
    Row *P = filter->P;
    int *issued_at = filter->issued_at;
    wide = end_tick > DRIVES_UNTIL && NARROW < SIZE ? NARROW : SIZE;


    // An eight-entry ring covers the lag search at four or more ticks per command.
    // After a missed decision, approximate the previous command's arrival from the
    // packet length. This sets a persistent flag for less regular timing.
    issued_at[issued % 8] = end_tick;
    if (issued && count > 4) {
        issued_at[(issued - 1) % 8] = end_tick - 3;
        filter->jitter = 1;
    }


    // Start from the preview supplied by reset. Estimate half the yaw discrepancy
    // from the relative quaternion and refine it with the horizontal gyro direction.
    // The 7.7 term keeps slow spins from giving a large heading correction.
    if (!issued) {
        shove[0] = 0, shove[1] = 99;
        model->opt.jacobian = mjJAC_SPARSE;
        model->opt.iterations = FILTER_ITER;
        model->opt.ls_iterations = 8;
        model->opt.disableflags |= mjDSBL_ISLAND | mjDSBL_FRICTIONLOSS;
        double difference[4], preview_spin[3], measured[4];
        mju_rotVecQuat(preview_spin, qvel + 3, orientation);
        mju_negQuat(measured, sample->quat);
        mju_mulQuat(difference, orientation, measured);
        filter->half_yaw = atan2(difference[3], *difference);
        align_yaw(orientation, filter->half_yaw, sample->quat);
        mju_rotVecQuat(measured, sample->gyro, orientation);
        filter->half_yaw +=
            .5 * atan2(preview_spin[1] * measured[0] - preview_spin[0] * measured[1],
                       7.7 + preview_spin[0] * measured[0] + preview_spin[1] * measured[1]);
        align_yaw(orientation, filter->half_yaw, sample->quat);
        mju_copy(last_quat, sample->quat, 4);
        FOR (i, 3)
            qvel[3 + i] += .9 * (sample->gyro[i] - qvel[3 + i]);
        FOR (i, NJ) {
            qpos[7 + i] += .99 * (sample->position[i] - qpos[7 + i]);
            qvel[6 + i] += .02 * (sample->rate[i] - qvel[6 + i]);
        }
        FOR (i, NV) {
            P[i][i] = SQUARE(i / 3 == 1 ? T0 : i == 2 ? Z0 : .006);
            VELOCITY_VARIANCE(i) = SQUARE(i < 2 ? V0_XY : i == 2 ? V0_Z : i < 6 ? .11 : START_JOINT);
        }
        FOR (j, 3)
            P[COM + j][COM + j] = SQUARE(j == 2 ? COM_Z : j ? COM_Y : COM_X);
        FOR (j, MODES)
            P[BIAS + j][BIAS + j] = SQUARE(j % 3 == 2 ? .003 : .00212);
        mju_copy(filter->first_rate, sample->rate, NJ);
        FOR (i, 11)
            loss[i] = (11 - i) / 66.;
        filter->lag = 3;
        // The robot starts within START_BOX of the reference, every place equally likely; the odometry is off by a normal error. The mean of what both
        // leave possible is nearer to the truth than the reading.
        FOR (k, 2) {
            double off = reading[k] - qpos[k], sum = 1e-300, mean = 0;
            FOR (i, 101) {
                double x = START_BOX * (.02 * i - 1), w = exp(-.5 * SQUARE((off - x) / START_STD));
                sum += w, mean += w * x;
            }
            mean = sum > 1e-200 ? mean / sum : off > 0 ? START_BOX : -START_BOX;
            filter->origin[k] = START_STD ? off - mean : 0;
        }
        mju_subFrom(odom, filter->origin, 2);
        filter->half_yaw += .5 * turned(orientation, odom + 3);
        mju_copy4(orientation, odom + 3);
        double frame[9];
        mju_quat2Mat(frame, orientation);
        FOR (i, 3) {
            FOR (j, 3) P[3 + i][3 + j] = SQUARE(T0) * frame[6 + i] * frame[6 + j] + (i == j) * ((i < 2) * SQUARE(LEVEL_STD) + 1e-6);
            P[3 + i][LEVEL + 2] = P[LEVEL + 2][3 + i] = -SQUARE(T0) * frame[6 + i];
            P[LEVEL + i][LEVEL + i] = SQUARE(i < 2 ? LEVEL_STD : T0);
        }
        FOR (i, 2) P[3 + i][LEVEL + i] = P[LEVEL + i][3 + i] = -SQUARE(LEVEL_STD), P[MOUNT + i][MOUNT + i] = SQUARE(MOUNT_STD);
        mju_copy(qpos, odom, 2);
        P[0][0] = P[1][1] = SQUARE(.025);
        FOR (i, 3) P[GRAIN + i][GRAIN + i] = SQUARE(GRAIN_STD);
        FOR (b, 2) {
            P[LOAD + b][LOAD + b] = SQUARE(LOAD_STD);
            carry(model, R, filter, b, LOAD_FIRST);
        }
        suppose(filter);
        mju_copy3(filter->speed, qvel);
        FOR (i, 5) mju_copy3(filter->track[i], odom);
        // Dry friction: either the whole robot has it or it has none.
        FOR (i, DRAGS) {
            FOR (j, DRAGS) P[DRAG + i][DRAG + j] = SQUARE(DRAG_SHARED) + (i == j) * SQUARE(DRAG_OWN);
        }
        FOR (i, NJ) model->dof_frictionloss[6 + i] = DRAGS ? DRAG_FIRST : 0;
        FOR (i, DRAGS) filter->drag[i] = DRAG_FIRST;
        FOR (i, STIFFS) P[STIFF + i][STIFF + i] = SQUARE(STIFF_STD), filter->spring[i] = model->actuator_gainprm[10 * R->motor[i]];
        FOR (i, WEARS) P[WEAR + i][WEAR + i] = SQUARE(WEAR_STD), filter->damping[i] = model->actuator_biasprm[10 * R->motor[i] + 2];
        mju_copy(filter->odom, odom, 7);
        FOR (i, 5) remember(filter, qpos);
        return 4;
    }

    // Refine the initial state only on a complete, contiguous first packet.
    // The first significant joint-rate change dates the initial command.
    if (issued==1) {
        double gravity[3];
        mju_rotVecQuat(gravity,(double[]){0,0,9.81},
                       (double[]){last_quat[0],-last_quat[1],-last_quat[2],-last_quat[3]});
        int a=0;
        // The rates of the driven joints. Their noise grows as the root of their number.
        for (; a < count; a++) {
            double change = 0;
            FOR (k, U) change += SQUARE(sample[a].rate[R->motor[k]] - filter->first_rate[R->motor[k]]);
            if (change >= SQUARE(3.35) * U / 29. || mju_dist3(sample[a].accel, gravity) >= 1.7) break;
        }
        if (a<count && a<=3) {
            filter->age=a;
            sample+=a;
            count-=a;
        }
    }
    end_tick-=filter->age;
    if (issued == 1 && end_tick == count && count <= 4) {
        // Each encoder reading estimates its starting angle after subtracting the integrated rates.
        FOR (j, NJ) {
            double displacement = 0, sum = 0;
            FOR (k, count) {
                displacement += DT * sample[k].rate[j];
                sum += sample[k].position[j] - displacement - qpos[7 + j];
            }
            qpos[7 + j] += sum / (count + 1);
        }
    }

    memmove(filter->track, filter->track[1], 4 * sizeof *filter->track);

    double odd[2] = {0}, steady = 1e9;
    int left = count;
    // Advance every physical sample, including any extra rows after a late call.
    // Snapshot layout is qpos, qvel, then the solver's warm-start values.
    for (int tick = end_tick - count; tick < end_tick; tick++, sample++) {
        double saved[NQ + 2 * NV];
        mj_getState(model, state, saved, SAVED_STATE);
        Row transition[OUTPUTS] = {0}, imu_jac[3] = {0}, delta = {0};
        Vec3 inertial, predicted, rotation_error;
        Vec3 force;
        mju_sub3(force, sample->accel, filter->grain);
        {
            double push[3];
            mju_rotVecQuat(push, force, orientation);
            push[2] -= 9.81;
            mju_addToScl3(filter->speed, push, DT);
            mju_addToScl3(filter->track[4], filter->speed, DT);
        }
        imu_velocity(qvel, orientation, arm, inertial, transition + NV, force);
        {
            double frame[9];
            mju_quat2Mat(frame, orientation);
            FOR (i, 3) FOR (j, 3) transition[NV + i][GRAIN + j] = -DT * frame[3 * i + j];
        }
        // Delays differing by several ticks often install the same target.
        // At most four consecutive commands cover any ten-tick interval.
        int which[11], oldest = issued - 1;
        FOR (i, 11) {
            while (oldest && issued_at[oldest % 8] + i > tick) oldest--;
            which[i] = oldest;
        }
        if ((unsigned)filter->lag > 10) return -1;
        int center = which[filter->lag];
        if (which[0] - oldest > 3) return -1;
        lim(model, R, qvel);
        mju_copy(state->ctrl, targets[center], NJ);
        // Dry friction of the joints, smoothed around rest.
        double way[NJ], soft[NJ];
        FOR (j, NJ) {
            int i = j + 6;
            double v = state->qvel[i], bearing = model->dof_frictionloss[i], e = sqrt(v * v + DRAG_SOFT * DRAG_SOFT);
            // As an implicit damping it may be steep around rest, as dry friction is.
            way[j] = e, soft[j] = model->dof_damping[i] = bearing / e;
        }
        mj_step(model, state);
        imu_velocity(qvel, orientation, arm, predicted, imu_jac, 0);
        Vec3 velocity_error;
        mju_sub3(velocity_error, inertial, predicted);
        // Approximate clearance under the lowest capsule. A sudden horizontal
        // mismatch increases velocity uncertainty during impacts.
        double gap = .3;
        FOR (j, model->ngeom) {
            if (!j || !model->geom_contype[j]) continue;
            double *size = model->geom_size + 3 * j;
            gap = fmin(gap, state->geom_xpos[3 * j + 2] - *size -
                                fabs(state->geom_xmat[j * 9 + 8]) * size[1]);
        }
        double vertical_error = inertial[2] - predicted[2];
        double shock =
            SQUARE(predicted[0] - inertial[0]) + SQUARE(predicted[1] - inertial[1]) > SHOCK_AT ? SHOCK : 0;
        double mismatch = mju_dist3(predicted, inertial);

        // Wait 100 ms before adapting foot friction. Then allow a slow random walk.
        if (tick == MU_FROM)
            P[FRICTION][FRICTION] = MU_VAR;
        if (tick >= MU_FROM)
            P[FRICTION][FRICTION] += Q_MU;

        // Linearize one tick of implicit dynamics about the winning prediction.
        // Damping augments effective inertia even at saturation. A saturated drive
        // contributes no gain derivative. The speed-dependent bound is held fixed.
        {
            float impulse[NV][4] = {0};
            double mass[NV][NV];
            mj_fullM(model, state, *mass);
            FOR (j, NJ) {
                int dof = j + 6;
                double damping = -DT * model->actuator_biasprm[10 * j + 2],
                       force = state->actuator_force[j],
                       *range = model->actuator_forcerange + 2 * j;
                double *b = model->actuator_biasprm + 10 * j;
                for (int c = oldest; c <= which[0]; c++) {
                    if (c == center) continue;
                    double u = b[0] + b[1] * (state->actuator_length[j] - targets[c][j])
                               + b[2] * state->actuator_velocity[j];
                    impulse[dof][c % 4] = DT * (mju_clip(u, *range, range[1]) - force);
                }
                mass[dof][dof] += damping + DT * soft[j];
                transition[dof][NV + dof] = -DT * soft[j];
                int c = R->column[j];
                if (c >= 0 && c < DRAGS) transition[dof][DRAG + c] = -DT * qvel[dof] / way[j];
                if (force <= *range + .001 || force >= range[1] - .001)
                    continue;
                // At its limit the torque no longer tells anything about the drive.
                if (c >= 0 && c < STIFFS) transition[dof][STIFF + c] = DT * (model->actuator_gainprm[10 * j] * (state->ctrl[j] - state->actuator_length[j]) + b[0]);
                if (c >= 0 && c < WEARS) transition[dof][WEAR + c] = DT * model->actuator_biasprm[10 * j + 2] * state->actuator_velocity[j];
                transition[dof][dof] = -DT * model->actuator_gainprm[j * 10];
                transition[dof][NV + dof] -= damping;
                if (mode(j))
                    transition[dof][FRICTION + mode(j)] = transition[dof][dof];
            }

            // For each local shift of the torso's COM, map the change in
            // inertial force and torque to generalized coordinates.
            int torso = R->torso;
            double acceleration[6], velocity[6];
            mj_rnePostConstraint(model, state);
            mj_objectAcceleration(model, state, mjOBJ_BODY, torso, acceleration, 0);
            mj_objectVelocity(model, state, mjOBJ_BODY, torso, velocity, 0);
            FOR (axis, 3) {
                Vec3 basis, cross, force, torque;
                double generalized[NV] = {0};
                FOR (i, 3)
                    basis[i] = state->xmat[9 * torso + 3 * i + axis];
                mju_cross(cross, velocity, basis);
                mju_cross(force, velocity, cross);
                mju_cross(cross, acceleration, basis);
                mju_addTo3(force, cross);
                mju_cross(torque, basis, acceleration + 3);
                mj_applyFT(model, state, force, torque, state->xipos + 3 * torso, torso, generalized);
                FOR (i, NV)
                    transition[i][COM + axis] = -DT * model->body_mass[torso] * generalized[i];
            }

            // Each kilogram in a palm pulls there with its weight and inertia.
            FOR (b, 2) {
                int id = R->track[10 + 3 * b];
                double acc[6], spin[6], arm_[3], point[3], cross[3], force[3], generalized[NV] = {0};
                mju_mulMatVec3(point, state->xmat + 9 * id, GRASP[b]);
                mju_addTo3(point, state->xpos + 3 * id);
                mju_sub3(arm_, point, state->xipos + 3 * id);
                mj_objectAcceleration(model, state, mjOBJ_BODY, id, acc, 0);
                mj_objectVelocity(model, state, mjOBJ_BODY, id, spin, 0);
                mju_cross(cross, spin, arm_);
                mju_cross(force, spin, cross);
                mju_cross(cross, acc, arm_);
                FOR (k, 3) force[k] = -DT * (force[k] + cross[k] + acc[3 + k]);
                mj_applyFT(model, state, force, NULL, point, id, generalized);
                FOR (i, NV) transition[i][LOAD + b] = generalized[i];
            }

            // A small unexplained velocity change near support can be a ground impulse.
            // For each support near the floor, map three possible impulses into rate space.
            // Save these directions for a low-rank addition to process covariance.
            double noise[6][NV];
            int directions = 0;
            if (mismatch > .004 && !shock) {
                double factor[NV][NV];
                mju_copy(*factor, *mass, NV * NV);
                mju_cholFactor(*factor, NV, 1e-8);
                FOR (j, 2) {
                    int foot = R->foot[j];
                    // The support moves toward the lower edge of a tilted sole.
                    double *rotation = state->xmat + 9 * foot, point[3], jac[3][NV];
                    mju_mulMatVec3(point, rotation,
                                   (Vec3){.5 * (R->x0 + R->x1) - .47 * (R->x1 - R->x0) * mju_clip(45 * rotation[6], -1, 1),
                                               -.773 * R->hw * mju_clip(45 * rotation[7], -1, 1), -R->depth});
                    mju_addTo3(point, state->xpos + 3 * foot);
                    if (point[2] > .0045 * R->len)
                        continue;
                    mj_jac(model, state, *jac, 0, point, foot);
                    FOR (i, 3) {
                        mju_cholSolve(noise[directions], *factor, jac[i], NV);
                        FOR (k, NV)
                            noise[directions][k] *= (i == 2 ? IMP_Z : IMP_XY) * mismatch;
                        directions++;
                    }
                }
            }

            // Approximate the response of active constraints using dense Jacobians.
            // Opposite edges of the same friction pyramid share a normal and have
            // opposing tangents. Averaging them isolates the normal stiffness. Their
            // difference drives the log-friction derivative at priority geometries.
            // Expand the sparse contact rows for the selected prediction.
            int rows = state->nefc;
            double contacts[rows * NV + 1];
            mju_sparse2dense(contacts, state->efc_J, rows, NV, state->efc_J_rownnz,
                             state->efc_J_rowadr, state->efc_J_colind);
            FOR (constraint, state->nefc) {
                if (state->efc_state[constraint] == mjCNSTRSTATE_QUADRATIC) {
                    double *jac = contacts + constraint * NV,
                           *kbip = state->efc_KBIP + constraint * 4, *peer = jac;
                    if (state->efc_type[constraint] == mjCNSTR_CONTACT_PYRAMIDAL) {
                        mjContact *contact = state->contact + state->efc_id[constraint];
                        int first = contact->efc_address,
                            opposite = first + ((constraint - first) ^ 1);
                        peer = contacts + opposite * NV;
                        int *priority = model->geom_priority;
                        if (priority[contact->geom[0]] || priority[contact->geom[1]]) {
                            double force = state->efc_force[constraint],
                                   relative = kbip[1] * (state->efc_vel[constraint] -
                                                         state->efc_vel[opposite]);
                            FOR (i, NV)
                                relative += (jac[i] - peer[i]) * state->qacc[i];
                            double mu2 = SQUARE(*contact->friction);
                            double derivative = -2 * (1 + mu2 / (1 + mu2)) * force -
                                                .5 * state->efc_D[constraint] * relative;
                            FOR (i, NV) {
                                transition[i][FRICTION] +=
                                    DT * (.5 * (jac[i] - peer[i]) * force + jac[i] * derivative);
                            }
                        }
                    }
                    FOR (i, NV) {
                        if (jac[i]) {
                            double weight = state->efc_D[constraint] * jac[i];
                            FOR (j, NV) {
                                mass[i][j] += weight * jac[j];
                                transition[i][j] -=
                                    DT * weight * kbip[0] * kbip[2] * (jac[j] + peer[j]) * .5;
                                transition[i][NV + j] -= DT * weight * kbip[1] * jac[j];
                            }
                        }
                    }
                }
            }

            // A measured joint angle includes its bias. Subtract the physical-angle
            // derivative when converting to bias coordinates. The one-based mode id
            // makes FRICTION + id equal to BIAS + id - 1.
            FOR (j, NJ) {
                if (mode(j)) {
                    FOR (i, NV)
                        transition[i][FRICTION + mode(j)] -= transition[i][6 + j];
                }
            }

            // Reverse elimination stores inverse pivots and negative multipliers in
            // the lower triangle. Reuse the factor for both covariance products.
            REVERSE (i, NV) {
                mass[i][i] = 1 / mass[i][i];
                REVERSE (j, i) {
                    if (mass[i][j]) {
                        double multiplier = -mass[i][j] * mass[i][i];
                        FOR (k, j + 1)
                            mass[j][k] += multiplier * mass[i][k];
                        mass[i][j] = multiplier;
                    }
                }
            }

            solve(mass, 4, 4, impulse);
            // Score once per distinct command using the joint rates and
            // world IMU velocity, including the gyro's rotating lever arm.
            int winner = 0;
            double score[11], cost = 0, best = 1e30;
            FOR (i, 11) {
                if (!i || which[i] != which[i - 1]) {
                    int col = which[i] % 4;
                    double v = 0;
                    FOR (k, 3) {
                        double e = velocity_error[k];
                        FOR (j, 6)
                            e -= imu_jac[k][NV + j] * impulse[j][col];
                        v += e * e;
                    }
                    cost = log1p(3e4 * v);
                    for (int j = 6; j < NV; j++)
                        cost += log1p(2 * SQUARE(qvel[j] + impulse[j][col] - sample->rate[j - 6]));
                }
                score[i] = cost;
                best = fmin(best, cost);
            }
            // A noisy timing link can move at each command. Estimate its
            // distribution without freezing out neighboring delays.
            double sum = 0, mean = 0;
            FOR (i, 11) {
                score[i] = (loss[i] + 1e-5) * (.005 + exp(1.2 * (best - score[i])));
                sum += score[i];
                if (score[i] > score[winner]) winner = i;
            }
            FOR (i, 11) {
                loss[i] += (score[i] / sum - loss[i]) * (6. / (6 + tick));
                mean += i * loss[i];
            }
            filter->lag = loss[winner] > .7 ? winner : (int)(mju_clip(mean, 0, 10) + .5);

            if (which[winner] != center) {
                double dv[NV];
                FOR (j, NV)
                    dv[j] = impulse[j][which[winner] % 4];
                mju_copy(state->ctrl, targets[which[winner]], NJ);
                mju_addTo(qvel, dv, NV);
                mj_integratePos(model, qpos, dv, DT);
                imu_velocity(qvel, orientation, arm, predicted, imu_jac, 0);
                mju_sub3(velocity_error, inertial, predicted);
                vertical_error = velocity_error[2];
                mismatch = mju_norm3(velocity_error);
                shock = mju_dot(velocity_error, velocity_error, 2) > SHOCK_AT ? SHOCK : 0;
            }
            // Form cross_cov = F P and output_cov = F P F^T for the changed rows.
            // F applies inverse effective inertia to the rate increments and adds
            // the identity on old rates. Its final three rows predict IMU velocity.
            Row cross_cov[OUTPUTS] = {0};
            float output_cov[OUTPUTS][OUTPUTS];
            FOR (i, OUTPUTS) {
                FOR (k, wide) {
                    if (transition[i][k])
                        add_row(wide, cross_cov[i], P[k], transition[i][k]);
                }
            }
            solve(mass, wide, SIZE, cross_cov);
            FOR (i, NV)
                add_row(wide, cross_cov[i], P[NV + i], 1);
            FOR (i, OUTPUTS) {
                FOR (j, OUTPUTS) {
                    float sum = 0;
                    FOR (k, wide)
                        sum += transition[i][k] * cross_cov[j][k];
                    output_cov[i][j] = sum;
                }
            }
            solve(mass, OUTPUTS, OUTPUTS, output_cov);
            FOR (i, NV)
                FOR (j, OUTPUTS)
                    output_cov[i][j] += cross_cov[j][NV + i];
            FOR (i, OUTPUTS) {
                int index = i < NV ? NV + i : IMU + i - NV;
                FOR (j, wide) {
                    if (j < NV || (j >= COM && j < IMU) || j >= GRAIN)
                        P[index][j] = P[j][index] = cross_cov[i][j];
                }
                FOR (j, OUTPUTS)
                    P[index][j < NV ? NV + j : IMU + j - NV] = output_cov[i][j];
            }

            // Add process noise for acceleration, impacts and possible support impulses.
            FOR (i, NV) {
                VELOCITY_VARIANCE(i) += SQUARE((i < 3    ? Q_LIN
                                             : i < 6  ? Q_ANG
                                             : R->kind[i - 6] == LEG ? Q_LEG
                                                      : Q_ARM) +
                                            Q_JUMP * fabs(qvel[i] - saved[NQ + i]));
                if (i < 2)
                    VELOCITY_VARIANCE(i) += shock;
                FOR (direction, directions)
                    FOR (j, NV)
                        P[NV + i][NV + j] += noise[direction][i] * noise[direction][j];
            }

            FOR (i, 3) P[GRAIN + i][GRAIN + i] += Q_GRAIN;
            FOR (b, 2) P[LOAD + b][LOAD + b] += Q_LOAD;
            FOR (i, DRAGS) P[DRAG + i][DRAG + i] += Q_DRAG;

            // Integrate velocity uncertainty into pose on both sides and restore symmetry.
            FOR (i, NV)
                add_row(wide, P[i], P[NV + i], DT);
            FOR (i, wide)
                FOR (j, NV)
                    P[i][j] += DT * P[i][NV + j];
            FOR (i, wide)
                FOR (j, i)
                    P[i][j] = P[j][i] = .5f * (P[i][j] + P[j][i]);
        }

        if (--left < 2) {
            mju_addToScl(odd, velocity_error, .5 / DT, 2);
            steady = fmin(steady, hypot(velocity_error[0], velocity_error[1]) / DT);
        }
        // Inflate uncertainty further when the measured motion disagrees with the model.
        double rate_error = 0;
        FOR (i, NJ)
            rate_error += SQUARE(qvel[i + 6] - sample->rate[i]);
        FOR (i, NV) {
            VELOCITY_VARIANCE(i) += SQUARE((i < 3 ? MIS_LIN : i < 6 ? MIS_ANG : MIS_JNT) * mismatch);
            if (rate_error > 5.2 * NJ / 31. || shock)
                VELOCITY_VARIANCE(i) += i < 3 ? .0001 : i < 6 ? .004 : .08;
        }

        // Constrain the predicted site speed to the accelerometer-integrated speed.
        // The auxiliary IMU columns preserve correlation with the previous state.
        FOR (i, 3) {
            imu_jac[i][IMU + i] = -1;
            up(P, delta, imu_jac[i], inertial[i] - predicted[i], i < 2 ? ACC_XY : ACC_Z);
        }

        // Track heading drift relative to gyro integration. Reuse predicted as a
        // world-frame rotation error here. Feed horizontal error back slowly and
        // reserve the vertical component for the heading correction.
        mju_quatIntegrate(last_quat, sample->gyro, DT);
        mju_subQuat(rotation_error, sample->quat, last_quat);
        mju_rotVecQuat(predicted, rotation_error, last_quat);
        filter->drift += DRIFT_RATE * (predicted[2] * tick / (tick + 195.) - filter->drift);
        predicted[2] = 0;
        double corrected[4] = {1};
        mju_quatIntegrate(corrected, predicted, TILT_RATE);
        mju_mulQuat(last_quat, corrected, last_quat);
        align_yaw(corrected, filter->half_yaw - .5 * filter->drift, sample->quat);

        // Fuse the well-observed combination of local rotation errors first,
        // then apply weaker direct rotation, angular-rate and encoder observations.
        mju_subQuat(rotation_error, corrected, orientation);
        double rotation[9];
        mju_quat2Mat(rotation, orientation);
        double length = hypot(rotation[7], rotation[8]) + 1e-7, sine = rotation[7] / length,
               cosine = rotation[8] / length;
        up(P, delta, (Row){[4] = sine, cosine},
           rotation_error[1] * sine + rotation_error[2] * cosine, R_TILT);
        FOR (i, 2) {
            Row pick = {0};
            pick[3 + i] = pick[MOUNT + i] = 1;
            up(P, delta, pick, rotation_error[i] - filter->mount[i], R_ROT);
        }
        FOR (i, NJ + 3) {
            int j = i - 3, rank = 2 * (i % 2);
            double angle = i < 3 ? rotation_error[i] : sample->position[j] - qpos[i + 4] - filter->bias[mode(j)];
            double speed = (i < 3 ? sample->gyro[i] : sample->rate[j]) - qvel[i + 3];
            observe(P, delta, i + 3, angle, i < 2 ? 1e6 : i < 3 ? R_ROT : R_POS, transition, rank, 0);
            observe(P, delta, NV + i + 3, speed, i < 3 ? R_GYRO : R_RATE, transition, rank + 1, rank == 2 || i == NJ + 2);
        }
        FOR (i, wide)
            FOR (j, i)
                P[i][j] = P[j][i];

        settle(model, R, filter, qpos, qvel, delta);

        // An upward acceleration with a predicted air gap suggests missed support.
        // Lower the estimate conservatively to let the next prediction make contact.
        if (gap > 0 && vertical_error > .016 + gap) {
            double correction = fmin(gap, .06);
            qpos[2] -= .7 * correction;
            qvel[2] -= .015 * correction / DT;
        }
    }

    mju_subFrom(odom, filter->origin, 2);
    // A hard foot strike looks alike for one call: believe a single call only if it is strong, and nothing while the filter settles.
    double odds = count > 1 && issued > 12 ? fmin(steady, hypot(odd[0], odd[1])) : 0;
    filter->shoved = odds > (shove[0] ? SHOVE_NEXT : SHOVE_TWICE) ? filter->shoved + 1 : 0;
    shove[0] = shove[0] ? filter->shoved > 0 : filter->shoved > 1 || odds > SHOVE_FIRST;
    shove[1] = shove[0] ? 0 : shove[1] + DT * count;
    locate(model, R, qpos, qvel, filter, odom);

    // Search up to ten ticks to accommodate compute time. Report the full lag.
    // Four low bits give delay, two more the age, then one for torque reserve.
    return filter->lag + 16 * filter->age + 64 * (loss[0] + loss[1] < .05);
}
