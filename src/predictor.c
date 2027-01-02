/*
 * Time-decayed Poisson model for football results.
 *
 * Each team gets an attack rating and a defense rating, where 1.0 is league
 * average and a higher defense rating means more goals conceded. Expected
 * goals are league average x own attack x opponent defense.
 */
#include <ctype.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "predictor.h"

/* Model settings, chosen on the 2015-16 through 2024-25 seasons. */
#define HALF_LIFE_DAYS 200.0
#define GOALS_PER_SHOT 0.32      /* converts shots on target to a goals scale */
#define SHOT_WEIGHT 0.5          /* share of output from shots when xG is missing */
#define XG_WEIGHT 0.5            /* shares of output when xG is available; */
#define XG_SHOT_WEIGHT 0.2       /* the rest comes from actual goals */
#define STRENGTH_SPREAD 1.15     /* widens the gap between teams to offset the blending */
#define PRIOR_WEIGHT 1.0         /* in matches */
#define PROMOTED_PRIOR_WEIGHT 10.0
#define PROMOTED_ATTACK 0.80
#define PROMOTED_DEFENSE 1.25
#define DIXON_COLES_RHO -0.13

#define SEASON_START_MONTH 8
#define NO_SEASON (-1000000)

typedef struct {
    const char *name;
    int played_last_season;
    double prior_weight;
    double prior_attack;
    double prior_defense;
    double attack;
    double defense;
} Team;

struct Model {
    Team *teams;
    int team_count;
    int has_history;
    int knows_last_season;
    double league_goals[2]; /* [0] home, [1] away */
    double spread;
};

typedef struct {
    int team[2];
    double day;
    int season;
    int has_shots;
    double weight;
    double goals[2]; /* goals blended with shots on target and xG */
} Sample;

/* ---------- dates ---------- */

static int parse_date(const char *s, int *year, int *month, int *day) {
    if (!s) return 0;
    for (int i = 0; i < 10; i++) {
        int dash = i == 4 || i == 7;
        if (dash ? s[i] != '-' : !isdigit((unsigned char)s[i])) return 0;
    }
    *year = atoi(s);
    *month = atoi(s + 5);
    *day = atoi(s + 8);
    return 1;
}

/* Days since a fixed epoch (Howard Hinnant's days-from-civil algorithm). */
static double day_number(int year, int month, int day) {
    year -= month <= 2;
    int era = (year >= 0 ? year : year - 399) / 400;
    int year_of_era = year - era * 400;
    int day_of_year = (153 * ((month + 9) % 12) + 2) / 5 + day - 1;
    int day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    return era * 146097.0 + day_of_era;
}

static int season_of(int year, int month) {
    return month >= SEASON_START_MONTH ? year : year - 1;
}

/* ---------- teams ---------- */

static Team *find_team(const Model *model, const char *name) {
    if (!name) return NULL;
    for (int i = 0; i < model->team_count; i++)
        if (strcmp(model->teams[i].name, name) == 0) return &model->teams[i];
    return NULL;
}

static int team_index(Model *model, const char *name) {
    Team *team = find_team(model, name);
    if (team) return (int)(team - model->teams);
    model->teams[model->team_count].name = name;
    return model->team_count++;
}

int model_knows(const Model *model, const char *team) {
    return find_team(model, team) != NULL;
}

void model_free(Model *model) {
    if (!model) return;
    free(model->teams);
    free(model);
}

/* ---------- fitting ---------- */

static int is_valid(const Match *m) {
    return m->home && m->away && m->home_goals >= 0 && m->away_goals >= 0;
}

static int has_shots(const Match *m) {
    return m->has_shots && m->home_shots >= 0 && m->away_shots >= 0;
}

/* xG is only used alongside shots on target. */
static int has_xg(const Match *m) {
    return has_shots(m) && m->has_xg && isfinite(m->home_xg) && isfinite(m->away_xg) &&
           m->home_xg >= 0 && m->away_xg >= 0;
}

/* Mix actual goals with measures of the chances a team created. */
static double blended_goals(const Match *m, int goals, int shots, double xg) {
    if (!has_shots(m)) return goals;
    double from_shots = GOALS_PER_SHOT * shots;
    if (!has_xg(m)) return (1 - SHOT_WEIGHT) * goals + SHOT_WEIGHT * from_shots;
    double goal_weight = 1 - XG_WEIGHT - XG_SHOT_WEIGHT;
    return goal_weight * goals + XG_SHOT_WEIGHT * from_shots + XG_WEIGHT * xg;
}

/* Teams absent from last season are newly promoted and start below average. */
static void set_priors(Model *model, const Sample *samples, int count, int season) {
    for (int i = 0; i < count; i++) {
        if (season == NO_SEASON || samples[i].season != season - 1) continue;
        model->knows_last_season = 1;
        model->teams[samples[i].team[0]].played_last_season = 1;
        model->teams[samples[i].team[1]].played_last_season = 1;
    }
    for (int i = 0; i < model->team_count; i++) {
        Team *t = &model->teams[i];
        int promoted = model->knows_last_season && !t->played_last_season;
        t->prior_weight = promoted ? PROMOTED_PRIOR_WEIGHT : PRIOR_WEIGHT;
        t->prior_attack = t->attack = promoted ? PROMOTED_ATTACK : 1.0;
        t->prior_defense = t->defense = promoted ? PROMOTED_DEFENSE : 1.0;
    }
}

/*
 * One rating pass. Attack compares goals scored with what an average team
 * would score against the same opponents; defense does the same for goals
 * conceded.
 */
static void fit_ratings(Model *model, const Sample *samples, int count, int defense,
                        double *scored, double *expected) {
    for (int i = 0; i < model->team_count; i++) {
        const Team *t = &model->teams[i];
        scored[i] = t->prior_weight * (defense ? t->prior_defense : t->prior_attack);
        expected[i] = t->prior_weight;
    }
    for (int i = 0; i < count; i++) {
        const Sample *s = &samples[i];
        for (int side = 0; side < 2; side++) {
            int team = s->team[side];
            const Team *opponent = &model->teams[s->team[1 - side]];
            int scorer = defense ? 1 - side : side;
            scored[team] += s->weight * s->goals[scorer] / model->league_goals[scorer];
            expected[team] += s->weight * (defense ? opponent->attack : opponent->defense);
        }
    }
    for (int i = 0; i < model->team_count; i++) {
        double rating = scored[i] / expected[i];
        if (defense) model->teams[i].defense = rating;
        else model->teams[i].attack = rating;
    }
}

Model *model_fit(const Match *history, int n, const char *as_of) {
    Model *model = calloc(1, sizeof *model);
    if (!model) return NULL;
    if (!history || n < 1) return model;

    Sample *samples = malloc((size_t)n * sizeof *samples);
    model->teams = calloc(2 * (size_t)n, sizeof *model->teams);
    if (!samples || !model->teams) {
        free(samples);
        model_free(model);
        return NULL;
    }

    /* Index teams from newest to oldest so active teams are found first. */
    int count = 0, latest_season = NO_SEASON, year, month, day;
    double latest_day = 0;
    for (int i = n - 1; i >= 0; i--) {
        const Match *m = &history[i];
        if (!is_valid(m)) continue;
        Sample *s = &samples[count++];
        s->team[0] = team_index(model, m->home);
        s->team[1] = team_index(model, m->away);
        s->goals[0] = blended_goals(m, m->home_goals, m->home_shots, m->home_xg);
        s->goals[1] = blended_goals(m, m->away_goals, m->away_shots, m->away_xg);
        s->has_shots = has_shots(m);
        s->season = NO_SEASON;
        s->day = 0;
        if (parse_date(m->date, &year, &month, &day)) {
            s->day = day_number(year, month, day);
            s->season = season_of(year, month);
            if (latest_season == NO_SEASON || s->day > latest_day) {
                latest_day = s->day;
                latest_season = s->season;
            }
        }
    }

    double *scratch = count ? malloc(2 * (size_t)model->team_count * sizeof *scratch) : NULL;
    if (count && !scratch) {
        free(samples);
        model_free(model);
        return NULL;
    }

    if (count) {
        double total = 0, with_shots = 0;
        for (int i = 0; i < count; i++) {
            Sample *s = &samples[i];
            s->weight = 1.0;
            if (latest_season != NO_SEASON) {
                /* Undated matches are ignored when dated ones exist. */
                s->weight = s->season == NO_SEASON
                                ? 0.0
                                : pow(0.5, (latest_day - s->day) / HALF_LIFE_DAYS);
            }
            total += s->weight;
            if (s->has_shots) with_shots += s->weight;
            model->league_goals[0] += s->weight * s->goals[0];
            model->league_goals[1] += s->weight * s->goals[1];
        }
        for (int side = 0; side < 2; side++)
            model->league_goals[side] =
                model->league_goals[side] > 0 ? model->league_goals[side] / total : 1.0;
        model->spread = 1 + (STRENGTH_SPREAD - 1) * with_shots / total;
        model->has_history = 1;

        int season = parse_date(as_of, &year, &month, &day) ? season_of(year, month) : latest_season;
        set_priors(model, samples, count, season);
        fit_ratings(model, samples, count, 0, scratch, scratch + model->team_count);
        fit_ratings(model, samples, count, 1, scratch, scratch + model->team_count);
    }

    free(scratch);
    free(samples);
    return model;
}

/* ---------- predicting ---------- */

static double attack_of(const Model *model, const Team *t) {
    if (t) return t->attack;
    return model->knows_last_season ? PROMOTED_ATTACK : 1.0;
}

static double defense_of(const Model *model, const Team *t) {
    if (t) return t->defense;
    return model->knows_last_season ? PROMOTED_DEFENSE : 1.0;
}

/* Dixon-Coles adjustment: with a negative rho, 0-0 and 1-1 become likelier. */
static double dixon_coles(int h, int a, double xh, double xa, double rho) {
    if (h == 0 && a == 0) return 1 - xh * xa * rho;
    if (h == 0 && a == 1) return 1 + xh * rho;
    if (h == 1 && a == 0) return 1 + xa * rho;
    if (h == 1 && a == 1) return 1 - rho;
    return 1;
}

static void outcome_probs(double xh, double xa, double probs[3]) {
    double peak = fmax(xh, xa);

    /* Far beyond real football scores, use a normal approximation. */
    if (peak > 100) {
        double diff = xh - xa, scale = sqrt(2 * (xh + xa));
        probs[HOME_WIN] = 0.5 * erfc((0.5 - diff) / scale);
        probs[AWAY_WIN] = 0.5 * erfc((0.5 + diff) / scale);
        probs[DRAW] = fmax(0, 1 - probs[HOME_WIN] - probs[AWAY_WIN]);
        return;
    }

    double rho = fmax(DIXON_COLES_RHO, -1 / peak); /* keeps every cell non-negative */
    int limit = peak > 5 ? (int)(peak + 6 * sqrt(peak) + 5) : 11;
    probs[HOME_WIN] = probs[DRAW] = probs[AWAY_WIN] = 0;
    double ph = exp(-xh);
    for (int h = 0; h < limit; h++, ph *= xh / h) {
        double pa = exp(-xa);
        for (int a = 0; a < limit; a++, pa *= xa / a) {
            double p = ph * pa * dixon_coles(h, a, xh, xa, rho);
            probs[h > a ? HOME_WIN : h == a ? DRAW : AWAY_WIN] += p;
        }
    }
}

void model_predict(const Model *model, const char *home, const char *away, double probs[3]) {
    probs[HOME_WIN] = probs[DRAW] = probs[AWAY_WIN] = 1.0 / 3;
    if (!model->has_history) return;

    const Team *h = find_team(model, home), *a = find_team(model, away);
    double xh = model->league_goals[0] * attack_of(model, h) * defense_of(model, a);
    double xa = model->league_goals[1] * attack_of(model, a) * defense_of(model, h);

    /* Widen the gap between the teams while keeping the geometric mean fixed. */
    double mean = sqrt(xh * xa);
    double ratio = pow(sqrt(xh / xa), model->spread);
    outcome_probs(mean * ratio, mean / ratio, probs);

    double sum = probs[0] + probs[1] + probs[2];
    for (int k = 0; k < 3; k++)
        probs[k] = sum > 0 && isfinite(sum) ? probs[k] / sum : 1.0 / 3;
}
