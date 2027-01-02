#ifndef PREDICTOR_H
#define PREDICTOR_H

/* One finished match. */
typedef struct {
    const char *date; /* "YYYY-MM-DD" */
    const char *home;
    const char *away;
    int home_goals;
    int away_goals;
    int has_shots; /* nonzero if the shots-on-target fields are filled in */
    int home_shots;
    int away_shots;
    int has_xg; /* nonzero if expected goals are filled in; requires has_shots */
    double home_xg;
    double away_xg;
} Match;

enum { HOME_WIN, DRAW, AWAY_WIN };

/* Team ratings fitted from a match history. */
typedef struct Model Model;

/*
 * Fit ratings from `history`, which should be in chronological order.
 * `as_of` is the date being predicted and decides which season is current;
 * pass NULL to use the latest date in `history`.
 * The model borrows team names from `history`, so keep it alive until
 * model_free(). Returns NULL only if memory runs out.
 */
Model *model_fit(const Match *history, int n, const char *as_of);

/* Write home win, draw and away win probabilities that sum to 1. */
void model_predict(const Model *model, const char *home, const char *away, double probs[3]);

/* Nonzero if `team` appears in the fitted history. */
int model_knows(const Model *model, const char *team);

void model_free(Model *model);

#endif
