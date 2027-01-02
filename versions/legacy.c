/*
 * Lets the harness run archived predictors, which use the original
 * scores-only interface. Compile the archived file with
 * -Dpredict=legacy_predict and link it with this adapter.
 */
#include <stdlib.h>
#include <string.h>

#include "../src/predictor.h"

typedef struct {
    const char *date, *home, *away;
    int hg, ag;
} LegacyMatch;

void legacy_predict(const LegacyMatch *history, int n, const char *home, const char *away,
                    double *probs);

struct Model {
    LegacyMatch *history;
    int n;
};

Model *model_fit(const Match *history, int n, const char *as_of) {
    (void)as_of;
    Model *model = calloc(1, sizeof *model);
    if (!model) return NULL;
    model->history = calloc((size_t)n + 1, sizeof *model->history);
    if (!model->history) {
        free(model);
        return NULL;
    }
    model->n = n;
    for (int i = 0; i < n; i++) {
        const Match *m = &history[i];
        model->history[i] = (LegacyMatch){m->date, m->home, m->away, m->home_goals, m->away_goals};
    }
    return model;
}

void model_predict(const Model *model, const char *home, const char *away, double probs[3]) {
    legacy_predict(model->history, model->n, home, away, probs);
}

int model_knows(const Model *model, const char *team) {
    for (int i = model->n - 1; i >= 0; i--)
        if (!strcmp(model->history[i].home, team) || !strcmp(model->history[i].away, team))
            return 1;
    return 0;
}

void model_free(Model *model) {
    if (!model) return;
    free(model->history);
    free(model);
}
