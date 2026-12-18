#include "nmmo3.h"
#include "strategy_runtime.c"
#define OBS_SIZE 1707
#define NUM_ATNS 1
#define ACT_SIZES {26}
#define OBS_TENSOR_T ByteTensor
#define MY_LOG_LLM_TOKENS

#define MY_ACTION_BIAS 26
static int my_action_guidance_enabled(void) {
    const char* a = getenv("NMMO3_USE_STRATEGY");
    const char* b = getenv("NMMO3_USE_QWEN3");
    return ((a && (!strcmp(a,"1") || !strcmp(a,"true"))) || (b && (!strcmp(b,"1") || !strcmp(b,"true")))) && nmmo3_guidance_beta() > 0;
}
#define Env MMO
#include "vecenv.h"

static int strategy_flag_enabled(const char* name) {
    const char* value = getenv(name);
    return value != NULL &&
        (strcmp(value, "1") == 0 || strcmp(value, "true") == 0);
}

void my_init(Env* env, Dict* kwargs) {
    env->width = dict_get(kwargs, "width")->value;
    env->height = dict_get(kwargs, "height")->value;
    env->num_agents = dict_get(kwargs, "num_agents")->value;
    env->num_enemies = dict_get(kwargs, "num_enemies")->value;
    env->num_resources = dict_get(kwargs, "num_resources")->value;
    env->num_weapons = dict_get(kwargs, "num_weapons")->value;
    env->num_gems = dict_get(kwargs, "num_gems")->value;
    env->tiers = dict_get(kwargs, "tiers")->value;
    env->levels = dict_get(kwargs, "levels")->value;
    env->teleportitis_prob = dict_get(kwargs, "teleportitis_prob")->value;
    env->enemy_respawn_ticks = dict_get(kwargs, "enemy_respawn_ticks")->value;
    env->item_respawn_ticks = dict_get(kwargs, "item_respawn_ticks")->value;
    env->x_window = dict_get(kwargs, "x_window")->value;
    env->y_window = dict_get(kwargs, "y_window")->value;
    env->reward_combat_level = dict_get(kwargs, "reward_combat_level")->value;
    env->reward_prof_level = dict_get(kwargs, "reward_prof_level")->value;
    env->reward_item_level = dict_get(kwargs, "reward_item_level")->value;
    env->reward_market = dict_get(kwargs, "reward_market")->value;
    env->reward_death = dict_get(kwargs, "reward_death")->value;
    env->strategy_enabled = strategy_flag_enabled("NMMO3_USE_STRATEGY") ||
        strategy_flag_enabled("NMMO3_USE_QWEN3");
    env->strategy_interval = 500;
    const char* interval = getenv("NMMO3_STRATEGY_INTERVAL");
    if (interval == NULL) interval = getenv("NMMO3_QWEN3_INTERVAL");
    if (interval != NULL) {
        char* end;
        long parsed = strtol(interval, &end, 10);
        if (end != interval && *end == '\0' && parsed > 0 && parsed <= INT_MAX) {
            env->strategy_interval = (int)parsed;
        }
    }
    env->strategy_pid = -1;
    env->strategy_output_fd = -1;
    env->hal_reward_enabled = env->strategy_enabled;
    nmmo3_strategy_init(env);
    if (env->strategy_enabled) {
        env->hal_strength = nmmo3_read_strength("NMMO3_HAL_STRENGTH", 0.2f, 1.0f);
        env->action_beta = nmmo3_guidance_beta();
        env->hal_shaping_cap = 2.0f;
        env->hal_preferences[0] = 1.0f;
    }
    init(env);
}

void my_log(Log* log, Dict* out) {
    dict_set(out, "perf", log->perf);
    dict_set(out, "score", log->score);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "return_comb_lvl", log->return_comb_lvl);
    dict_set(out, "return_prof_lvl", log->return_prof_lvl);
    dict_set(out, "return_item_atk_lvl", log->return_item_atk_lvl);
    dict_set(out, "return_item_def_lvl", log->return_item_def_lvl);
    dict_set(out, "return_item_tool_lvl", log->return_item_tool_lvl);
    dict_set(out, "return_market_buy", log->return_market_buy);
    dict_set(out, "return_market_sell", log->return_market_sell);
    dict_set(out, "return_death", log->return_death);
    dict_set(out, "min_comb_prof", log->min_comb_prof);
    dict_set(out, "purchases", log->purchases);
    dict_set(out, "sales", log->sales);
    dict_set(out, "trade_buy_attempts", log->trade_buy_attempts);
    dict_set(out, "trade_buy_successes", log->trade_buy_successes);
    dict_set(out, "trade_buy_failures", log->trade_buy_failures);
    dict_set(out, "trade_sell_attempts", log->trade_sell_attempts);
    dict_set(out, "trade_sell_successes", log->trade_sell_successes);
    dict_set(out, "trade_sell_failures", log->trade_sell_failures);
    dict_set(out, "equip_attack", log->equip_attack);
    dict_set(out, "equip_defense", log->equip_defense);
    dict_set(out, "r", log->r);
    dict_set(out, "c", log->c);
    dict_set(out, "strategy_decisions", log->strategy_decisions);
    dict_set(out, "strategy_failures", log->strategy_failures);
    dict_set(out, "strategy_updates", log->strategy_updates);
    if (log->guidance_decisions > 0) {
        dict_set(out, "guidance_active_fraction", log->guidance_nonzero/log->guidance_decisions);
        dict_set(out, "guidance_selected_fraction", log->guidance_selected/log->guidance_decisions);
        dict_set(out, "guidance_mean_abs_bias", log->guidance_bias_sum/log->guidance_decisions);
    }
    dict_set(out, "llm_input_tokens", log->llm_input_tokens);
    dict_set(out, "llm_output_tokens", log->llm_output_tokens);
    dict_set(out, "llm_cumulative_input_tokens", log->llm_cumulative_input_tokens);
    dict_set(out, "llm_cumulative_output_tokens", log->llm_cumulative_output_tokens);
    dict_set(out, "comb_lvl", log->comb_lvl);
    dict_set(out, "prof_lvl", log->prof_lvl);
}
