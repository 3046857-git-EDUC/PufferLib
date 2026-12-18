#ifndef NMMO3_ACTION_GUIDANCE_H
#define NMMO3_ACTION_GUIDANCE_H
static float nmmo3_read_strength(const char* name, float fallback, float max) {
    const char* v = getenv(name); if (!v) return fallback;
    char* end; float x = strtof(v, &end);
    return end != v && !*end && isfinite(x) && x >= 0 && x <= max ? x : fallback;
}
static float nmmo3_guidance_beta(void) { return nmmo3_read_strength("NMMO3_ACTION_GUIDANCE_BETA", .5f, 2.f); }
static int guide_slot(int type) {
    if (type >= I_HELM && type <= I_LEGS) return type-I_HELM;
    if (type == I_SWORD || type == I_BOW || type == I_TOOL) return SLOT_HELD;
    return -1;
}
static int guide_channel(int type) { return type == I_TOOL ? 6 : (type == I_SWORD || type == I_BOW ? 4 : 5); }
static float guide_value(int id) {
    if (!id) return 0;
    Item* i = &ITEMS[id];
    return i->type == I_TOOL ? i->tier : tier_level(i->tier - (i->type == I_BOW ? .5 : 0));
}
static int guide_upgrade(Entity* e, int id) {
    int type = ITEMS[id].type, slot = guide_slot(type);
    if (slot < 0) return 0;
    int old = e->equipment[slot];
    if (!old) return 1;
    if ((type == I_TOOL) != (ITEMS[old].type == I_TOOL)) return 0;
    return guide_value(id) > guide_value(old);
}
static int guide_surplus(Entity* e, int idx) {
    int id=e->inventory[idx]; if (!id || e->is_equipped[idx] || guide_slot(ITEMS[id].type)<0) return 0;
    int old=e->equipment[guide_slot(ITEMS[id].type)];
    return old && (ITEMS[id].type==I_TOOL)==(ITEMS[old].type==I_TOOL) && guide_value(old)>=guide_value(id);
}
static void guide_max(float* dst, float x) { if (x>*dst) *dst=x; }
static void nmmo3_compute_action_bias(MMO* env) {
    if (!env->action_bias) return;
    memset(env->action_bias,0,(size_t)env->num_agents*26*sizeof(float));
    if (!env->strategy_enabled || !env->action_strategy_valid || env->action_beta<=0) return;
    float* w=env->hal_preferences;
    for (int pid=0;pid<env->num_agents;pid++) {
        Entity* e=&env->players[pid]; float* b=env->action_bias+26*pid;
        if (e->hp<=0) continue;
        int free_slot=get_free_inventory_idx(env,pid)>=0;
        if (e->ui_mode==MODE_PLAY) {
            for(int i=0;i<12;i++) {
                int id=e->inventory[i]; if(!id) continue;
                int type=ITEMS[id].type;
                if(type==I_HERB && e->hp<.6f*e->hp_max) guide_max(&b[ATN_ONE+i],w[0]);
                if(e->in_combat || e->is_equipped[i] || !guide_upgrade(e,id)) continue;
                int old=e->equipment[guide_slot(type)]; float pref=w[guide_channel(type)];
                if(!old) guide_max(&b[ATN_ONE+i],pref);
                else for(int j=0;j<12;j++) if(e->is_equipped[j] && e->inventory[j]==old) guide_max(&b[ATN_ONE+j],.5f*pref);
            }
            int held=e->equipment[SLOT_HELD];
            int count=1; const int* ds=(const int*)ATTACK_BASIC;
            if(held && ITEMS[held].type==I_SWORD) {count=3;ds=(const int*)ATTACK_SWORD;}
            if(held && ITEMS[held].type==I_BOW) {count=12;ds=(const int*)ATTACK_BOW;}
            for(int k=0;k<4*count;k++) {
                int r=e->r+ds[2*k],c=e->c+ds[2*k+1];
                if(r<0||c<0||r>=env->height||c>=env->width) continue;
                int target=env->pids[map_offset(env,r,c)];
                if(target<env->num_agents) continue;
                Entity* enemy=get_entity(env,target);
                if(enemy->type==ENTITY_ENEMY && enemy->comb_lvl>=e->comb_lvl && enemy->comb_lvl<=e->comb_lvl+3 && e->hp>.6f*e->hp_max) guide_max(&b[ATN_ATTACK],w[2]);
            }
            for(int d=0;d<4;d++) {
                int r=e->r+DELTAS[d][0],c=e->c+DELTAS[d][1];
                if(r<0||c<0||r>=env->height||c>=env->width||!dest_check(env,r,c)) continue;
                int adr=map_offset(env,r,c),id=env->items[adr];
                if(!env->counts[adr]) guide_max(&b[d],w[1]);
                if(!free_slot||!id) continue;
                Item* it=&ITEMS[id];
                if(it->type==I_TOOL) guide_max(&b[d],w[6]);
                else if(held && ITEMS[held].type==I_TOOL && ITEMS[held].tier>=it->tier) {
                    float v=w[3]; if(it->type==I_ORE) guide_max(&v,w[5]);
                    if(it->type==I_WOOD||it->type==I_HILT) guide_max(&v,w[4]);
                    guide_max(&b[d],v);
                }
            }
        }
        if(!e->in_combat && free_slot && (e->ui_mode==MODE_PLAY||e->ui_mode==MODE_BUY_TIER||e->ui_mode==MODE_BUY_ITEM)) {
            for(int tier=1;tier<=env->tiers;tier++) for(int k=0;k<11;k++) {
                int id=I_N*(tier-1)+k+1; if(!guide_upgrade(e,id)) continue;
                ItemMarket* m=&env->market[id]; if(!m->stock) continue;
                MarketOffer* o=&m->offers[m->stock-1]; if(o->seller==pid||o->price>e->gold) continue;
                int duplicate=0;for(int j=0;j<12;j++) if(e->inventory[j]==id) duplicate=1;
                if(duplicate) continue;
                float v=w[7]*w[guide_channel(ITEMS[id].type)];
                if(e->ui_mode==MODE_PLAY) guide_max(&b[ATN_BUY],v);
                else if(e->ui_mode==MODE_BUY_TIER) guide_max(&b[ATN_ONE+tier-1],v);
                else if(e->market_tier==tier) guide_max(&b[ATN_ONE+k],v);
            }
        }
        if(!e->in_combat) for(int i=0;i<12;i++) if(guide_surplus(e,i)) {
            if(env->market[e->inventory[i]].stock>=MAX_MARKET_OFFERS) continue;
            if(e->ui_mode==MODE_PLAY) guide_max(&b[ATN_SELL],w[8]);
            else if(e->ui_mode==MODE_SELL_SELECT) guide_max(&b[ATN_ONE+i],w[8]);
            else if(e->ui_mode==MODE_SELL_PRICE && e->sell_idx==i) guide_max(&b[ATN_ONE+2],w[8]);
        }
        for(int a=0;a<26;a++) b[a]*=env->action_beta;
    }
}
#endif
