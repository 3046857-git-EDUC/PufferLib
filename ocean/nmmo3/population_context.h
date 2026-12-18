#ifndef NMMO3_POPULATION_CONTEXT_H
#define NMMO3_POPULATION_CONTEXT_H
#include "nmmo3.h"

/* One latest state snapshot and unconsumed interval event totals per environment.
 * All counters are sums; normalize only after combining the population. */
typedef struct {
    unsigned long long agents, alive, low_health, agent_steps;
    unsigned long long nearby_enemies, nearby_resources, visited, passable;
    int tick;
    double health, min_health, combat, profession, attack, defense, gold;
    double events[9];
} PopulationSnapshot;
typedef struct PopulationSlot {
    struct PopulationSlot* next;
    PopulationSnapshot snapshot;
    int fresh;
} PopulationSlot;
typedef struct { char text[4096]; } PopulationContext;

static void population_snapshot(MMO* e, PopulationSnapshot* s) {
    memset(s, 0, sizeof(*s));
    s->tick = e->tick;
    s->agents = e->num_agents;
    s->agent_steps = e->population_steps * (unsigned long long)e->num_agents;
    memcpy(s->events, e->population_events, sizeof(s->events));
    s->min_health = 1.0;
    for (int i=0; i<e->num_agents; ++i) {
        Entity* p=&e->players[i];
        double h=p->hp_max>0 ? fmax(0.,fmin(1.,(double)p->hp/p->hp_max)) : 0.;
        s->health+=h; s->min_health=fmin(s->min_health,h);
        s->low_health += h<.6;
        s->combat+=p->comb_lvl; s->profession+=p->prof_lvl;
        s->attack+=p->equipment_attack; s->defense+=p->equipment_defense;
        s->gold+=p->gold;
        if(p->hp<=0) continue;
        s->alive++;
        for(int r=p->r-e->y_window;r<=p->r+e->y_window;r++) {
            if(r<0 || r>=e->height) continue;
            for(int c=p->c-e->x_window;c<=p->c+e->x_window;c++) {
                if(c<0 || c>=e->width) continue;
                int adr=r*e->width+c, id=e->pids[adr];
                if(id>=e->num_agents && id-e->num_agents<e->num_enemies &&
                   e->enemies[id-e->num_agents].hp>0) ++s->nearby_enemies;
                if(e->items[adr]) ++s->nearby_resources;
            }
        }
    }
    // Match existing shared, persistent pioneer counters, including across resets.
    for(int r=0;r<e->height;r++) for(int c=0;c<e->width;c++) {
        int adr=r*e->width+c; unsigned int t=(unsigned char)e->terrain[adr];
        if(t>=16 || !PASSABLE[t]) continue;
        ++s->passable; s->visited+=e->counts[adr]!=0;
    }
}
static void population_publish(PopulationSlot* slot, const PopulationSnapshot* s) {
    PopulationSnapshot next=*s;
    next.agent_steps+=slot->snapshot.agent_steps;
    for(int i=0;i<9;i++) next.events[i]+=slot->snapshot.events[i];
    slot->snapshot=next;
    slot->fresh=1;
}
static int population_ready(PopulationSlot* slots) {
    if(!slots) return 0;
    for(PopulationSlot* p=slots;p;p=p->next) if(!p->fresh) return 0;
    return 1;
}
static void population_consume(PopulationSlot* slots) {
    for(PopulationSlot* p=slots;p;p=p->next) {
        p->fresh=0; p->snapshot.agent_steps=0;
        memset(p->snapshot.events,0,sizeof(p->snapshot.events));
    }
}
static int build_population_context(PopulationSlot* slots, PopulationContext* context) {
    if(!population_ready(slots)) return -1;
    PopulationSnapshot t={.min_health=1.0}; unsigned int worlds=0;
    int min_tick=INT_MAX;
    for(PopulationSlot* p=slots;p;p=p->next) {
        PopulationSnapshot* s=&p->snapshot; ++worlds;
#define POP_ADD(f) t.f+=s->f
        POP_ADD(agents); POP_ADD(alive); POP_ADD(low_health); POP_ADD(agent_steps);
        POP_ADD(nearby_enemies); POP_ADD(nearby_resources); POP_ADD(visited); POP_ADD(passable);
        POP_ADD(health); POP_ADD(combat); POP_ADD(profession); POP_ADD(attack); POP_ADD(defense); POP_ADD(gold);
#undef POP_ADD
        t.min_health=fmin(t.min_health,s->min_health);
        if(s->tick>t.tick) t.tick=s->tick;
        if(s->tick<min_tick) min_tick=s->tick;
        for(int i=0;i<9;i++) t.events[i]+=s->events[i];
    }
    if(!t.agents || !t.agent_steps) return -1;
    double a=t.agents, steps=t.agent_steps;
    double base=t.events[0]+t.events[2]+t.events[3]+t.events[4]+t.events[5]+t.events[7]+t.events[8];
    int n=snprintf(context->text,sizeof(context->text),
        "{\"tick\":%d,\"min_snapshot_tick\":%d,\"num_environments\":%u,"
        "\"num_agents\":%llu,\"alive_agents\":%llu,\"agent_steps\":%llu,"
        "\"mean_health_fraction\":%.9g,\"min_health_fraction\":%.9g,\"low_health_fraction\":%.9g,"
        "\"nearby_enemy_count\":%llu,\"nearby_resource_count\":%llu,"
        "\"mean_combat_level\":%.9g,\"mean_profession_level\":%.9g,"
        "\"mean_equipment_attack\":%.9g,\"mean_equipment_defense\":%.9g,\"mean_gold\":%.9g,"
        "\"visited_passable_tiles\":%llu,\"passable_tiles\":%llu,\"exploration_coverage\":%.9g,"
        "\"recent_base_return\":%.9g,\"recent_events\":{"
        "\"death\":%.9g,\"pioneer\":%.9g,\"combat_level\":%.9g,\"profession_level\":%.9g,"
        "\"attack_equipment\":%.9g,\"defense_equipment\":%.9g,\"tool_equipment\":%.9g,"
        "\"market_purchase\":%.9g,\"market_sale\":%.9g}}",
        t.tick,min_tick,worlds,t.agents,t.alive,t.agent_steps,
        t.health/a,t.min_health,t.low_health/a,t.nearby_enemies,t.nearby_resources,
        t.combat/a,t.profession/a,t.attack/a,t.defense/a,t.gold/a,t.visited,t.passable,
        t.passable?(double)t.visited/t.passable:0.,base/steps,
        t.events[0]/steps,t.events[1]/steps,t.events[2]/steps,t.events[3]/steps,t.events[4]/steps,
        t.events[5]/steps,t.events[6]/steps,t.events[7]/steps,t.events[8]/steps);
    return n>=0 && n<(int)sizeof(context->text)?n:-1;
}
#endif
