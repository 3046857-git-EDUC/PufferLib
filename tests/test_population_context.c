/* Isolated C test of production population aggregation AND shared runtime.
   Mock world avoids Raylib/CUDA dependency. */
#define _POSIX_C_SOURCE 200809L
#define PUFFERLIB_NMMO3_H
#include <assert.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <time.h>
typedef struct {
    int hp,hp_max,comb_lvl,prof_lvl,equipment_attack,equipment_defense,gold,r,c;
} Entity;
typedef struct {
    float strategy_failures,strategy_updates,strategy_decisions,llm_input_tokens,llm_output_tokens;
    float llm_cumulative_input_tokens,llm_cumulative_output_tokens;
} Log;
typedef struct MMO {
    struct PopulationSlot* population_slot;
    double population_events[9];
    unsigned long long population_steps,strategy_generation;
    int strategy_remaining,strategy_enabled,strategy_interval,strategy_pid,strategy_output_fd;
    int strategy_response_bytes,action_strategy_valid;
    char strategy_response[2048];
    unsigned long long llm_cumulative_input_tokens,llm_cumulative_output_tokens;
    float hal_preferences[9];
    int num_agents,num_enemies,tick,width,height,x_window,y_window;
    Entity *players,*enemies;
    short *pids;
    unsigned char *items,*counts;
    char *terrain;
    Log log;
} MMO;
static bool PASSABLE[16]={true,true,true,true,true,true,true,true};
#include "../ocean/nmmo3/strategy_runtime.c"

static void equal(double a, double b) {assert(fabs(a-b)<1e-6);}
int main(void) {
    Entity players[2]={{.hp=100,.hp_max=100,.r=0,.c=0,.comb_lvl=1},
                       {.hp=40,.hp_max=100,.r=1,.c=1,.comb_lvl=5,.prof_lvl=4,.equipment_attack=30,.equipment_defense=20,.gold=8}};
    Entity enemy={.hp=100};
    short pids[]={0,-1,-1,-1,1,2,-1,-1,-1};
    char terrain[9]={0,0,0,0,0,0,0,0,8};
    unsigned char items[9]={0,0,0,0,0,1,0,0,0},counts[9]={1,0,0,0,1,0,0,0,1};
    MMO a={.strategy_enabled=1,.strategy_interval=10,.num_agents=2,.num_enemies=1,
      .width=3,.height=3,.x_window=1,.y_window=1,.players=players,.enemies=&enemy,
      .pids=pids,.terrain=terrain,.items=items,.counts=counts,.tick=100};
    MMO b=a; b.tick=900; b.num_agents=1;
    nmmo3_strategy_init(&a); nmmo3_strategy_init(&b);
    assert(a.population_slot!=b.population_slot && !population_ready(population_slots));
    a.population_steps=10; b.population_steps=10;
    for(int i=0;i<9;i++) a.population_events[i]=i+1;
    b.population_events[1]=3; a.population_events[0]=-1;
    PopulationSnapshot sa,sb; population_snapshot(&a,&sa); population_snapshot(&b,&sb);
    equal(sa.health,1.4); equal(sa.min_health,.4); equal(sa.attack,30);
    assert(sa.nearby_enemies==1 && sa.nearby_resources==1);
    assert(sa.visited==2 && sa.passable==8 && sa.low_health==1);
    // A nonzero player changes summary without changing player zero.
    players[1].equipment_attack=50; population_snapshot(&a,&sa); equal(sa.attack,50);
    population_publish(a.population_slot,&sa); assert(!population_ready(population_slots));
    population_publish(b.population_slot,&sb); assert(population_ready(population_slots));
    PopulationContext ctx; assert(build_population_context(population_slots,&ctx)>0);
    assert(strstr(ctx.text,"\"num_agents\":3") && strstr(ctx.text,"\"agent_steps\":30"));
    puts(ctx.text); // Python verifies every channel and normalization.
    population_consume(population_slots); assert(!population_ready(population_slots));
    // Repeated snapshots accumulate interval samples until next request.
    population_publish(a.population_slot,&sa); population_publish(a.population_slot,&sa);
    assert(a.population_slot->snapshot.agent_steps==40);
    equal(a.population_slot->snapshot.events[1],4);
    // Shared strategy expires independently of absolute tick differences.
    strategy_generation=1; strategy_horizon=3; action_strategy_valid=1; strategy_preferences[1]=.9f;
    apply_strategy_preferences(&a); apply_strategy_preferences(&b);
    assert(a.strategy_remaining==3 && b.strategy_remaining==3);
    apply_strategy_preferences(&a); apply_strategy_preferences(&a); apply_strategy_preferences(&a);
    assert(!a.action_strategy_valid && b.action_strategy_valid && b.strategy_remaining==3);
    apply_strategy_preferences(&a); assert(!a.action_strategy_valid);
    apply_strategy_preferences(&b); assert(b.strategy_remaining==2);
    ++strategy_generation; strategy_horizon=2;
    apply_strategy_preferences(&a); apply_strategy_preferences(&b);
    assert(a.action_strategy_valid && b.action_strategy_valid);
    nmmo3_strategy_reset(&a); assert(!a.action_strategy_valid && b.action_strategy_valid);
    assert(!a.population_slot->fresh && a.population_steps==0);
    apply_strategy_preferences(&a); assert(!a.action_strategy_valid);
    record_strategy_failure(&b,"intentional test");
    apply_strategy_preferences(&a); assert(!a.action_strategy_valid && !b.action_strategy_valid);
    nmmo3_strategy_close(&a); nmmo3_strategy_close(&b); assert(!population_slots);
    MMO baseline={0}; nmmo3_strategy_init(&baseline);
    assert(!baseline.population_slot && !baseline.action_strategy_valid);
    nmmo3_strategy_close(&baseline);
    // Actual async request lifecycle using a local mock Python provider.
    a.population_slot=NULL; b.population_slot=NULL;
    a.population_steps=b.population_steps=0;
    a.strategy_interval=b.strategy_interval=1;
    memset(a.population_events,0,sizeof(a.population_events));
    memset(b.population_events,0,sizeof(b.population_events));
    nmmo3_strategy_init(&a); nmmo3_strategy_init(&b);
    a.population_events[1]=2; b.population_events[1]=1;
    assert(setenv("NMMO3_STRATEGY_PYTHON","python3",1)==0);
    assert(setenv("NMMO3_STRATEGY_SCRIPT","tests/mock_population_provider.py",1)==0);
    nmmo3_strategy_step(&a);
    assert(a.strategy_pid==-1 && b.strategy_pid==-1);
    nmmo3_strategy_step(&b);
    assert(a.strategy_pid==-1 && b.strategy_pid>0);
    nmmo3_strategy_step(&a); // must not launch a second child
    assert(a.strategy_pid==-1);
    struct timespec delay={.tv_nsec=1000000};
    for(int i=0;i<5000 && b.strategy_pid>0;i++) {
        nanosleep(&delay,NULL); nmmo3_strategy_step(&b);
    }
    assert(b.strategy_pid==-1 && b.action_strategy_valid);
    assert(b.strategy_remaining==3 && b.llm_cumulative_input_tokens==42);
    // Disable further publication to isolate shared adoption/expiry.
    a.strategy_interval=b.strategy_interval=0;
    population_consume(population_slots);
    nmmo3_strategy_step(&a);
    assert(a.action_strategy_valid && a.strategy_remaining==3);
    equal(a.hal_preferences[1],.75);
    nmmo3_strategy_close(&a); nmmo3_strategy_close(&b);
    return 0;
}
