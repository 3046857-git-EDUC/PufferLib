/* Isolated unit test: mock world, actual action_guidance.h. */
#include <assert.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define I_HELM 1
#define I_LEGS 3
#define I_SWORD 4
#define I_BOW 5
#define I_TOOL 6
#define I_HERB 11
#define I_ORE 12
#define I_WOOD 13
#define I_HILT 14
#define I_N 17
#define SLOT_HELD 3
#define MODE_PLAY 0
#define MODE_BUY_TIER 1
#define MODE_BUY_ITEM 2
#define MODE_SELL_SELECT 3
#define MODE_SELL_PRICE 4
#define ATN_ONE 8
#define ATN_ATTACK 5
#define ATN_BUY 20
#define ATN_SELL 21
#define ENTITY_ENEMY 2
#define MAX_MARKET_OFFERS 10
typedef struct {int type,tier;} Item;
static Item ITEMS[100];
typedef struct {int seller,price;} MarketOffer;
typedef struct {int stock;MarketOffer offers[10];} ItemMarket;
typedef struct {int hp,hp_max,ui_mode,in_combat,inventory[12],is_equipped[12],equipment[5],r,c,comb_lvl,type,gold,market_tier,sell_idx;} Entity;
typedef struct {float* action_bias;float action_beta,hal_preferences[9];int strategy_enabled,action_strategy_valid,num_agents,height,width,tiers;Entity* players;int pids[9],counts[9],items[9];ItemMarket market[100];} MMO;
static int DELTAS[4][2]={{1,0},{-1,0},{0,1},{0,-1}};
static int ATTACK_BASIC[4][1][2]={{{1,0}},{{-1,0}},{{0,1}},{{0,-1}}};
static int ATTACK_SWORD[4][3][2],ATTACK_BOW[4][12][2];
static int map_offset(MMO* e,int r,int c){return r*e->width+c;}
static int dest_check(MMO* e,int r,int c){return e->pids[map_offset(e,r,c)]<0;}
static Entity* get_entity(MMO* e,int pid){return &e->players[pid];}
static int get_free_inventory_idx(MMO* e,int pid){for(int i=0;i<12;i++)if(!e->players[pid].inventory[i])return i;return -1;}
static float tier_level(float t){return 8*powf(2,t-1);}
#include "../ocean/nmmo3/action_guidance.h"
int main(void){
 float b[26]; Entity player={.hp=40,.hp_max=100,.r=1,.c=1};
 MMO e={.action_bias=b,.action_beta=.5,.strategy_enabled=1,.num_agents=1,.height=3,.width=3,.tiers=2,.players=&player};
 for(int i=0;i<9;i++)e.pids[i]=-1;
 ITEMS[4]=(Item){I_SWORD,1}; ITEMS[21]=(Item){I_SWORD,2}; ITEMS[11]=(Item){I_HERB,1};
 player.inventory[0]=4;player.inventory[1]=11;e.hal_preferences[0]=1;e.hal_preferences[4]=1;
 nmmo3_compute_action_bias(&e);for(int i=0;i<26;i++)assert(b[i]==0);
 e.action_strategy_valid=1;nmmo3_compute_action_bias(&e);assert(b[8]==.5f&&b[9]==.5f);
 player.in_combat=1;nmmo3_compute_action_bias(&e);assert(b[8]==0&&b[9]==.5f);
 player.in_combat=0;player.equipment[3]=4;player.is_equipped[0]=1;player.inventory[2]=21;
 nmmo3_compute_action_bias(&e);assert(b[8]==.25f&&b[10]==0);
 player.ui_mode=MODE_BUY_ITEM;nmmo3_compute_action_bias(&e);assert(b[8]==0&&b[9]==0);
 player.ui_mode=MODE_PLAY; memset(e.hal_preferences,0,sizeof(e.hal_preferences));
 e.hal_preferences[1]=.8f; e.counts[7]=1; e.pids[5]=0;
 nmmo3_compute_action_bias(&e);
 assert(b[0]==0 && b[2]==0 && fabsf(b[1]-.4f)<1e-6 && fabsf(b[3]-.4f)<1e-6);
 e.action_beta=0;nmmo3_compute_action_bias(&e);for(int i=0;i<26;i++)assert(b[i]==0);
 return 0;
}
