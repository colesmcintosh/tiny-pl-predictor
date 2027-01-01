#include <string.h>
#include <math.h>
#include <stdlib.h>
typedef struct{const char*date,*home,*away;int hg,ag;}Match;
static int day(const char*d){int y=atoi(d),m=(atoi(d+5)+9)%12;y-=m/10;return 365*y+y/4-y/100+y/400+(m*306+5)/10+atoi(d+8);}
void predict(const Match*h,int n,const char*home,const char*away,double*p){
const char*nm[64];int T=0,hi[9999],ai[9999],ix[2]={-1,-1},td=day(h[n-1].date);
double wt[9999],lg[2]={0},lw=0,att[64],de[64],nu[64],dn[64],x[2],f[2],P[3]={0};
for(int i=0;i<n;i++){int id[2];const char*s[2]={h[i].home,h[i].away};
for(int k=0;k<2;k++){id[k]=-1;for(int t=0;t<T;t++)if(!strcmp(nm[t],s[k]))id[k]=t;if(id[k]<0){nm[T]=s[k];id[k]=T++;}}
hi[i]=id[0];ai[i]=id[1];wt[i]=exp((day(h[i].date)-td)*.00462);
lg[0]+=wt[i]*h[i].hg;lg[1]+=wt[i]*h[i].ag;lw+=wt[i];}
lg[0]/=lw;lg[1]/=lw;
for(int t=0;t<T;t++)de[t]=1;
for(int ps=0;ps<2;ps++){
for(int t=0;t<T;t++){nu[t]=1;dn[t]=1;}
for(int i=0;i<n;i++){int a=hi[i],b=ai[i],g[2]={h[i].hg,h[i].ag};
for(int k=0;k<2;k++){int t=k?b:a,o=k?a:b,gk=ps?g[1-k]:g[k];
nu[t]+=wt[i]*gk/lg[ps?1-k:k];dn[t]+=wt[i]*(ps?att[o]:de[o]);}}
for(int t=0;t<T;t++)(ps?de:att)[t]=nu[t]/dn[t];}
for(int t=0;t<T;t++){if(!strcmp(nm[t],home))ix[0]=t;if(!strcmp(nm[t],away))ix[1]=t;}
for(int k=0;k<2;k++){int t=ix[k],o=ix[1-k];x[k]=lg[k]*(t<0?1:att[t])*(o<0?1:de[o]);f[k]=exp(-x[k]);}
for(int i=0;i<11;i++){for(int j=0;j<11;j++){double q=f[0]*f[1];
if(i<2&&j<2)q*=1+(i?-1:x[0])*(j?-1:x[1])*(i+j<2?-1:1)*-.13*(i+j==2?-1:1);
P[i>j?0:i==j?1:2]+=q;f[1]*=x[1]/(j+1);}
f[1]=exp(-x[1]);f[0]*=x[0]/(i+1);}
for(int k=0;k<3;k++)p[k]=P[k];}
