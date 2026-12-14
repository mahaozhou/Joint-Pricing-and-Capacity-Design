// Two coupled continuous-time open FCFS networks. All times in service days.
// A potential patient's external serial number and visit index identify random draws.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <queue>
#include <stdexcept>
#include <vector>
using u64=std::uint64_t;
using std::array;
constexpr u64 c0=0x9e3779b97f4a7c15ULL;
static inline u64 mix(u64 x){
 x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
 x=(x^(x>>27))*0x94d049bb133111ebULL;
 return x^(x>>31);
}
static inline double uni(u64 seed,u64 serial,u64 index){
 // Each serial uses a disjoint 2^32-long block. Offsets 0-2 external, 3+2i/4+2i clinical.
 const u64 x=(serial<<32)+index;
 return ((mix(seed+c0*x)>>12)+0.5)*0x1p-52;
}
struct Setting{
 int warm,days,k[2];
 double demand[2],price[2],mu[2],c[2],p[6],x[3],W[2],U[3],fee[3],r;
 double end,lambda;
};
template<class T> void read(T &a){for(auto &x:a) if(!(std::cin>>x))throw std::runtime_error("parameter");}
struct Visit{
 double finish,enter;
 u64 id;
 int nth,orig,s;
 bool chosen;
 bool operator<(Visit const& a)const{return finish>a.finish;}
};
struct Arm{
 Setting const &z;
 bool see;u64 seed;
 int occ[2]{}, peak[2]{}, n0[2]{-1,-1},n1[2]{-1,-1};
 std::vector<double> freeAt[2];
 std::priority_queue<Visit> events;
 long long pending=0,ns=0,ne=0,cnt[3]{},done[3]{},vis[2]{},dep[2]{};
 long long reject=0,changes=0;
 double ep[3]{},busy[2]{},payments=0.,wEp=0.;
 bool observed=false;
 Arm(const Setting &input,bool visible,u64 key):z(input),see(visible),seed(key){
  for(int j=0;j<2;j++) freeAt[j].resize(z.k[j],0.);
 }
 void schedule(Visit v,double now){
  const int j=v.s==0?0:1;
  if(v.nth>1000000000)throw std::runtime_error("too many visits");
  auto &f=freeAt[j];
  auto next=std::min_element(f.begin(),f.end());
  double start=std::max(*next,now);
  double dur=-std::log(uni(seed,v.id,3+2*u64(v.nth)))/z.mu[j];
  v.finish=start+dur;
  *next=v.finish; ++occ[j];
  if(v.chosen){payments+=z.price[j];wEp+=start-now;}
  if(now>=z.warm && now<z.end){++vis[j];peak[j]=std::max(peak[j],occ[j]);}
  busy[j]+=std::max(0.,std::min(z.end,v.finish)-std::max(double(z.warm),start));
  events.push(v);
 }
 void advance(double now){
  while(!events.empty() && events.top().finish<=now){
   Visit a=events.top(); events.pop(); double t=a.finish;
   int j=a.s==0?0:1; --occ[j];
   if(occ[j]<0)throw std::runtime_error("negative occupancy");
   if(t>=z.warm && t<z.end)++dep[j];
   double r=uni(seed,a.id,4+2*u64(a.nth));
   const double pv=z.p[2*a.s],pf=z.p[2*a.s+1];
   if(r<pv+pf){
    a.s=(r<pv)?0:1; ++a.nth;
    schedule(a,t); // immediate feedback joins the back of the destination pool
   }else if(a.chosen){
    --pending; ++done[a.orig]; ep[a.orig]+=t-a.enter;
   }
  }
 }
 inline double util(int i)const{
  int j=i==0?0:1;
  double now=1./z.mu[j]+std::max(0,occ[j]-z.k[j]+1)/(z.k[j]*z.mu[j]);
  return z.U[i]+z.c[j]*(z.W[j]-now);
 }
 inline int decide(bool E,double u)const{
  if(!see){
   if(E)return u*z.demand[1]<z.x[2]?2:-1;
   double y=u*z.demand[0];
   return y<z.x[0]?0:(y<z.x[0]+z.x[1]?1:-1);
  }
  constexpr double tol=1e-10;
  if(E)return util(2)>=-tol?2:-1;
  const double v=util(0),f=util(1);
  if(std::max(v,f)<-tol)return -1;
  if(std::abs(v-f)>tol)return v>f?0:1;
  const double denom=z.x[0]+z.x[1];
  return u<(denom>0?z.x[0]/denom:0.5)?0:1;
 }
 int arrival(double t,u64 id,bool isE,double u){
  advance(t);
  int i=decide(isE,u);
  bool pick=t>=z.warm && t<z.end;
  if(pick){
   if(isE)++ne;else ++ns;
   if(i<0)++reject;else {++cnt[i];++pending;}
  }
  if(i>=0)schedule(Visit{0,t,id,0,i,i,pick},t);
  return i;
 }
 void boundary(int* save,double t){
  advance(t);
  save[0]=occ[0];save[1]=occ[1];
  if(long(occ[0]+occ[1])!=long(events.size()))throw std::runtime_error("state mismatch");
 }
 void output()const{
  long long total=0;
  double g=0.,t=0.;
  for(int i=0;i<3;i++){
   if(cnt[i]!=done[i])throw std::runtime_error("incomplete followup");
   total+=cnt[i];g+=cnt[i]*z.fee[i];t+=ep[i];
  }
  if(total+reject!=ns+ne || pending || total==0)throw std::runtime_error("cohort mismatch");
  for(int j=0;j<2;j++) if(n0[j]+vis[j]-dep[j]!=n1[j] || busy[j]>z.days*z.k[j]+1e-6)throw std::runtime_error("queue balance");
  const double d=z.days;
  std::cout<<','<<ns<<','<<ne<<','<<cnt[0]<<','<<cnt[1]<<','<<cnt[2]<<','<<reject
   <<','<<cnt[0]/d<<','<<cnt[1]/d<<','<<cnt[2]/d<<','<<(cnt[0]+cnt[1])/d
   <<','<<total/d<<','<<100.*cnt[0]/(cnt[0]+cnt[1])<<','<<100.*cnt[2]/ne
   <<','<<480.*t/total<<','<<480.*wEp/total<<',';
  if(cnt[2]>0)std::cout<<480.*ep[2]/cnt[2];
  std::cout<<','<<g/d<<','<<reject*z.r/d<<','<<(g-reject*z.r)/d<<','<<(payments-reject*z.r)/d;
  for(int j=0;j<2;j++)std::cout<<','<<busy[j]/(z.k[j]*d)<<','<<vis[j]/d<<','<<n0[j]<<','<<n1[j]<<','<<peak[j];
 }
};
int main(){
 std::ios::sync_with_stdio(false);std::cin.tie(nullptr);std::cout<<std::setprecision(17);
 int reps; Setting z{};
 if(!(std::cin>>reps>>z.warm>>z.days))return 2;
 read(z.k);read(z.demand);read(z.price);read(z.mu);read(z.c);read(z.p);read(z.x);read(z.W);read(z.U);read(z.fee);
 std::cin>>z.r;
 z.end=z.warm+z.days;z.lambda=z.demand[0]+z.demand[1];
 for(int r=0;r<reps;r++){
  int rep;u64 key; if(!(std::cin>>rep>>key))return 3;
  Arm A(z,false,key),C(z,true,key);
  bool warm=false,end=false;
  long long flip[4][4]{};
  double now=0;
  for(u64 serial=1;;++serial){
   if(serial>0xffffffffULL)throw std::runtime_error("stream exhausted");
   now+=-std::log(uni(key,serial,0))/z.lambda;
   if(!warm && now>=z.warm){
    A.boundary(A.n0,z.warm);C.boundary(C.n0,z.warm);warm=true;
   }
   if(!end && now>=z.end){
    A.boundary(A.n1,z.end);C.boundary(C.n1,z.end);end=true;
   }
   if(end && A.pending==0 && C.pending==0)break;
   bool isE=uni(key,serial,1)*z.lambda>=z.demand[0];double u=uni(key,serial,2);
   int a=A.arrival(now,serial,isE,u),b=C.arrival(now,serial,isE,u);
   if(warm && !end)++flip[a+1][b+1];
  }
  std::cout<<rep<<','<<key;
  A.output();C.output();
  for(auto &row:flip)for(auto x:row)std::cout<<','<<x;
  std::cout<<'\n'<<std::flush;
 }
}
