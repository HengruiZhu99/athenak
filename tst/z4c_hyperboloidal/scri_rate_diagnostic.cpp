// Copyright(C) 2026 AthenaK contributors. BSD-3-Clause; see LICENSE.
#include <cmath>
#include <iostream>
#include "z4c_hyperboloidal/scri_rate_diagnostic.hpp"
#include "z4c_hyperboloidal/central_z4c_configuration.hpp"
#include "z4c_hyperboloidal/units.hpp"
namespace h=z4c_hyperboloidal;
// L=units::length. Data carry their length weights (P, Theta, alpha, beta: -1), the
// finite-difference time step is step*L, and the tangent error is made dimensionless
// (chi and metric rates *L, shift rates *L^2), so the tolerances are those of L=1.
int main(){
 const double L=h::units::length;
 h::CentralZ4cConfiguration cfg;cfg.compact_slicing_end=.97;
 auto p=cfg.Resolve().gauge;p.outer_lapse_damping=.25;
 h::StationaryGaugeSource<Real> source{};source.alpha=1/L;
 double identity=0,tangent_error=0;
 for(double angle:{.2,.7,1.3}) {
  h::mapped::Point map{};map.x[0]=cos(angle);map.x[1]=sin(angle);
  h::CartesianChartJets j{};j[0].f=1.002;j[1].f=.003;j[2].f=.002;j[4].f=-.001;
  j[13].f=.002/L;j[14].f=-.001/L;
  for(int i=0;i<3;++i){j[18].d[i]=.07*map.x[i]/L;j[13].d[i]=.03*map.x[i]/L;}
  h::ExpandCartesianChart(j);
  auto physical=h::SphericalPolicy::Physical(map.x,j);auto g=h::Geometry(physical.metric);
  double Q=0;for(int a=0;a<3;++a)for(int b=0;b<3;++b)Q+=g.inverse[a][b]*map.x[a]*map.x[b];
  for(int a=0;a<3;++a){j[22+a].f=(1-sqrt(j[0].f*Q))*map.x[a]/L;j[22+a].d[a]=.03/L;}
  auto d=h::DiagnoseScriRate(map,.005,j,p,source,.5);
  identity=fmax(identity,fabs(d.lapse[10]));
  double values[2][11]{};const double step=1e-7;
  for(int side=0;side<2;++side){auto v=j;double eps=(side?1:-1)*step*L;
   for(int f=0;f<31;++f)if(h::CartesianIndependent(f))v[f].f+=eps*d.unprojected[f];
   h::ExpandCartesianChart(v);v[18].f=0;
   const auto u=h::SphericalPolicy::Physical(map.x,v);const auto geometry=h::Geometry(u.metric);
   double q=0;for(int a=0;a<3;++a)for(int b=0;b<3;++b)q+=geometry.inverse[a][b]*map.x[a]*map.x[b];
   for(int f=0;f<7;++f)values[side][f]=v[f].f;
   for(int a=0;a<3;++a)values[side][8+a]=-sqrt(v[0].f*q)*map.x[a]/L;
  }
  for(int f=0;f<11;++f)tangent_error=fmax(tangent_error,(f<8?L:L*L)*fabs((values[1][f]-values[0][f])/(2*step*L)-d.metric_rate[f]));
 }
 std::cout<<"lapse identity="<<identity<<" projection tangent finite difference="<<tangent_error<<'\n';
 if(identity>1e-11||tangent_error>2e-7)return 1;
}
