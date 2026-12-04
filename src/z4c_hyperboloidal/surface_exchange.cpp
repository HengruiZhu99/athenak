//========================================================================================
// AthenaK astrophysical plasma code
// Copyright(C) 2026 AthenaK contributors
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file surface_exchange.cpp
//! \brief Native block-owned scri derivatives, projection and normal compatibility.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "mesh/mesh.hpp"
#include "z4c_hyperboloidal/mapped_halo.hpp"
#include "z4c_hyperboloidal/point_rhs.hpp"
#include "z4c_hyperboloidal/scri_reconstruction.hpp"
#include "z4c_hyperboloidal/surface_exchange.hpp"
#include "z4c_hyperboloidal/units.hpp"

namespace z4c_hyperboloidal {
namespace {
using J=mapped::Jet;
using Key=std::tuple<bool,int,int,int,int>;
struct HostTerm {bool boundary; bvals::DonorPoint point; J weight;};

template<class T>
void Upload(DvceArray1D<T> &view,const std::vector<T> &values) {
  Kokkos::realloc(view,values.size());
  auto host=Kokkos::create_mirror_view(view);
  for (size_t i=0;i<values.size();++i)host(i)=values[i];
  Kokkos::deep_copy(view,host);
}

std::vector<WeightedDonor> SurfaceDonors(const NativeDonorSelector &selector,
                                        const Real x[3]) {
  const int gid=selector.Owner(x),n=selector.Cells();
  if (gid<0 || !selector.Map(gid).outer_surface)
    throw std::runtime_error("Scri angular donor is not an outer native leaf");
  Real q[3]; selector.Map(gid).Inverse(x,q);
  int first[2];Real weights[2][6];
  for (int a=0;a<2;++a) {
    const Real t=n*q[a+1]-.5;
    first[a]=std::clamp(int(std::floor(t))-2,0,n-6);
    for (int i=0;i<6;++i) {
      weights[a][i]=1;
      for (int j=0;j<6;++j)if (i!=j)
        weights[a][i]*=(t-first[a]-j)/Real(i-j);
    }
  }
  std::vector<WeightedDonor> out;
  for (int k=0;k<6;++k)for (int j=0;j<6;++j)
    out.push_back({{gid,first[1]+k,first[0]+j,0},weights[0][j]*weights[1][k]});
  return out;
}

// Preserve insertion and summation order of the reference tensor rows. The map
// only finds a previously encountered donor; it does not sort the row itself.
void Add(std::vector<HostTerm> &terms,std::map<Key,size_t> &positions,
         bool boundary,const bvals::DonorPoint &point,const J &source,Real weight) {
  if (weight==0)return;
  const auto key=std::make_tuple(boundary,point.gid,point.k,point.j,point.i);
  const auto inserted=positions.emplace(key,terms.size());
  if (inserted.second)terms.push_back({boundary,point,{}});
  auto &term=terms[inserted.first->second].weight;
  term.f+=weight*source.f;
  for (int a=0;a<3;++a) {
    term.d[a]+=weight*source.d[a];
    for (int b=0;b<3;++b)term.h[a][b]+=weight*source.h[a][b];
  }
}

bool Nonzero(const J &w) {
  if (w.f!=0)return true;
  for (int a=0;a<3;++a) {
    if (w.d[a]!=0)return true;
    for (int b=0;b<3;++b)if (w.h[a][b]!=0)return true;
  }
  return false;
}

std::vector<HostTerm> BuildRow(const NativeDonorSelector &selector,int gid,
    int i,int j,int k,bool boundary_row,int angular) {
  const int n=selector.Cells(),origin=selector.Origin();
  const auto &map=selector.Map(gid);
  const Real q[3]={boundary_row ? 1 : (i+map.node_offset[0])/n,
                  (j+.5)/n,(k+.5)/n};
  const auto geometry=map.Geometry(q);
  const int first[3]={n-6,j-angular/2,k-angular/2},width[3]={7,angular,angular};
  Real nodes[3][7]{};
  for (int a=0;a<3;++a)for (int b=0;b<width[a];++b)
    nodes[a][b]=(a==0 && b==6) ? 1 : (first[a]+b+map.node_offset[a])/n;
  std::vector<HostTerm> terms;
  std::map<Key,size_t> positions;
  if (boundary_row) {
    const bvals::DonorPoint anchor{gid,k,j,0};
    terms.push_back({true,anchor,{}});
    positions.emplace(Key{true,gid,k,j,0},0);
  }
  for (int c=0;c<angular;++c)for (int b=0;b<angular;++b)for (int a=0;a<7;++a) {
    const auto w=EndpointWeight(geometry,q,nodes,width,a,b,c);
    if (!Nonzero(w))continue;
    const int aj=first[1]+b,ak=first[2]+c;const bool edge=a==6;
    if ((!boundary_row && !edge) || (aj>=0 && aj<n && ak>=0 && ak<n)) {
      const bvals::DonorPoint point=edge ? bvals::DonorPoint{gid,ak,aj,0}
          : bvals::DonorPoint{gid,origin+ak,origin+aj,origin+first[0]+a};
      Add(terms,positions,edge,point,w,1);
    } else {
      const Real local[3]={edge ? 1 : (first[0]+a+map.node_offset[0])/n,
                           (aj+.5)/n,(ak+.5)/n};
      Real x[3];map.Forward(local,x);
      const auto donors=edge ? SurfaceDonors(selector,x) : selector.Interpolate(x,6);
      for (const auto &donor:donors)Add(terms,positions,edge,donor.point,w,donor.weight);
    }
  }
  return terms;
}
// Common to the four normal cases and the final corrected surface RHS.
KOKKOS_INLINE_FUNCTION void PrepareSurfacePoint(
    const CartesianChartJets &samples, const mapped::Point &map,
    const CartesianChartJets &reference,
    const HyperbolicShiftParameters<Real> &parameters, CartesianChartJets &restored,
    SpatialGeometry<Real> &metric_out, SpatialGeometry<Real> &penrose,
    SurfacePoleCache &stage_pole, bool evolve_all) {
  metric_out = SpatialGeometry<Real>{};
  penrose = SpatialGeometry<Real>{};
  auto jets = samples;
  if (!SphericalPolicy::Restore(map.x, jets, reference, {}, nullptr, evolve_all)) return;
  const auto u = SphericalPolicy::Physical(map.x, jets);
  if (!(u.chi.value > 0 && u.alpha.value > 0 && Kokkos::isfinite(u.chi.value) &&
        Kokkos::isfinite(u.alpha.value))) return;
  restored = jets;
  const auto metric = Geometry(u.metric);
  metric_out = metric;
  penrose = RescaleGeometry(u.metric, metric, u.chi);
  auto o = parameters.profile.At(map.x);
  o.omega = 0;
  SetStationaryOmegaNormal(u.alpha.value, u.beta.value, u.alpha.d, u.beta.d, o);
  stage_pole.lapse_normal = SurfaceLapseNormal(u, o, map.x);
  stage_pole.pole = TensorPoleNormalJet(u, o, map.x, map.x, parameters.kappa1,
      parameters.kappa2, 1., parameters.outer_lapse_damping / units::length, true, true);
}
}  // namespace

SurfaceExchange::SurfaceExchange(MeshBlockPack *pack,Z4cHyperboloidal *module,
                                 bool endpoint_only)
    :pack_(pack),module_(module),endpoint_only_(endpoint_only) {Rebuild();}

void SurfaceExchange::Rebuild() {
  auto &p=*module_;
  ready_=false;
  correction_jets_ready_=false;
  const int n=p.n[0];
  std::vector<int> fields;
  std::vector<bvals::DonorPoint> bulk_requests,edge_requests;
  std::vector<Row> rows,radial_rows;
  std::vector<Term> terms;
  std::vector<RadialTerm> radial_terms;
  std::vector<int> radial_index(p.npoints,-1);
  std::vector<int> radial_points;
  std::vector<Real> spacing(p.nfaces),gap(p.nfaces);
  int failed=0;std::string reason;
  try {
    NativeDonorSelector selector(*pack_->pmesh,p.origin,p.activity);
  for (int f=0;f<Fields::count;++f) {
    fields_.index[f]=-1;
    if (p.independent.Has(f)) {fields_.index[f]=fields.size();fields.push_back(f);}
  }
  for (int face=0;face<p.nfaces;++face) {
    const int gid=pack_->GlobalId(p.face_blocks.h_view(face));
    const auto &map=selector.Map(gid);
    spacing[face]=(map.outer_radius-map.inner_radius)*(map.hi[0]-map.lo[0])/n;
    gap[face]=1-map.node_offset[0];
    if (!(spacing[face]>0 && gap[face]>0))
      throw std::runtime_error("Invalid native scri radial spacing");
  }
  for (int point=0;point<p.nsurface_points;++point) {
    const auto c=p.surface_points.h_view(point);
    const int gid=pack_->GlobalId(p.face_blocks.h_view(c.face));
    const auto &map=selector.Map(gid);
    const Real q[3]={1,(c.j+.5)/n,(c.k+.5)/n};
    const auto geometry=map.Geometry(q);const Real r=SphericalPolicy::Radius(geometry.x);
    Real inverse=0;
    for (int a=0;a<3;++a)inverse+=geometry.J[0][a]*geometry.x[a]/r;
    Row row{static_cast<int>(terms.size()),0,1/(inverse*n)};
    for (const auto &term:BuildRow(selector,gid,n,c.j,c.k,true,p.angular_stencil_points)) {
      auto &requests=term.boundary ? edge_requests : bulk_requests;
      terms.push_back({static_cast<int>(requests.size()),term.boundary,term.weight});
      requests.push_back(term.point);
    }
    row.end=terms.size();rows.push_back(row);
  }
  for (int point=0;!endpoint_only_ && point<p.npoints;++point) {
    const auto c=p.points.h_view(point);const int face=p.block_faces.h_view(c.m);
    if (face<0 || c.i-p.origin<n-3)continue;
    const int gid=pack_->GlobalId(c.m);
    Row row{static_cast<int>(radial_terms.size()),0,spacing[face]};
    for (const auto &term:BuildRow(selector,gid,c.i-p.origin,c.j-p.origin,
                                  c.k-p.origin,false,p.angular_stencil_points)) {
      int ordinal=-1;
      if (term.boundary) {
        ordinal=edge_requests.size();edge_requests.push_back(term.point);
      }
      radial_terms.push_back({ordinal,term.boundary,
          {c.m,term.point.k,term.point.j,term.point.i},term.weight});
    }
    row.end=radial_terms.size();radial_index[point]=radial_rows.size();
    radial_rows.push_back(row);
    radial_points.push_back(point);
  }
  } catch (const std::exception &error) {
    failed=1;reason=error.what();
  }
  // A geometry failure can occur only on the rank owning a particular outer
  // patch. Report it collectively before any peer enters transport metadata.
  int any_failed=failed;
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(&failed,&any_failed,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
#endif
  if (any_failed)throw std::runtime_error(failed ? "Scri plan: "+reason
      : "Scri plan construction failed on another rank");
  bulk_exchange_.Rebuild(pack_,bulk_requests,fields);
  surface_exchange_.Rebuild(pack_,edge_requests,fields);
  for (auto &term:terms)term.ordinal=(term.boundary ? surface_exchange_
      : bulk_exchange_).RequestOrdinals()[term.ordinal];
  for (auto &term:radial_terms)if (term.boundary)
    term.ordinal=surface_exchange_.RequestOrdinals()[term.ordinal];
  Upload(rows_,rows);Upload(terms_,terms);Upload(radial_rows_,radial_rows);
  Upload(radial_terms_,radial_terms);Upload(radial_index_,radial_index);
  Upload(radial_points_,radial_points);Upload(radial_fields_,fields);
  Kokkos::realloc(radial_jets_,radial_rows.size(),fields.size());
  Upload(face_spacing_,spacing);Upload(face_gap_,gap);
  Kokkos::realloc(sampled_,p.nsurface_points);
  Kokkos::realloc(restored_, p.nsurface_points);
  Kokkos::realloc(stage_pole_, p.nsurface_points);
  Kokkos::realloc(normal_cases_,p.nsurface_points,4);
  Kokkos::realloc(metric_geometry_,p.nsurface_points);
  Kokkos::realloc(penrose_geometry_,p.nsurface_points);
  if (p.host_surface_geometry.extent(0)) {
    host_samples_ = Kokkos::create_mirror_view(HostMemSpace(), sampled_);
    host_restored_ = Kokkos::create_mirror_view(HostMemSpace(), restored_);
    host_metric_ = Kokkos::create_mirror_view(HostMemSpace(), metric_geometry_);
    host_penrose_ = Kokkos::create_mirror_view(HostMemSpace(), penrose_geometry_);
    host_pole_ = Kokkos::create_mirror_view(HostMemSpace(), stage_pole_);
  } else {
    host_samples_ = HostArray1D<CartesianChartJets>();
    host_restored_ = HostArray1D<CartesianChartJets>();
    host_metric_ = HostArray1D<SpatialGeometry<Real>>();
    host_penrose_ = HostArray1D<SpatialGeometry<Real>>();
    host_pole_ = HostArray1D<SurfacePoleCache>();
  }
  const int corrections=3;
  Kokkos::realloc(correction_,p.nfaces,corrections,n,n);
  Kokkos::realloc(correction_jets_,p.nfaces,corrections,n,n);
  row_spacing_.clear();
  if (host_samples_.extent(0)) {
    host_correction_jets_ = Kokkos::create_mirror_view(HostMemSpace(), correction_jets_);
    host_rhs_ = Kokkos::create_mirror_view(HostMemSpace(), p.s_rhs);
    host_face_spacing_ = spacing.at(0);
    host_face_gap_ = gap.at(0);
    row_spacing_.reserve(rows.size());
    for (const auto &row : rows) row_spacing_.push_back(row.spacing);
  } else {
    host_correction_jets_ = HostArray4D<mapped::Jet>();
    host_rhs_ = HostArray4D<Real>();
  }
  Kokkos::realloc(correction_weights_,p.nfaces>0 ? n : 0,n,36);
  const auto weights=correction_weights_;
  Kokkos::parallel_for("hyperboloidal normal correction weights",
    Kokkos::RangePolicy<>(0,p.nfaces>0 ? n*n : 0),KOKKOS_LAMBDA(int point) {
      const int j=point%n,k=point/n;
      const int first[2]={j-2<0 ? 0 : (j-2>n-6 ? n-6 : j-2),
                          k-2<0 ? 0 : (k-2>n-6 ? n-6 : k-2)};
      const Real q[2]={(j+.5)/n,(k+.5)/n};
      mapped::Jet basis[2][6];
      for (int A=0;A<2;++A)for (int i=0;i<6;++i) {
        basis[A][i]=mapped::Jet(1);
        for (int l=0;l<6;++l)if (l!=i)
          basis[A][i]=basis[A][i]*(mapped::Jet::Variable(q[A],A+1)
              -mapped::Jet((first[A]+l+.5)/n))/mapped::Jet(Real(i-l)/n);
      }
      for (int v=0;v<6;++v)for (int u=0;u<6;++u)
        weights(k,j,6*v+u)=basis[0][u]*basis[1][v];
    });
  Kokkos::realloc(surface_staging_,endpoint_only_ ? 0 : p.nblocks,Fields::count,n,n,1);
  Kokkos::deep_copy(surface_staging_,std::numeric_limits<Real>::quiet_NaN());
  Kokkos::deep_copy(correction_,std::numeric_limits<Real>::quiet_NaN());
  ready_=true;
}

void SurfaceExchange::CheckReady() const {
  if (!ready_)throw std::logic_error("Scri plan has not been built successfully");
}

TaskStatus SurfaceExchange::Project() {
  const auto active=module_->active_blocks;
  const auto active_faces=module_->face_blocks.d_view;
  const auto active_points=module_->surface_points.d_view;

  CheckReady();
  auto &p=*module_;const auto points=p.surface_points.d_view;
  const auto owners=p.face_blocks.d_view;const auto maps=p.surface_geometry;
  const auto state=p.u0;const auto edge=p.s0;const auto gap=face_gap_;
  const int n=p.n[0],origin=p.origin;
  const bool evolve_all=p.independent.all;
  int invalid=0;
  Kokkos::parallel_reduce("hyperboloidal local scri trace",
    Kokkos::RangePolicy<>(0,p.nsurface_points),KOKKOS_LAMBDA(int point,int &bad) {
      if(active.extent(0) && !active(active_faces(active_points(point).face)))return;
      const auto c=points(point);const int m=owners(c.face);
      std::array<Real, Fields::count> values{};
      for (int f = 0; f < Fields::count; ++f) values[f] = edge(c.face, f, c.k, c.j);
      const auto map = maps(point);
      const auto *x = map.x;
      Real inverse[3][3];
      if (!CloseAlgebraicConstraints(values, inverse, evolve_all) || !(values[0] > 0)) {
        ++bad;
        return;
      }
      Real Q=0;
      for (int a=0;a<3;++a)for (int b=0;b<3;++b)
        Q+=inverse[a][b]*x[a]*x[b];
      if (!(Q>0)) {++bad;return;}
      const Real speed = sqrt(values[0] * Q);
      // alpha=1/L and beta=-speed*x/L at scri; the stored slots subtract the
      // reference lapse (1+r^2)/(2L) and shift -x/L, L=units::length.
      values[18] = 0;
      for (int a=0;a<3;++a) {
        values[22+a] = (1-speed)*x[a]/units::length;
        values[28+a] = 0;
        Real C=0;
        for (int k=0;k<5;++k) {
          Real weight=1;
          for (int l=0;l<5;++l)if (k!=l)weight*=(4+gap(c.face)-l)/Real(k-l);
          C+=weight*(state(m,25+a,origin+c.k,origin+c.j,origin+n-5+k)
                     -state(m,15+a,origin+c.k,origin+c.j,origin+n-5+k));
        }
        values[25+a]=values[15+a]+C;
      }
      for (int f=0;f<Fields::count;++f) {
        edge(c.face,f,c.k,c.j)=values[f];
        if (!Kokkos::isfinite(values[f]))++bad;
      }
    },invalid);
  if (invalid)throw std::runtime_error("Invalid block-owned scri projection");
  return TaskStatus::complete;
}

TaskStatus SurfaceExchange::StartReceives() {
  CheckReady();
  bulk_exchange_.StartReceives();surface_exchange_.StartReceives();
  return TaskStatus::complete;
}
TaskStatus SurfaceExchange::PackAndSend() {
  CheckReady();
  auto &p=*module_;const auto points=p.surface_points.d_view;
  const auto owners=p.face_blocks.d_view;const auto edge=p.s0;
  const auto reference=p.surface_reference;const auto staging=surface_staging_;
  const auto ind=p.independent;
  Kokkos::parallel_for("hyperboloidal local scri residual",
    Kokkos::RangePolicy<>(0,p.nsurface_points),KOKKOS_LAMBDA(int point) {
      const auto c=points(point);const int m=owners(c.face);
      for (int f=0;f<Fields::count;++f)
        staging(m,f,c.k,c.j,0)=ind.Has(f)
            ? edge(c.face,f,c.k,c.j)-reference(point)[f].f : 0;
    });
  bulk_exchange_.PackAndSend(p.residual);surface_exchange_.PackAndSend(staging);
  return TaskStatus::complete;
}
TaskStatus SurfaceExchange::Receive() {
  CheckReady();
  const auto bulk=bulk_exchange_.Receive(),edge=surface_exchange_.Receive();
  return bulk==TaskStatus::complete && edge==TaskStatus::complete
      ? TaskStatus::complete : TaskStatus::incomplete;
}
TaskStatus SurfaceExchange::Sample() {
  return Sample(bulk_exchange_.Values(),surface_exchange_.Values());
}

TaskStatus SurfaceExchange::Sample(bvals::MappedExchange::ConstValues bulk,
                                   bvals::MappedExchange::ConstValues edge) {
  const auto active=module_->active_blocks;
  const auto active_faces=module_->face_blocks.d_view;
  const auto active_points=module_->surface_points.d_view;

  CheckReady();
  correction_jets_ready_=false;
  const auto rows=rows_;const auto terms=terms_;const auto output=sampled_;
  const auto slots=fields_;
  Kokkos::parallel_for("hyperboloidal scri residual jets",
    Kokkos::RangePolicy<>(0,module_->nsurface_points*Fields::count),KOKKOS_LAMBDA(int task) {
      const int point=task/Fields::count,f=task%Fields::count;
      if(active.extent(0) && !active(active_faces(active_points(point).face)))return;
      J value;
      if (slots.index[f]>=0) {
        const auto row=rows(point);const auto first=terms(row.begin);
        const int slot=slots.index[f];
        const Real anchor=first.boundary ? edge(first.ordinal,slot) : bulk(first.ordinal,slot);
        value.f=anchor;
        for (int t=row.begin;t<row.end;++t) {
          const auto term=terms(t);
          const Real delta=(term.boundary ? edge(term.ordinal,slot)
              : bulk(term.ordinal,slot))-anchor;
          value.f+=term.weight.f*delta;
          for (int a=0;a<3;++a) {
            value.d[a]+=term.weight.d[a]*delta;
            for (int b=0;b<3;++b)value.h[a][b]+=term.weight.h[a][b]*delta;
          }
        }
      }
      output(point)[f]=value;
    });
  return TaskStatus::complete;
}

void SurfaceExchange::PrepareHostGeometry() {
  const auto &p = *module_;
  // Only an entire active face is eligible. The rank may have other active
  // blocks while its sole face is inactive.
  if (p.active_blocks.extent(0)) {
    int enabled = 0;
    Kokkos::deep_copy(enabled, Kokkos::subview(p.active_blocks, p.face_blocks.h_view(0)));
    if (!enabled) return;
  }
  Kokkos::deep_copy(host_samples_, sampled_);
  for (int i = 0; i < p.nsurface_points; ++i) {
    PrepareSurfacePoint(host_samples_(i), p.host_surface_geometry(i),
                        p.host_surface_reference(i), p.parameters, host_restored_(i),
                        host_metric_(i), host_penrose_(i), host_pole_(i),
                        p.independent.all);
  }
  Kokkos::deep_copy(restored_, host_restored_);
  Kokkos::deep_copy(metric_geometry_, host_metric_);
  Kokkos::deep_copy(penrose_geometry_, host_penrose_);
  Kokkos::deep_copy(stage_pole_, host_pole_);
}

TaskStatus SurfaceExchange::Solve() {
  const auto active=module_->active_blocks;
  const auto active_faces=module_->face_blocks.d_view;
  const auto active_points=module_->surface_points.d_view;

  CheckReady();
  correction_jets_ready_=false;
  auto &p=*module_;const auto samples=sampled_;const auto maps=p.surface_geometry;
  const bool evolve_all=p.independent.all;
  const auto restored = restored_;
  const auto stage_pole = stage_pole_;
  const auto reference=p.surface_reference;const auto rows=rows_;
  const auto points=p.surface_points.d_view;const auto correction=correction_;
  const auto parameters=p.parameters;const auto source=p.boundary_source;
  // Separate scratch belongs to this plan, including diagnostic-only plans.
  // Every case overwrites its record before the elimination reads it.
  const auto cases=normal_cases_;
  const auto metric_geometry=metric_geometry_,penrose_geometry=penrose_geometry_;
  // Metric and chi jets are unchanged by all four normal cases and the final
  // shift correction. Refresh their geometry from this stage's samples once.
  if (host_samples_.extent(0)) {
    PrepareHostGeometry();
  } else {
    auto geometry_policy = Kokkos::RangePolicy<>(0, p.nsurface_points);
    geometry_policy.set_chunk_size(16);
    Kokkos::parallel_for(
        "hyperboloidal shared surface geometry", geometry_policy,
        KOKKOS_LAMBDA(int point) {
          if (active.extent(0) && !active(active_faces(active_points(point).face)))
            return;
          PrepareSurfacePoint(samples(point), maps(point), reference(point), parameters,
                              restored(point), metric_geometry(point),
                              penrose_geometry(point), stage_pole(point), evolve_all);
        });
  }
  const Real penalty=p.penalty;int invalid=0;
  auto case_policy=Kokkos::RangePolicy<>(0,4*p.nsurface_points);
#ifdef KOKKOS_ENABLE_SYCL
  // Use the validated legacy normal-case group size; elimination is separate.
  case_policy.set_chunk_size(32);
#endif
  Kokkos::parallel_for("hyperboloidal independent normal cases",
    case_policy,KOKKOS_LAMBDA(int task) {
      const int point=task/4,which=task%4;
      if(active.extent(0) && !active(active_faces(active_points(point).face)))return;
      cases(point,which)=NormalCase{};
      if (!metric_geometry(point).valid || !penrose_geometry(point).valid) return;
      auto jets = restored(point);
      const auto map = maps(point);
      // Unit change of the normal derivative of one shift component (weight -1, so
      // one inverse unit of mass). The defect is affine in it; the solved
      // correction therefore has weight -1 and the matrix below weight -1.
      if (which>0)
        for (int a=0;a<3;++a)jets[21+which].d[a]+=map.x[a];
      const auto result = EvaluateScriPoint(
          map, rows(point).spacing, jets, parameters, source, penalty,
          &metric_geometry(point), &penrose_geometry(point), &stage_pole(point));
      if (!result.valid)return;
      for (int a=0;a<3;++a)cases(point,which).defect[a]=result.defect[a];
      cases(point,which).valid=true;
    });
  Kokkos::parallel_reduce("hyperboloidal local normal compatibility",
    Kokkos::RangePolicy<>(0,p.nsurface_points),KOKKOS_LAMBDA(int point,int &bad) {
      if(active.extent(0) && !active(active_faces(active_points(point).face)))return;
      const auto c=points(point);
      for (int which=0;which<4;++which)
        if (!cases(point,which).valid) {++bad;return;}
      Real matrix[3][4]{};
      for (int a=0;a<3;++a)matrix[a][3]=-cases(point,0).defect[a];
      for (int b=0;b<3;++b)
        for (int a=0;a<3;++a)
          matrix[a][b]=cases(point,b+1).defect[a]-cases(point,0).defect[a];
      for (int col=0;col<3;++col) {
        int pivot=col;
        for (int row=col+1;row<3;++row)
          if (fabs(matrix[row][col])>fabs(matrix[pivot][col]))pivot=row;
        for (int k=col;k<4;++k) {
          const Real value=matrix[col][k];matrix[col][k]=matrix[pivot][k];
          matrix[pivot][k]=value;
        }
        if (!(fabs(matrix[col][col])>=1e-12/units::length)) {++bad;return;}
        const Real scale=matrix[col][col];
        for (int k=col;k<4;++k)matrix[col][k]/=scale;
        for (int row=0;row<3;++row)if (row!=col) {
          const Real multiple=matrix[row][col];
          for (int k=col;k<4;++k)matrix[row][k]-=multiple*matrix[col][k];
        }
      }
      for (int a=0;a<3;++a) {
        correction(c.face,a,c.k,c.j)=matrix[a][3];
        if (!Kokkos::isfinite(matrix[a][3]))++bad;
      }
    },invalid);
  if (invalid)throw std::runtime_error("Invalid block-owned normal compatibility solve");
  // The angular polynomial is shared by scri and the last two radial layers.
  // Its lift still uses each consumer's own map, spacing and endpoint gap.
  const auto weights=correction_weights_;const auto output=correction_jets_;
  const int n=p.n[0];
  const int corrections=3;
  auto correction_policy=Kokkos::RangePolicy<>(0,corrections*p.nsurface_points);
#ifdef KOKKOS_ENABLE_SYCL
  // Batch the independent angular jets across smaller SYCL workgroups.
  correction_policy.set_chunk_size(32);
#endif
  Kokkos::parallel_for("hyperboloidal shared normal correction jets",
    correction_policy,KOKKOS_LAMBDA(int task) {
      const int point=task/corrections,axis=task%corrections;
      if(active.extent(0) && !active(active_faces(active_points(point).face)))return;
      const auto c=points(point);
      const int first_j=c.j-2<0 ? 0 : (c.j-2>n-6 ? n-6 : c.j-2);
      const int first_k=c.k-2<0 ? 0 : (c.k-2>n-6 ? n-6 : c.k-2);
      mapped::Jet logical;
      for (int v=0;v<6;++v)for (int u=0;u<6;++u)
        logical=logical+weights(c.k,c.j,6*v+u)
            *mapped::Jet(correction(c.face,axis,first_k+v,first_j+u));
      output(c.face,axis,c.k,c.j)=logical;
    });
  correction_jets_ready_=true;
  return TaskStatus::complete;
}

bool SurfaceExchange::PrepareHostRates() {
  if (!host_samples_.extent(0) || !correction_jets_ready_) return false;
  const auto &p = *module_;
  if (p.active_blocks.extent(0)) {
    int enabled = 0;
    Kokkos::deep_copy(enabled, Kokkos::subview(p.active_blocks, p.face_blocks.h_view(0)));
    if (!enabled) return false;
  }
  Kokkos::deep_copy(host_correction_jets_, correction_jets_);
  return true;
}

TaskStatus SurfaceExchange::EvaluateHostRates() {
  auto &p = *module_;
  int invalid = 0;
  Real clock = 0, compatibility = 0;
  for (int i = 0; i < p.nsurface_points; ++i) {
    if (!host_metric_(i).valid || !host_penrose_(i).valid) {
      ++invalid;
      continue;
    }
    const auto c = p.surface_points.h_view(i);
    const auto &map = p.host_surface_geometry(i);
    auto jets = host_restored_(i);
    for (int a = 0; a < 3; ++a) {
      const auto &logical = host_correction_jets_(c.face, a, c.k, c.j);
      jets[22 + a] =
          jets[22 + a] + NormalLift(map, logical, host_face_spacing_, host_face_gap_);
    }
    const auto rate =
        EvaluateScriPoint(map, row_spacing_[i], jets, p.parameters, p.boundary_source,
                          p.penalty, &host_metric_(i), &host_penrose_(i), &host_pole_(i));
    if (!rate.valid) {
      ++invalid;
      continue;
    }
    clock = fmax(clock, fabs(rate.clock));
    for (int a = 0; a < 3; ++a) compatibility = fmax(compatibility, fabs(rate.defect[a]));
    for (int f = 0; f < Fields::count; ++f) {
      host_rhs_(c.face, f, c.k, c.j) = rate.rate[f];
      if (!Kokkos::isfinite(rate.rate[f])) ++invalid;
    }
  }
  // Consumers run on the same execution instance. The caller's validity
  // reduction completes this copy before the stage scratch is reused.
  Kokkos::deep_copy(DevExeSpace(), p.s_rhs, host_rhs_);
  return FinishRates(invalid, compatibility, clock);
}

TaskStatus SurfaceExchange::Evaluate() {
  const auto active = module_->active_blocks;
  const auto active_faces = module_->face_blocks.d_view;
  const auto active_points = module_->surface_points.d_view;

  CheckReady();
  auto &p = *module_;
  const auto restored = restored_;
  const auto stage_pole = stage_pole_;
  const auto maps = p.surface_geometry;
  const auto rows = rows_;
  const bool use_restored = correction_jets_ready_;
  const bool evolve_all = p.independent.all;
  const auto samples = sampled_;
  const auto reference = p.surface_reference;
  const auto points = p.surface_points.d_view;
  const auto rhs = p.s_rhs;
  const auto parameters = p.parameters;
  const auto source = p.boundary_source;
  const auto metric_geometry = metric_geometry_, penrose_geometry = penrose_geometry_;
  const Real penalty = p.penalty;
  auto kernel = BindKernel();
  if (correction_jets_ready_) kernel.correction_jets = correction_jets_;
  Real compatibility = 0, clock = 0;
  int invalid = 0;
  // Each team evaluates a short run of surface points before the global
  // reduction. Small faces can then use several independent teams.
  constexpr int points_per_team = 16;
  const int count = p.nsurface_points;
  const int groups = count / points_per_team + (count % points_per_team != 0);
  Kokkos::parallel_reduce(
      "hyperboloidal block-owned scri RHS", Kokkos::TeamPolicy<>(groups, Kokkos::AUTO),
      KOKKOS_LAMBDA(const TeamMember_t &team, int &bad, Real &defect, Real &clock_error) {
        const int begin = team.league_rank() * points_per_team;
        const int limit =
            count - begin < points_per_team ? count - begin : points_per_team;
        for (int lane = team.team_rank(); lane < limit; lane += team.team_size()) {
          const int point = begin + lane;
          if (active.extent(0) && !active(active_faces(active_points(point).face)))
            continue;
          if (!metric_geometry(point).valid || !penrose_geometry(point).valid) {
            ++bad;
            continue;
          }
          const auto map = maps(point);
          const auto c = points(point);
          auto jets = use_restored ? restored(point) : samples(point);
          if (!use_restored &&
              !SphericalPolicy::Restore(map.x, jets, reference(point), {}, nullptr,
                                        evolve_all)) {
            ++bad;
            continue;
          }
          for (int a = 0; a < 3; ++a)
            jets[22 + a] = jets[22 + a] + kernel.Correction(c.face, c.j, c.k, map, a);
          const auto rate = EvaluateScriPoint(
              map, rows(point).spacing, jets, parameters, source, penalty,
              &metric_geometry(point), &penrose_geometry(point),
              use_restored ? &stage_pole(point) : nullptr);
          if (!rate.valid) {
            ++bad;
            continue;
          }
          clock_error = fmax(clock_error, fabs(rate.clock));
          for (int a = 0; a < 3; ++a) defect = fmax(defect, fabs(rate.defect[a]));
          for (int f = 0; f < Fields::count; ++f) {
            rhs(c.face, f, c.k, c.j) = rate.rate[f];
            if (!Kokkos::isfinite(rate.rate[f])) ++bad;
          }
        }
      },
      Kokkos::Sum<int>(invalid), Kokkos::Max<Real>(compatibility),
      Kokkos::Max<Real>(clock));
  return FinishRates(invalid, compatibility, clock);
}

TaskStatus SurfaceExchange::FinishRates(int invalid, Real compatibility, Real clock) {
  auto &p = *module_;
  // The shift-equation defect has length weight -2.
  if (invalid || compatibility>1e-7/units::length2) {
    std::ostringstream message;
    message << std::setprecision(17)
            << "Invalid block-owned scri RHS or normal compatibility: invalid_count="
            << invalid << " compatibility=" << compatibility
            << " tolerance=1e-7/length^2 (" << units::name << ")";
    throw std::runtime_error(message.str());
  }
  max_compatibility_=std::max(Real(0),compatibility);
  max_clock_=std::max(Real(0),clock);
  if (p.BoundaryHistoryEnabled()) p.AccumulateBoundaryHistory(MeasureHistory());
  if (p.ScriInvestigationEnabled()) p.AccumulateScriInvestigation(MeasureInvestigation());
  return TaskStatus::complete;
}

TaskStatus SurfaceExchange::ClearSend() {
  CheckReady();
  const auto bulk=bulk_exchange_.ClearSend(),edge=surface_exchange_.ClearSend();
  return bulk==TaskStatus::complete && edge==TaskStatus::complete
      ? TaskStatus::complete : TaskStatus::incomplete;
}
TaskStatus SurfaceExchange::ClearRecv() {
  CheckReady();
  const auto bulk=bulk_exchange_.ClearRecv(),edge=surface_exchange_.ClearRecv();
  return bulk==TaskStatus::complete && edge==TaskStatus::complete
      ? TaskStatus::complete : TaskStatus::incomplete;
}
SurfaceExchange::Kernel SurfaceExchange::BindKernel() const {
  CheckReady();
  auto &p=*module_;
  return {radial_index_,radial_rows_,radial_terms_,p.points.d_view,p.block_faces.d_view,
          correction_,face_spacing_,face_gap_,external_edge_.data() ? external_edge_ : surface_exchange_.Values(),fields_,
          p.n[0],p.origin,{}};
}

SurfaceExchange::CachedKernel SurfaceExchange::PrepareRadialJets() {
  auto kernel=BindKernel();
  const auto points=radial_points_,fields=radial_fields_;
  const auto residual=module_->residual;
  const auto output=radial_jets_;
  const auto active=module_->active_blocks;
  const int count=fields.extent_int(0);
  using Index=std::int64_t;
  // Field-fast writes match LayoutRight(rows,field slots). Every field keeps
  // the direct row's anchor, term order and endpoint second-derivative mask.
  Kokkos::parallel_for("hyperboloidal endpoint radial fields",
    Kokkos::RangePolicy<Kokkos::IndexType<Index>>(0,Index(points.extent_int(0))*count),
    KOKKOS_LAMBDA(Index task) {
      const int row=static_cast<int>(task/count),slot=static_cast<int>(task%count);
      if(active.extent(0) && !active(kernel.points(points(row)).m))return;
      output(row,slot)=kernel.EndpointResidualJet(points(row),fields(slot),residual);
    });
  if (correction_jets_ready_)kernel.correction_jets=correction_jets_;
  return {kernel,radial_jets_};
}
}  // namespace z4c_hyperboloidal
