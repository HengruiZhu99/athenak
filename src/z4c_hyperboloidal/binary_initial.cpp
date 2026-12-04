// Copyright(C) 2026 AthenaK contributors. BSD-3-Clause; see LICENSE.
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include "globals.hpp"
#include "z4c_hyperboloidal/binary_coordinates.hpp"
#include <stdexcept>
#include <string>
#include <vector>
#include "mesh/mesh.hpp"
#include "z4c_hyperboloidal/z4c_hyperboloidal.hpp"
#include "z4c_hyperboloidal/spherical_policy.hpp"
#include "z4c_hyperboloidal/units.hpp"

namespace z4c_hyperboloidal {
namespace {
// Unit convention of an export. HYPERBOL_BINARY_V1 has no unit tag and was always written
// with curvature radius 1 (M0=1/3). HYPERBOL_BINARY_V2 names its convention in the token
// after the magic: "M0=1/3" (curvature radius 1) or "M0=1" (curvature radius 3).
// Returns the curvature radius of the file, or 0 for an unknown magic or tag.
Real ReadBinaryMagic(std::istream &in) {
  std::string magic, tag;
  if (!(in >> magic)) return 0;
  if (magic == "HYPERBOL_BINARY_V1") return 1;
  if (magic != "HYPERBOL_BINARY_V2" || !(in >> tag)) return 0;
  if (tag == "M0=1/3") return 1;
  if (tag == "M0=1") return 3;
  return 0;
}

// Factor that converts a stored field of a file with curvature radius file_length to the
// convention of this build: (units::length/file_length)^w with the length weight w of
// docs/z4c_hyperboloidal/units.md. The analytic offsets of slots 13, 18 and 22..24 have the
// weight of their field, so the stored values scale like the fields themselves:
//   w =  0: chi (0), conformal metric (1..6), A_ij (7..12), Lambda^i (15..17), D^i (25..27)
//   w = -1: P+3/L (13), Theta (14), alpha-(1+r^2)/(2L) (18), beta^i+x^i/L (22..24)
//   w = +1: B_i (19..21)
// The sources (28..30) must vanish in an export and are not scaled.
Real ImportScale(int f, Real file_length) {
  if (file_length == units::length) return 1;
  const Real ratio = units::length / file_length;
  if (f == Fields::trace || f == Fields::theta || f == Fields::lapse ||
      (f >= Fields::shift && f < Fields::D))
    return 1 / ratio;
  if (f >= Fields::B && f < Fields::shift) return ratio;
  return 1;
}
}  // namespace

void Z4cHyperboloidal::SetBinaryIdentity(const std::string &identity) {
  // Component masses are M/2: 1/6 in the legacy convention, where this string is unchanged.
#ifdef Z4C_HYPERBOLOIDAL_LEGACY_UNITS
  const char *components = "1/6";
#else
  const char *components = "1/2";
#endif
  initial_data_identity = std::string("binary-v1;") + units::name +
                          ";reported-components=1/2;internal-components=" + components +
                          ";" + identity;
}

// Per-global-block records make offline export independent of MPI ownership.
// This format contains physical stored fields, never representation residuals.
void Z4cHyperboloidal::InitializeBinary(ParameterInput *pin) {
  const bool prepare=pin->GetOrAddBoolean("problem","binary_prepare",false);
  if(prepare && pin->GetString("time","evolution")!="static")
    throw std::invalid_argument("Binary sampling preparation requires static mode");
  std::filesystem::path dir;
  if (pin->DoesParameterExist("problem", "binary_file")) {
    const std::filesystem::path first = pin->GetString("problem", "binary_file");
    if (prepare || first.filename() != "block-0.hbi" ||
        pin->DoesParameterExist("problem", "binary_directory"))
      throw std::invalid_argument("binary_file must select the export via block-0.hbi");
    dir = first.parent_path();
    std::ifstream header(first);
    std::string identity;
    int gid = -1;
    if (!(ReadBinaryMagic(header) > 0) || !(header >> identity >> gid) ||
        gid != 0 || identity.size() != 64 ||
        identity.find_first_not_of("0123456789abcdef") != std::string::npos)
      throw std::runtime_error("Invalid binary export header: " + first.string());
    if (pin->DoesParameterExist("problem", "binary_identity") &&
        pin->GetString("problem", "binary_identity") != identity)
      throw std::invalid_argument("binary_file disagrees with binary_identity");
    // The checkpoint carries this identity even if the export is later moved.
    pin->SetString("problem", "binary_identity", identity);
    SetBinaryIdentity(identity);
  } else {
    dir = pin->GetString("problem", "binary_directory");
  }
  if(prepare)std::filesystem::create_directories(dir);
  InitializeReference();
  auto g=Kokkos::create_mirror_view_and_copy(HostMemSpace(),geometry);
  auto sg=Kokkos::create_mirror_view_and_copy(HostMemSpace(),surface_geometry);
  auto u=Kokkos::create_mirror_view_and_copy(HostMemSpace(),u0);
  auto s=Kokkos::create_mirror_view_and_copy(HostMemSpace(),s0);
  const std::string identity=prepare?"prepare":pin->GetString("problem","binary_identity");
  if(!prepare && (identity.size()!=64 || identity.find_first_not_of("0123456789abcdef")!=std::string::npos))
    throw std::invalid_argument("Binary import needs a SHA256 export identity");
  double max_coordinate_delta=0;
  int rescaled_blocks=0;
  for(int m=0;m<nblocks;++m) {
    std::vector<int> bulk,edge;
    for(int p=0;p<npoints;++p)if(points.h_view(p).m==m)bulk.push_back(p);
    for(int p=0;p<nsurface_points;++p)
      if(face_blocks.h_view(surface_points.h_view(p).face)==m)edge.push_back(p);
    const int gid=pmy_pack->pmb->mb_gid.h_view(m);
    const auto path=dir/("block-"+std::to_string(gid)+(prepare?".points":".hbi"));
    std::ofstream out;std::ifstream in;
    Real file_length=units::length;
    if(prepare) {
      if(std::filesystem::exists(path))throw std::runtime_error("Refusing to overwrite binary sample points");
      // The reference fields that follow each point are in the convention of this build.
      // The legacy header is unchanged; any other convention is named after a V2 magic.
      out.open(path);out<<std::setprecision(17);
#ifdef Z4C_HYPERBOLOIDAL_LEGACY_UNITS
      out<<"HYPERBOL_POINTS_V1 ";
#else
      out<<"HYPERBOL_POINTS_V2 "<<units::name<<' ';
#endif
      out<<gid<<' '<<bulk.size()<<' '<<edge.size()<<'\n';
    } else {
      in.open(path);std::string bound;int id=-1;std::size_t nb=0,ns=0;
      file_length=ReadBinaryMagic(in);
      in>>bound>>id>>nb>>ns;
      if(!in || !(file_length>0) || bound!=identity || id!=gid ||
          nb!=bulk.size() || ns!=edge.size())
        throw std::runtime_error("Binary block header/identity/units/mesh mismatch: "+path.string());
      // An untagged or legacy export is rescaled below. A legacy build keeps its files only.
      if(file_length!=units::length) {
#ifdef Z4C_HYPERBOLOIDAL_LEGACY_UNITS
        throw std::runtime_error("Binary export is not in legacy units: "+path.string());
#else
        ++rescaled_blocks;
#endif
      }
    }
    auto row=[&](const Real *x,auto get,auto set) {
      if(prepare) {
        for(int a=0;a<3;++a)out<<x[a]<<' ';
        for(int f=0;f<nvar;++f)out<<get(f)<<(f==nvar-1?'\n':' ');
      } else {
        Real pos[3]{};CartesianChartJets raw{};
        for(int a=0;a<3;++a) {
          in>>pos[a];
          if(!in || !BinaryCoordinateMatches(pos[a],x[a])) {
            std::ostringstream message;message<<std::setprecision(17)
                <<"Binary coordinate/order mismatch: "<<path.string()<<" axis="<<a
                <<" supplied="<<pos[a]<<" expected="<<x[a];
            throw std::runtime_error(message.str());
          }
          max_coordinate_delta=std::max(max_coordinate_delta,std::abs(pos[a]-x[a]));
        }
        for(auto &v:raw){in>>v.f;if(!in || !std::isfinite(v.f))throw std::runtime_error("Invalid binary field");}
        if(file_length!=units::length)
          for(int f=0;f<nvar;++f)raw[f].f*=ImportScale(f,file_length);
        const auto original=raw;
        if(!(raw[0].f>0 && raw[18].f+(1+SphericalPolicy::Radius2(x).f)/(2*units::length)>0) || !TryExpandCartesianChart(raw))
          throw std::runtime_error("Nonpositive binary geometry/lapse");
        for(int f:{6,12})if(std::abs(raw[f].f-original[f].f)>1e-10*(1+std::abs(original[f].f)))
          throw std::runtime_error("Binary determinant/tracefree identity mismatch");
        if(raw[14].f!=0)throw std::runtime_error("Binary Theta must initially vanish");
        for(int a=0;a<3;++a)if(raw[19+a].f!=0 || raw[28+a].f!=0 || raw[25+a].f!=raw[15+a].f)
          throw std::runtime_error("Binary auxiliary initialization convention mismatch");
        for(int f=0;f<nvar;++f)set(f,original[f].f);
      }
    };
    for(int p:bulk){auto c=points.h_view(p);row(g(p).x,
      [&](int f){return u(c.m,f,c.k,c.j,c.i);},[&](int f,Real v){u(c.m,f,c.k,c.j,c.i)=v;});}
    for(int p:edge){auto c=surface_points.h_view(p);row(sg(p).x,
      [&](int f){return s(c.face,f,c.k,c.j);},[&](int f,Real v){s(c.face,f,c.k,c.j)=v;});}
    if(prepare){out.close();if(!out)throw std::runtime_error("Writing binary points failed");}
    else {std::string extra;if(in>>extra)throw std::runtime_error("Trailing binary block records");}
  }
  if(!prepare) {
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE,&max_coordinate_delta,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
#endif
    if(global_variable::my_rank==0)
      std::cout<<std::setprecision(17)<<"binary import max_coordinate_delta="
               <<max_coordinate_delta<<std::endl;
    if(rescaled_blocks)
      std::cout<<"binary import rank="<<global_variable::my_rank<<" rescaled "<<rescaled_blocks
               <<" legacy-unit blocks to "<<units::name<<std::endl;
    Kokkos::deep_copy(u0,u);Kokkos::deep_copy(s0,s);
    InvalidateDiagnostics();FormResidual();
  }
}
}
