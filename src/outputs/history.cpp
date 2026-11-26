//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file history.cpp
//  \brief writes history output data, volume-averaged quantities that are output
//         frequently in time to trace their evolution.

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <stdexcept>

#include "athena.hpp"
#include "globals.hpp"
#include "mesh/mesh.hpp"
#include "eos/eos.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "z4c/z4c.hpp"
#include "z4c_hyperboloidal/z4c_hyperboloidal.hpp"
#include "coordinates/adm.hpp"
#include "outputs.hpp"

//----------------------------------------------------------------------------------------
// Constructor: also calls BaseTypeOutput base class constructor

HistoryOutput::HistoryOutput(ParameterInput *pin, Mesh *pm, OutputParameters op) :
  BaseTypeOutput(pin, pm, op) {
  // cycle through physics modules and add HistoryData struct for each
  hist_data.clear();

  if (pm->pgen->user_hist && op.user_hist_only) {
    hist_data.emplace_back(PhysicsModule::UserDefined);
  } else {
    if (pm->pmb_pack->phydro != nullptr) {
      hist_data.emplace_back(PhysicsModule::HydroDynamics);
    }
    if (pm->pmb_pack->pmhd != nullptr) {
      hist_data.emplace_back(PhysicsModule::MagnetoHydroDynamics);
    }
    if (pm->pgen->user_hist) {
      hist_data.emplace_back(PhysicsModule::UserDefined);
    }
  }

  if (pm->pmb_pack->pz4c != nullptr) {
    hist_data.emplace_back(PhysicsModule::SpaceTimeDynamics);
  }
  if (pm->pmb_pack->pz4c_hyperboloidal != nullptr && !op.user_hist_only) {
    hist_data.emplace_back(PhysicsModule::HyperboloidalSpaceTimeDynamics);
    if (pin->GetOrAddBoolean(op.block_name,"hyperboloidal_scri",false)) {
      pm->pmb_pack->pz4c_hyperboloidal->EnableBoundaryHistory();
      hist_data.emplace_back(PhysicsModule::HyperboloidalBoundaryDynamics);
    }
    if(pin->GetOrAddBoolean(op.block_name,"hyperboloidal_scri_investigation",false)) {
      pm->pmb_pack->pz4c_hyperboloidal->EnableScriInvestigation();
      for(int group=0;group<z4c_hyperboloidal::ScriHistory::groups;++group) {
        hist_data.emplace_back(PhysicsModule::HyperboloidalScriInvestigation);
        hist_data.back().scri_group=group;
      }
      for(int band=0;band<4;++band) {
        hist_data.emplace_back(PhysicsModule::HyperboloidalShellDiagnostics);
        hist_data.back().scri_group=band;
      }
    }
    // Optional radial profile: one history file per band [edge_i,edge_{i+1}) in
    // compact radius, with the columns of the scri-shell bands.
    if(pin->DoesParameterExist(op.block_name,"hyperboloidal_radial_edges")) {
      std::stringstream list(pin->GetString(op.block_name,"hyperboloidal_radial_edges"));
      for(std::string item;std::getline(list,item,',');)radial_edges.push_back(std::stod(item));
      bool valid=radial_edges.size()>=2 && radial_edges.front()>=0 && radial_edges.back()<=1;
      for(std::size_t i=1;i<radial_edges.size();++i)valid&=radial_edges[i]>radial_edges[i-1];
      if(!valid)throw std::invalid_argument(
          "hyperboloidal_radial_edges must increase strictly within [0,1]");
      for(std::size_t band=0;band+1<radial_edges.size();++band) {
        hist_data.emplace_back(PhysicsModule::HyperboloidalRadialProfile);
        hist_data.back().scri_group=static_cast<int>(band);
      }
    }
  }
}

//----------------------------------------------------------------------------------------
//! \fn void HistoryOutput::LoadOutputData()
//  \brief Wrapper function that cycles through hist_data vector and calls
//  appropriate LoadXXXData() function for that physics

void HistoryOutput::LoadOutputData(Mesh *pm) {
  for (auto &data : hist_data) {
    if (data.physics == PhysicsModule::HydroDynamics) {
      LoadHydroHistoryData(&data, pm);
    } else if (data.physics == PhysicsModule::MagnetoHydroDynamics) {
      LoadMHDHistoryData(&data, pm);
    } else if (data.physics == PhysicsModule::SpaceTimeDynamics) {
      LoadZ4cHistoryData(&data, pm);
    } else if (data.physics == PhysicsModule::HyperboloidalSpaceTimeDynamics) {
      LoadHyperboloidalHistoryData(&data, pm);
    } else if (data.physics == PhysicsModule::HyperboloidalBoundaryDynamics) {
      constexpr const char *labels[20]={"comp-max","clock-max","alpha-1","beta-null",
          "chiQ-1","P+3","Theta","detg-1","trA","reg-Lam","reg-A","pole-chi",
          "pole-P","pole-Th","pole-Lam","pole-A","pole-alp","D-Lam","D-out","rhs-max"};
      static_assert(NHISTORY_VARIABLES>=20,"Scri history requires 20 variables");
      const auto values=pm->pmb_pack->pz4c_hyperboloidal->TakeBoundaryHistory();
      data.nhist=values.size();
      for (int n=0;n<data.nhist;++n) {data.label[n]=labels[n];data.hdata[n]=values[n];}
    } else if (data.physics == PhysicsModule::HyperboloidalScriInvestigation) {
      using H=z4c_hyperboloidal::ScriHistory;
      const auto values=pm->pmb_pack->pz4c_hyperboloidal->TakeScriInvestigation();
      const int begin=20*data.scri_group;
      data.nhist=std::min(20,H::count-begin);
      for(int n=0;n<data.nhist;++n) {
        data.label[n]=H::Label(begin+n);data.hdata[n]=values[begin+n];
      }
    } else if(data.physics==PhysicsModule::HyperboloidalShellDiagnostics ||
              data.physics==PhysicsModule::HyperboloidalRadialProfile) {
      const bool radial=data.physics==PhysicsModule::HyperboloidalRadialProfile;
      auto *module=pm->pmb_pack->pz4c_hyperboloidal;
      const auto values=radial ? module->DiagnosticBandSums(radial_edges[data.scri_group],
          radial_edges[data.scri_group+1]) : module->DiagnosticShellSums(data.scri_group);
      constexpr const char *labels[]={"Volume","H-rms","M-rms","Theta-rms","Z-rms",
        "dchi-rms","dalp-rms","dbetn-rms","dchi-mean","dalp-mean"};
      data.nhist=10;for(int n=0;n<10;++n){data.label[n]=labels[n];data.hdata[n]=values[n];}
    } else if (data.physics == PhysicsModule::HyperboloidalAgreement) {
      const auto values=pm->pmb_pack->pz4c_hyperboloidal->AgreementHistorySums();
      constexpr const char *labels[]={"chi-disagreement","metric-disagreement","curvature-disagreement",
        "Lambda-disagreement","gauge-disagreement","DminusLambda-disagreement","penalty-dEdt",
        "sample-volume","evolved-points","fringe-points","receive-donors","send-donors"};
      data.nhist=values.size();
      for(int n=0;n<data.nhist;++n){data.label[n]=labels[n];data.hdata[n]=values[n];}
    } else if (data.physics == PhysicsModule::UserDefined) {
      (pm->pgen->user_hist_func)(&data, pm);
    }
  }
}

// The module supplies local Jacobian-volume integrals in the pinned diagnostic
// convention. No ADM proper-volume factor or ordinary Z4c chi excision applies.
// The complete harmonic horizon mask is prepared by the module's coordinator.
void HistoryOutput::LoadHyperboloidalHistoryData(HistoryData *pdata, Mesh *pm) {
  constexpr const char *labels[10]={"Volume","H-rms","M-rms","Theta-rms","Z-rms",
      "eVolume","eH-rms","eM-rms","eTheta-rms","eZ-rms"};
  const auto sums=pm->pmb_pack->pz4c_hyperboloidal->DiagnosticHistorySums();
  pdata->nhist=sums.size();
  for (int n=0;n<pdata->nhist;++n) {
    pdata->label[n]=labels[n];
    pdata->hdata[n]=sums[n];
  }
  // evolve_all_components: largest algebraic-constraint violations removed by the
  // projections since the previous history record (maxima over points, not integrals).
  auto &module=*pm->pmb_pack->pz4c_hyperboloidal;
  if (module.independent.all) {
    pdata->label[10]="max|detg-1|";
    pdata->label[11]="max|trA|";
    for (int n=0;n<2;++n) {
      pdata->hdata[10+n]=module.projection_violation[n];
      module.projection_violation[n]=0;
    }
    pdata->nhist=12;
  }
}

//----------------------------------------------------------------------------------------
//! \fn void HistoryOutput::LoadHydroHistoryData()
//  \brief Compute and store history data over all MeshBlocks on this rank
//  Data is stored in a Real array defined in derived class.

void HistoryOutput::LoadHydroHistoryData(HistoryData *pdata, Mesh *pm) {
  auto &eos_data = pm->pmb_pack->phydro->peos->eos_data;
  int &nhydro_ = pm->pmb_pack->phydro->nhydro;
  int &nscalars_ = pm->pmb_pack->phydro->nscalars;

  // set number of and names of history variables for hydro
  if (eos_data.is_ideal) {
    pdata->nhist = 8;
  } else {
    pdata->nhist = 7;
  }
  if (nscalars_>0) {
    pdata->nhist += nscalars_;
  }
  pdata->label[IDN] = "mass";
  pdata->label[IM1] = "1-mom";
  pdata->label[IM2] = "2-mom";
  pdata->label[IM3] = "3-mom";
  if (eos_data.is_ideal) {
    pdata->label[IEN] = "tot-E";
  }
  pdata->label[nhydro_  ] = "1-KE";
  pdata->label[nhydro_+1] = "2-KE";
  pdata->label[nhydro_+2] = "3-KE";
  for (int s=0; s<nscalars_; ++s) {
    std::ostringstream labelSS;
    labelSS << "scal-" << s;
    pdata->label[nhydro_+3+s] = labelSS.str();
  }

  // capture class variables for kernel
  auto &u0_ = pm->pmb_pack->phydro->u0;
  auto &size = pm->pmb_pack->pmb->mb_size;
  int &nhist_ = pdata->nhist;

  // loop over all MeshBlocks in this pack
  auto &indcs = pm->pmb_pack->pmesh->mb_indcs;
  int is = indcs.is; int nx1 = indcs.nx1;
  int js = indcs.js; int nx2 = indcs.nx2;
  int ks = indcs.ks; int nx3 = indcs.nx3;
  const int nmkji = (pm->pmb_pack->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji  = nx2*nx1;
  array_sum::GlobalSum sum_this_mb;
  Kokkos::parallel_reduce("HistSums",Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, array_sum::GlobalSum &mb_sum) {
    // compute n,k,j,i indices of thread
    int m = (idx)/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;

    Real vol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;

    // Hydro conserved variables:
    array_sum::GlobalSum hvars;
    hvars.the_array[IDN] = vol*u0_(m,IDN,k,j,i);
    hvars.the_array[IM1] = vol*u0_(m,IM1,k,j,i);
    hvars.the_array[IM2] = vol*u0_(m,IM2,k,j,i);
    hvars.the_array[IM3] = vol*u0_(m,IM3,k,j,i);
    if (eos_data.is_ideal) {
      hvars.the_array[IEN] = vol*u0_(m,IEN,k,j,i);
    }

    // Hydro KE
    hvars.the_array[nhydro_  ] = vol*0.5*SQR(u0_(m,IM1,k,j,i))/u0_(m,IDN,k,j,i);
    hvars.the_array[nhydro_+1] = vol*0.5*SQR(u0_(m,IM2,k,j,i))/u0_(m,IDN,k,j,i);
    hvars.the_array[nhydro_+2] = vol*0.5*SQR(u0_(m,IM3,k,j,i))/u0_(m,IDN,k,j,i);

    // Scalar masses
    for (int s=0; s<nscalars_; ++s) {
      hvars.the_array[nhydro_+3+s] = vol*u0_(m,nhydro_+s,k,j,i);
    }

    // fill rest of the_array with zeros, if nhist < NHISTORY_VARIABLES
    for (int n=nhist_; n<NHISTORY_VARIABLES; ++n) {
      hvars.the_array[n] = 0.0;
    }

    // sum into parallel reduce
    mb_sum += hvars;
  }, Kokkos::Sum<array_sum::GlobalSum>(sum_this_mb));

  // store data into hdata array
  for (int n=0; n<pdata->nhist; ++n) {
    pdata->hdata[n] = sum_this_mb.the_array[n];
  }

  return;
}

//----------------------------------------------------------------------------------------
//! \fn void HistoryOutput::LoadZ4cHistoryData()
//  \brief Compute and store history data over all MeshBlocks on this rank
//  Data is stored in a Real array defined in derived class.

void HistoryOutput::LoadZ4cHistoryData(HistoryData *pdata, Mesh *pm) {
  // set number of and names of history variables for z4c
  pdata->nhist = 9;
  pdata->label[0] = "C-norm2";
  pdata->label[1] = "H-norm2";
  pdata->label[2] = "M-norm2";
  pdata->label[3] = "Z-norm2";
  pdata->label[4] = "Mx-norm2";
  pdata->label[5] = "My-norm2";
  pdata->label[6] = "Mz-norm2";
  pdata->label[7] = "Theta-norm2";
  pdata->label[8] = "Volume";

  // capture class variabels for kernel
  auto &u0_ = pm->pmb_pack->pz4c->u0;
  auto &u_con_ = pm->pmb_pack->pz4c->u_con;
  const int &I_Z4c_Theta_ =  pm->pmb_pack->pz4c->I_Z4C_THETA;
  auto &z4c = pm->pmb_pack->pz4c->z4c;
  auto &adm = pm->pmb_pack->padm->adm;

  auto &size = pm->pmb_pack->pmb->mb_size;
  int &nhist_ = pdata->nhist;
  auto &opt = pm->pmb_pack->pz4c->opt;

  // loop over all MeshBlocks in this pack
  auto &indcs = pm->pmb_pack->pmesh->mb_indcs;
  int is = indcs.is; int nx1 = indcs.nx1;
  int js = indcs.js; int nx2 = indcs.nx2;
  int ks = indcs.ks; int nx3 = indcs.nx3;
  const int nmkji = (pm->pmb_pack->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji  = nx2*nx1;
  array_sum::GlobalSum sum_this_mb;
  Kokkos::parallel_reduce("HistSums",Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, array_sum::GlobalSum &mb_sum) {
    // compute n,k,j,i indices of thread
    int m = (idx)/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;

    Real detg = adm::SpatialDet(adm.g_dd(m,0,0,k,j,i), adm.g_dd(m,0,1,k,j,i),
                                adm.g_dd(m,0,2,k,j,i), adm.g_dd(m,1,1,k,j,i),
                                adm.g_dd(m,1,2,k,j,i), adm.g_dd(m,2,2,k,j,i));

    Real vol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3
               * std::sqrt(std::abs(detg));

    // Excise the punctures based on chi
    array_sum::GlobalSum hvars;
    if (z4c.chi(m,k,j,i)>=opt.excise_chi) {
      hvars.the_array[0] = vol*u_con_(m,0,k,j,i); // ||C||^2 (comes already squared)
      hvars.the_array[1] = vol*SQR(u_con_(m,1,k,j,i)); //||H||^2
      hvars.the_array[2] = vol*u_con_(m,2,k,j,i); // ||M||^2 (comes already squared)
      hvars.the_array[3] = vol*u_con_(m,3,k,j,i); // ||Z||^2 (comes already squared)
      hvars.the_array[4] = vol*SQR(u_con_(m,4,k,j,i));      // ||Mx||^2
      hvars.the_array[5] = vol*SQR(u_con_(m,5,k,j,i));      // ||My||^2
      hvars.the_array[6] = vol*SQR(u_con_(m,6,k,j,i));      // ||Mz||^2
      hvars.the_array[7] = vol*SQR(u0_(m,I_Z4c_Theta_,k,j,i)); // ||Theta||^2
      hvars.the_array[8] = vol;
    } else {
      hvars.the_array[0] = 0;
      hvars.the_array[1] = 0;
      hvars.the_array[2] = 0;
      hvars.the_array[3] = 0;
      hvars.the_array[4] = 0;
      hvars.the_array[5] = 0;
      hvars.the_array[6] = 0;
      hvars.the_array[7] = 0;
      hvars.the_array[8] = 0;
    }

    // fill rest of the_array with zeros, if nhist < NHISTORY_VARIABLES
    for (int n=nhist_; n<NHISTORY_VARIABLES; ++n) {
      hvars.the_array[n] = 0.0;
    }

    // sum into parallel reduce
    mb_sum += hvars;
  }, Kokkos::Sum<array_sum::GlobalSum>(sum_this_mb));

  // store data into hdata array
  for (int n=0; n<pdata->nhist; ++n) {
    pdata->hdata[n] = sum_this_mb.the_array[n];
  }

  return;
}

//----------------------------------------------------------------------------------------
//! \fn void HistoryOutput::LoadMHDHistoryData()
//  \brief Compute and store history data over all MeshBlocks on this rank
//  Data is stored in a Real array defined in derived class.

void HistoryOutput::LoadMHDHistoryData(HistoryData *pdata, Mesh *pm) {
  auto &eos_data = pm->pmb_pack->pmhd->peos->eos_data;
  int &nmhd_ = pm->pmb_pack->pmhd->nmhd;
  int &nscalars_ = pm->pmb_pack->pmhd->nscalars;

  // set number of and names of history variables for mhd
  if (eos_data.is_ideal) {
    pdata->nhist = 11;
  } else {
    pdata->nhist = 10;
  }
  if (nscalars_>0) {
    pdata->nhist += nscalars_;
  }
  pdata->label[IDN] = "mass";
  pdata->label[IM1] = "1-mom";
  pdata->label[IM2] = "2-mom";
  pdata->label[IM3] = "3-mom";
  if (eos_data.is_ideal) {
    pdata->label[IEN] = "tot-E";
  }
  pdata->label[nmhd_  ] = "1-KE";
  pdata->label[nmhd_+1] = "2-KE";
  pdata->label[nmhd_+2] = "3-KE";
  pdata->label[nmhd_+3] = "1-ME";
  pdata->label[nmhd_+4] = "2-ME";
  pdata->label[nmhd_+5] = "3-ME";

  for (int s=0; s<nscalars_; ++s) {
    std::ostringstream labelSS;
    labelSS << "scal-" << s;
    pdata->label[nmhd_+6+s] = labelSS.str();
  }

  // capture class variabels for kernel
  auto &u0_ = pm->pmb_pack->pmhd->u0;
  auto &bx1f = pm->pmb_pack->pmhd->b0.x1f;
  auto &bx2f = pm->pmb_pack->pmhd->b0.x2f;
  auto &bx3f = pm->pmb_pack->pmhd->b0.x3f;
  auto &size = pm->pmb_pack->pmb->mb_size;
  int &nhist_ = pdata->nhist;

  // loop over all MeshBlocks in this pack
  auto &indcs = pm->pmb_pack->pmesh->mb_indcs;
  int is = indcs.is; int nx1 = indcs.nx1;
  int js = indcs.js; int nx2 = indcs.nx2;
  int ks = indcs.ks; int nx3 = indcs.nx3;
  const int nmkji = (pm->pmb_pack->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji  = nx2*nx1;
  array_sum::GlobalSum sum_this_mb;
  Kokkos::parallel_reduce("HistSums",Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, array_sum::GlobalSum &mb_sum) {
    // compute n,k,j,i indices of thread
    int m = (idx)/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;

    Real vol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;

    // MHD conserved variables:
    array_sum::GlobalSum hvars;
    hvars.the_array[IDN] = vol*u0_(m,IDN,k,j,i);
    hvars.the_array[IM1] = vol*u0_(m,IM1,k,j,i);
    hvars.the_array[IM2] = vol*u0_(m,IM2,k,j,i);
    hvars.the_array[IM3] = vol*u0_(m,IM3,k,j,i);
    if (eos_data.is_ideal) {
      hvars.the_array[IEN] = vol*u0_(m,IEN,k,j,i);
    }

    // MHD KE
    hvars.the_array[nmhd_  ] = vol*0.5*SQR(u0_(m,IM1,k,j,i))/u0_(m,IDN,k,j,i);
    hvars.the_array[nmhd_+1] = vol*0.5*SQR(u0_(m,IM2,k,j,i))/u0_(m,IDN,k,j,i);
    hvars.the_array[nmhd_+2] = vol*0.5*SQR(u0_(m,IM3,k,j,i))/u0_(m,IDN,k,j,i);

    // MHD ME
    hvars.the_array[nmhd_+3] = vol*0.25*(SQR(bx1f(m,k,j,i+1)) + SQR(bx1f(m,k,j,i)));
    hvars.the_array[nmhd_+4] = vol*0.25*(SQR(bx2f(m,k,j+1,i)) + SQR(bx2f(m,k,j,i)));
    hvars.the_array[nmhd_+5] = vol*0.25*(SQR(bx3f(m,k+1,j,i)) + SQR(bx3f(m,k,j,i)));

    // Scalar masses
    for (int s=0; s<nscalars_; ++s) {
      hvars.the_array[nmhd_+6+s] = vol*u0_(m,nmhd_+s,k,j,i);
    }

    // fill rest of the_array with zeros, if nhist < NHISTORY_VARIABLES
    for (int n=nhist_; n<NHISTORY_VARIABLES; ++n) {
      hvars.the_array[n] = 0.0;
    }

    // sum into parallel reduce
    mb_sum += hvars;
  }, Kokkos::Sum<array_sum::GlobalSum>(sum_this_mb));
  Kokkos::fence();

  // store data into hdata array
  for (int n=0; n<pdata->nhist; ++n) {
    pdata->hdata[n] = sum_this_mb.the_array[n];
  }

  return;
}

//----------------------------------------------------------------------------------------
//! \fn void HistoryOutput::WriteOutputFile()
//  \brief Cycles through hist_data vector and writes history file for each component

void HistoryOutput::WriteOutputFile(Mesh *pm, ParameterInput *pin) {
  for (auto &data : hist_data) {
    // Constraint histories sum integrals; scri histories reduce local maxima.
#if MPI_PARALLEL_ENABLED
    if (data.physics==PhysicsModule::HyperboloidalSpaceTimeDynamics && data.nhist==12) {
      // The two projection maxima ride in a summed record: reduce them here and
      // leave the result on the root rank alone.
      Real maxima[2]={data.hdata[10],data.hdata[11]};
      MPI_Allreduce(MPI_IN_PLACE,maxima,2,MPI_ATHENA_REAL,MPI_MAX,MPI_COMM_WORLD);
      for (int n=0;n<2;++n)
        data.hdata[10+n]=global_variable::my_rank==0 ? maxima[n] : 0;
    }
    const auto operation=(data.physics==PhysicsModule::HyperboloidalBoundaryDynamics ||
        data.physics==PhysicsModule::HyperboloidalScriInvestigation) ? MPI_MAX : MPI_SUM;
    if (global_variable::my_rank == 0) {
      MPI_Reduce(MPI_IN_PLACE, &(data.hdata[0]), data.nhist, MPI_ATHENA_REAL,
         operation, 0, MPI_COMM_WORLD);
    } else {
      MPI_Reduce(&(data.hdata[0]), &(data.hdata[0]), data.nhist,
         MPI_ATHENA_REAL, operation, 0, MPI_COMM_WORLD);
    }
#endif

    if(data.physics==PhysicsModule::HyperboloidalScriInvestigation) {
      for(int n=0;n<data.nhist;++n)
        if(z4c_hyperboloidal::ScriHistory::Minimum(20*data.scri_group+n))
          data.hdata[n]=-data.hdata[n];
    }
    if(data.physics==PhysicsModule::HyperboloidalShellDiagnostics) {
      int invalid=0;
      if(global_variable::my_rank==0) {
        invalid=!(data.hdata[0]>0);
        for(int i=0;i<10;++i)invalid|=!std::isfinite(data.hdata[i]);
        for(int i=1;i<8;++i)invalid|=data.hdata[i]<0;
      }
#if MPI_PARALLEL_ENABLED
      MPI_Bcast(&invalid,1,MPI_INT,0,MPI_COMM_WORLD);
#endif
      if(invalid)throw std::runtime_error("Invalid scri shell diagnostic integrals");
      if(global_variable::my_rank==0) {
        for(int i=1;i<8;++i)data.hdata[i]=std::sqrt(data.hdata[i]/data.hdata[0]);
        for(int i=8;i<10;++i)data.hdata[i]/=data.hdata[0];
      }
    }
    if(data.physics==PhysicsModule::HyperboloidalRadialProfile) {
      // A narrow band may hold no grid point; it is then reported with zero volume.
      int invalid=0;
      if(global_variable::my_rank==0) {
        for(int i=0;i<10;++i)invalid|=!std::isfinite(data.hdata[i]);
        for(int i=0;i<8;++i)invalid|=data.hdata[i]<0;
      }
#if MPI_PARALLEL_ENABLED
      MPI_Bcast(&invalid,1,MPI_INT,0,MPI_COMM_WORLD);
#endif
      if(invalid)throw std::runtime_error("Invalid radial profile integrals");
      if(global_variable::my_rank==0 && data.hdata[0]>0) {
        for(int i=1;i<8;++i)data.hdata[i]=std::sqrt(data.hdata[i]/data.hdata[0]);
        for(int i=8;i<10;++i)data.hdata[i]/=data.hdata[0];
      }
    }
    if (data.physics==PhysicsModule::HyperboloidalSpaceTimeDynamics) {
      // MPI sums raw volume and squared-constraint integrals. Averaging local
      // RMS values would give the wrong weighting, including on empty ranks.
      int invalid=0;
      int regions = 2;
      if (global_variable::my_rank==0) {
        invalid=data.nhist!=10 && data.nhist!=12;
        // A missing component surface makes all five exterior integrals unavailable.
        bool missing_exterior = true;
        for (int n = 5; n < 10; ++n) missing_exterior &= std::isnan(data.hdata[n]);
        if (missing_exterior) regions = 1;
        for (int n = 0; n < 5*regions; ++n)
          invalid|=!std::isfinite(data.hdata[n]) || data.hdata[n]<0;
        for (int region = 0; region < regions; ++region) {
          invalid |= !(data.hdata[5*region] > 0);
        }
      }
#if MPI_PARALLEL_ENABLED
      MPI_Bcast(&invalid,1,MPI_INT,0,MPI_COMM_WORLD);
#endif
      if (invalid) throw std::runtime_error("Invalid global hyperboloidal history integrals");
      if (global_variable::my_rank==0)
        for (int region = 0; region < regions; ++region)
          for (int field=1;field<5;++field)
            data.hdata[5*region+field]=
                std::sqrt(data.hdata[5*region+field]/data.hdata[5*region]);
    }

    if (data.physics==PhysicsModule::HyperboloidalAgreement && global_variable::my_rank==0) {
      for(int f=0;f<6;++f)if(data.hdata[7]>0)
        data.hdata[f]=std::sqrt(data.hdata[f]/data.hdata[7]);
    }

    // only the master rank writes the file
    if (global_variable::my_rank == 0) {
      // create filename: "file_basename" + ".physics" + ".hst"
      // There is no file number or id in history output filenames.
      std::string fname;
      fname.assign(out_params.file_basename);
      switch (data.physics) {
        case PhysicsModule::HydroDynamics:
          fname.append(".hydro");
          break;
        case PhysicsModule::MagnetoHydroDynamics:
          fname.append(".mhd");
          break;
        case PhysicsModule::SpaceTimeDynamics:
          fname.append(".z4c");
        case PhysicsModule::UserDefined:
          fname.append(".user");
          break;
        case PhysicsModule::HyperboloidalSpaceTimeDynamics:
          fname.append(".z4c_hyperboloidal");
          break;
        case PhysicsModule::HyperboloidalAgreement:
          fname.append(".overlap");
          break;
        case PhysicsModule::HyperboloidalBoundaryDynamics:
          fname.append(".scri");
          break;
        case PhysicsModule::HyperboloidalShellDiagnostics:
          fname.append(".scri-shell-"+std::to_string(data.scri_group));
          break;
        case PhysicsModule::HyperboloidalScriInvestigation:
          fname.append(".scri-investigation-"+std::to_string(data.scri_group));
          break;
        case PhysicsModule::HyperboloidalRadialProfile: {
          char index[8];std::snprintf(index,sizeof(index),"%03d",data.scri_group);
          fname.append(".radial-"+std::string(index));
          break;
        }
        default:
          break;
      }
      fname.append(".hst");

      // open file for output
      FILE *pfile;
      if ((pfile = std::fopen(fname.c_str(),"a")) == nullptr) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
          << std::endl << "Output file '" << fname << "' could not be opened" <<std::endl;
        exit(EXIT_FAILURE);
      }

      // Write header, if it has not been written already
      if (!(data.header_written)) {
        int iout = 1;
        std::fprintf(pfile,"# Athena++ history data\n");
        if (data.physics==PhysicsModule::HyperboloidalBoundaryDynamics) {
          std::fprintf(pfile,"# Max absolute Cartesian component over all scri nodes and RK stages since previous dump.\n");
          std::fprintf(pfile,"# First row of a fresh or zero-step run samples the initialized state; restart windows begin at restored time.\n");
          std::fprintf(pfile,"# Native conformal units; P=K-2Theta. D-Lam and rhs-max are amplitudes, not zero-target errors.\n");
        }
        if(data.physics==PhysicsModule::HyperboloidalShellDiagnostics) {
          constexpr Real edges[5]={.80,.88,.94,.97,1.};
          std::fprintf(pfile,"# Compact radius band [%g,%g). Coordinate-volume weighted native-unit RMS and signed means; field differences from initial reference.\n",edges[data.scri_group],edges[data.scri_group+1]);
        }
        if(data.physics==PhysicsModule::HyperboloidalRadialProfile)
          std::fprintf(pfile,"# Compact radius band [%.17g,%.17g), all points including horizon interiors. Coordinate-volume weighted native-unit RMS and signed means; field differences from initial reference. Zero volume marks a band without grid points.\n",radial_edges[data.scri_group],radial_edges[data.scri_group+1]);
        if(data.physics==PhysicsModule::HyperboloidalScriInvestigation)
          std::fprintf(pfile,"# Signed min/max or absolute maxima over all scri nodes and RK stages since the previous dump. Native units; combinations formed pointwise. Hessians include the existing adjacent bulk support.\n");
        std::fprintf(pfile,"#  [%d]=time      ", iout++);
        std::fprintf(pfile,"[%d]=dt       ", iout++);
        for (int n=0; n<data.nhist; ++n) {
          std::fprintf(pfile,data.physics==PhysicsModule::HyperboloidalScriInvestigation
              ? "[%d]=%s    " : "[%d]=%.10s    ", iout++, data.label[n].c_str());
        }
        std::fprintf(pfile,"\n");                              // terminate line
        data.header_written = true;
      }

      // write history variables
      std::fprintf(pfile, out_params.data_format.c_str(), pm->time);
      std::fprintf(pfile, out_params.data_format.c_str(), pm->dt);
      for (int n=0; n<data.nhist; ++n)
        std::fprintf(pfile, out_params.data_format.c_str(), data.hdata[n]);
      std::fprintf(pfile,"\n"); // terminate line
      std::fclose(pfile);
    }
  } // End loop over hist_data vector

  // increment counters, clean up
  if (out_params.last_time < 0.0) {
    out_params.last_time = pm->time;
  } else {
    out_params.last_time += out_params.dt;
  }
  pin->SetRealExact(out_params.block_name, "last_time", out_params.last_time);
  return;
}
