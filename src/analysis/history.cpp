// © 2022. Triad National Security, LLC. All rights reserved.  This
// program was produced under U.S. Government contract
// 89233218CNA000001 for Los Alamos National Laboratory (LANL), which
// is operated by Triad National Security, LLC for the U.S.
// Department of Energy/National Nuclear Security Administration. All
// rights in the program are reserved by Triad National Security, LLC,
// and the U.S. Department of Energy/National Nuclear Security
// Administration. The Government is granted for itself and others
// acting on its behalf a nonexclusive, paid-up, irrevocable worldwide
// license in this material to reproduce, prepare derivative works,
// distribute copies to the public, perform publicly and display
// publicly, and to permit others to do so.

#include "history.hpp"
#include "analysis/analysis.hpp"
#include "geometry/geometry.hpp"
#include "geometry/geometry_utils.hpp"
#include "history_utils.hpp"
#include "microphysics/eos_phoebus/eos_phoebus.hpp"
#include "phoebus_utils/relativity_utils.hpp"
#include "phoebus_utils/robust.hpp"
#include <interface/sparse_pack.hpp>
#include <parthenon/package.hpp>

namespace History {

Real ReduceMassAccretionRate(MeshData<Real> *md) {
  const auto ib = md->GetBoundsI(IndexDomain::interior);
  const auto jb = md->GetBoundsJ(IndexDomain::interior);
  const auto kb = md->GetBoundsK(IndexDomain::interior);

  Mesh *pmesh = md->GetMeshPointer();
  auto &pars = pmesh->packages.Get("geometry")->AllParams();
  const Real xh = pars.Get<Real>("xh");

  namespace p = fluid_prim;
  const std::vector<std::string> vars({p::density::name(), p::velocity::name()});

  PackIndexMap imap;
  auto pack = md->PackVariables(vars, imap);

  const int prho = imap[p::density::name()].first;
  const int pvel_lo = imap[p::velocity::name()].first;
  const int pvel_hi = imap[p::velocity::name()].second;

  auto geom = Geometry::GetCoordinateSystem(md);

  Real result = 0.0;
  parthenon::par_reduce(
      parthenon::LoopPatternMDRange(), "Phoebus History for Mass Accretion Rate",
      DevExecSpace(), 0, pack.GetDim(5) - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i, Real &lresult) {
        const auto &coords = pack.GetCoords(b);
        if (coords.Xf<1>(i) <= xh && xh < coords.Xf<1>(i + 1)) {
          const Real dx1 = coords.CellWidthFA(X1DIR, k, j, i);
          const Real dx2 = coords.CellWidthFA(X2DIR, k, j, i);
          const Real dx3 = coords.CellWidthFA(X3DIR, k, j, i);

          // interp to make sure we're getting the horizon correct
          auto m = (CalcMassFlux(pack, geom, prho, pvel_lo, pvel_hi, b, k, j, i + 1) -
                    CalcMassFlux(pack, geom, prho, pvel_lo, pvel_hi, b, k, j, i - 1)) /
                   (2.0 * dx1);
          auto flux = (CalcMassFlux(pack, geom, prho, pvel_lo, pvel_hi, b, k, j, i) +
                       (xh - coords.Xc<1>(i)) * m) *
                      dx2 * dx3;

          lresult += flux;
        } else {
          lresult += 0.0;
        }
      },
      result);
  return result;
} // mass accretion

Real ReduceJetEnergyFlux(MeshData<Real> *md) {
  const auto ib = md->GetBoundsI(IndexDomain::interior);
  const auto jb = md->GetBoundsJ(IndexDomain::interior);
  const auto kb = md->GetBoundsK(IndexDomain::interior);

  Mesh *pmesh = md->GetMeshPointer();
  auto &pars = pmesh->packages.Get("geometry")->AllParams();
  const Real xh = pars.Get<Real>("xh");

  namespace p = fluid_prim;
  const std::vector<std::string> vars(
      {p::density::name(), p::bfield::name(), p::velocity::name()});

  PackIndexMap imap;
  auto pack = md->PackVariables(vars, imap);

  const int prho = imap[p::density::name()].first;
  const int pvel_lo = imap[p::velocity::name()].first;
  const int pvel_hi = imap[p::velocity::name()].second;
  const int pb_lo = imap[p::bfield::name()].first;
  const int pb_hi = imap[p::bfield::name()].second;

  auto geom = Geometry::GetCoordinateSystem(md);

  const Real sigma_cutoff = pmesh->packages.Get("fluid")->Param<Real>("sigma_cutoff");

  Real result = 0.0;
  parthenon::par_reduce(
      parthenon::LoopPatternMDRange(), "Phoebus History for Jet Energy Flux",
      DevExecSpace(), 0, pack.GetDim(5) - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i, Real &lresult) {
        const auto &coords = pack.GetCoords(b);
        const Real sigma = CalcMagnetization(pack, geom, pvel_lo, pvel_hi, pb_lo, pb_hi,
                                             prho, b, k, j, i);
        if (coords.Xf<1>(i) <= xh && xh < coords.Xf<1>(i + 1) && sigma > sigma_cutoff) {
          const Real dx1 = coords.CellWidthFA(X1DIR, k, j, i);
          const Real dx2 = coords.CellWidthFA(X2DIR, k, j, i);
          const Real dx3 = coords.CellWidthFA(X3DIR, k, j, i);

          // interp to make sure we're getting the horizon correct
          auto m = (CalcEMEnergyFlux(pack, geom, pvel_lo, pvel_hi, pb_lo, pb_hi, b, k, j,
                                     i + 1) -
                    CalcEMEnergyFlux(pack, geom, pvel_lo, pvel_hi, pb_lo, pb_hi, b, k, j,
                                     i - 1)) /
                   (2.0 * dx1);
          auto flux =
              (CalcEMEnergyFlux(pack, geom, pvel_lo, pvel_hi, pb_lo, pb_hi, b, k, j, i) +
               (xh - coords.Xc<1>(i)) * m) *
              dx2 * dx3;

          lresult += flux;
        } else {
          lresult += 0.0;
        }
      },
      result);
  return result;

} // JetEnergyFlux

Real ReduceJetMomentumFlux(MeshData<Real> *md) {
  const auto ib = md->GetBoundsI(IndexDomain::interior);
  const auto jb = md->GetBoundsJ(IndexDomain::interior);
  const auto kb = md->GetBoundsK(IndexDomain::interior);

  Mesh *pmesh = md->GetMeshPointer();
  auto &pars = pmesh->packages.Get("geometry")->AllParams();
  const Real xh = pars.Get<Real>("xh");

  namespace p = fluid_prim;
  const std::vector<std::string> vars(
      {p::density::name(), p::bfield::name(), p::velocity::name()});

  PackIndexMap imap;
  auto pack = md->PackVariables(vars, imap);

  const int prho = imap[p::density::name()].first;
  const int pvel_lo = imap[p::velocity::name()].first;
  const int pvel_hi = imap[p::velocity::name()].second;
  const int pb_lo = imap[p::bfield::name()].first;
  const int pb_hi = imap[p::bfield::name()].second;

  auto geom = Geometry::GetCoordinateSystem(md);

  const Real sigma_cutoff = pmesh->packages.Get("fluid")->Param<Real>("sigma_cutoff");

  Real result = 0.0;
  parthenon::par_reduce(
      parthenon::LoopPatternMDRange(), "Phoebus History for Jet Momentum Flux",
      DevExecSpace(), 0, pack.GetDim(5) - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i, Real &lresult) {
        const auto &coords = pack.GetCoords(b);
        const Real sigma = CalcMagnetization(pack, geom, pvel_lo, pvel_hi, pb_lo, pb_hi,
                                             prho, b, k, j, i);
        if (coords.Xf<1>(i) <= xh && xh < coords.Xf<1>(i + 1) && sigma > sigma_cutoff) {
          const Real dx1 = coords.CellWidthFA(X1DIR, k, j, i);
          const Real dx2 = coords.CellWidthFA(X2DIR, k, j, i);
          const Real dx3 = coords.CellWidthFA(X3DIR, k, j, i);

          // interp to make sure we're getting the horizon correct
          auto m = (CalcEMMomentumFlux(pack, geom, pvel_lo, pvel_hi, pb_lo, pb_hi, b, k,
                                       j, i + 1) -
                    CalcEMMomentumFlux(pack, geom, pvel_lo, pvel_hi, pb_lo, pb_hi, b, k,
                                       j, i - 1)) /
                   (2.0 * dx1);
          auto flux = (CalcEMMomentumFlux(pack, geom, pvel_lo, pvel_hi, pb_lo, pb_hi, b,
                                          k, j, i) +
                       (xh - coords.Xc<1>(i)) * m) *
                      dx2 * dx3;

          lresult += flux;
        } else {
          lresult += 0.0;
        }
      },
      result);
  return result;

} // ReduceJetMomentumFlux

Real ReduceMagneticFluxPhi(MeshData<Real> *md) {
  const auto ib = md->GetBoundsI(IndexDomain::interior);
  const auto jb = md->GetBoundsJ(IndexDomain::interior);
  const auto kb = md->GetBoundsK(IndexDomain::interior);

  Mesh *pmesh = md->GetMeshPointer();
  auto &pars = pmesh->packages.Get("geometry")->AllParams();
  const Real xh = pars.Get<Real>("xh");

  namespace c = fluid_cons;
  const std::vector<std::string> vars({c::bfield::name()});

  PackIndexMap imap;
  auto pack = md->PackVariables(vars, imap);

  const int cb_lo = imap[c::bfield::name()].first;

  auto geom = Geometry::GetCoordinateSystem(md);

  Real result = 0.0;
  parthenon::par_reduce(
      parthenon::LoopPatternMDRange(), "Phoebus History for Jet Magnetic Flux Phi",
      DevExecSpace(), 0, pack.GetDim(5) - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i, Real &lresult) {
        const auto &coords = pack.GetCoords(b);
        if (coords.Xf<1>(i) <= xh && xh < coords.Xf<1>(i + 1)) {
          const Real dx1 = coords.CellWidthFA(X1DIR, k, j, i + 1);
          const Real dx2 = coords.CellWidthFA(X2DIR, k, j, i + 1);
          const Real dx3 = coords.CellWidthFA(X3DIR, k, j, i + 1);

          // interp to make sure we're getting the horizon correct
          auto m = (CalcMagneticFluxPhi(pack, geom, cb_lo, b, k, j, i + 1 + 1) -
                    CalcMagneticFluxPhi(pack, geom, cb_lo, b, k, j, i - 1 + 1)) /
                   (2.0 * dx1);
          auto flux = (CalcMagneticFluxPhi(pack, geom, cb_lo, b, k, j, i + 1) +
                       (xh - coords.Xc<1>(i + 1)) * m) *
                      dx2 * dx3;

          lresult += flux;
        } else {
          lresult += 0.0;
        }
      },
      result);
  return 0.5 * result; // 0.5 \int detg B^r dx2 dx3
} // Phi

// SN analysis
// ReduceLocalizationFunction is not used currently. However this function returns
// normalization function that is used for localizing quantities at the center, or at some
// particular case. For example SN diagnostics oftec computes quantities at 400 km.
void ReduceLocalizationFunction(MeshData<Real> *md) {
  const auto ib = md->GetBoundsI(IndexDomain::interior);
  const auto jb = md->GetBoundsJ(IndexDomain::interior);
  const auto kb = md->GetBoundsK(IndexDomain::interior);
  namespace diag = diagnostic_variables;
  using parthenon::MakePackDescriptor;
  auto *pmb = md->GetParentPointer();
  Mesh *pmesh = md->GetMeshPointer();
  auto &resolved_pkgs = pmesh->resolved_packages;
  const int ndim = pmesh->ndim;

  static auto desc = MakePackDescriptor<diag::localization_function>(resolved_pkgs.get());
  auto v = desc.GetPack(md);
  const int nblocks = v.GetNBlocks();
  auto geom = Geometry::GetCoordinateSystem(md);
  auto analysis = pmb->packages.Get("analysis").get();
  const Real sigma = analysis->Param<Real>("sigma");

  parthenon::par_for(
      parthenon::LoopPatternMDRange(), "Central Density for SN", DevExecSpace(), 0,
      nblocks - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        auto &coords = v.GetCoordinates(b);
        const Real x[3] = {coords.Xc<1>(k, j, i), coords.Xc<2>(k, j, i),
                           coords.Xc<3>(k, j, i)};
        Real gam[3][3];
        Real r2 = 0;
        geom.Metric(CellLocation::Cent, 0, k, j, i, gam);
        for (int n = 0; n < 3; ++n) {
          for (int m = 0; m < 3; ++m) {
            r2 += gam[n][m] * x[n] * x[m];
          }
        }
        v(b, diag::localization_function(), k, j, i) = std::exp(-r2 / sigma / sigma);
      });

} // exp

// This function calculates mass accretion rate which I defined as
// Mdot=Int(dV*d/dx^i{detg*rho*U^i}) where detg is the determinant of four metric, U is
// four-velocity, and dV=d^3x

// TODO: check implementation of this and other ccsne diagnostics (law)
Real CalculateMdot(MeshData<Real> *md, Real rc, bool gain) {
  const auto ib = md->GetBoundsI(IndexDomain::interior);
  const auto jb = md->GetBoundsJ(IndexDomain::interior);
  const auto kb = md->GetBoundsK(IndexDomain::interior);
  namespace c = fluid_cons;
  using parthenon::MakePackDescriptor;
  auto *pmb = md->GetParentPointer();
  Mesh *pmesh = md->GetMeshPointer();
  auto &resolved_pkgs = pmesh->resolved_packages;
  const int ndim = pmesh->ndim;
  using parthenon::PDOpt;
  static auto desc = MakePackDescriptor<c::density, internal_variables::GcovHeat,
                                        internal_variables::GcovCool>(
      resolved_pkgs.get(), {}, {PDOpt::WithFluxes});
  auto v = desc.GetPack(md);

  const int nblocks = v.GetNBlocks();
  auto geom = Geometry::GetCoordinateSystem(md);
  Real result = 0.0;

  auto rad = pmb->packages.Get("radiation").get();
  const bool rad_active = rad->Param<bool>("active");
  bool do_gain_calc = false; // just in case rad isn't active
  if (rad_active) {
    rad->Param<bool>("do_gain_calc");
  }
  bool do_gain = false;

  if (rad_active && do_gain_calc) {
    const parthenon::AllReduce<bool> *pdo_gain_reducer =
        rad->MutableParam<parthenon::AllReduce<bool>>("do_gain_reducer");
    do_gain = pdo_gain_reducer->val;
  }
  auto progenitor = pmb->packages.Get("progenitor").get();
  // TODO: should this be defined as a radius, or calculated in-code?
  const Real inside_pns_threshold = progenitor->Param<Real>("inside_pns_threshold");
  const Real net_heat_threshold = progenitor->Param<Real>("net_heat_threshold");

  parthenon::par_reduce(
      parthenon::LoopPatternMDRange(), "Calculates mass accretion rate (SN)",
      DevExecSpace(), 0, nblocks - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i, Real &lresult) {
        const auto &coords = v.GetCoordinates(b);
        const Real vol = coords.CellVolume(k, j, i);

        Real C[Geometry::NDFULL];
        geom.Coords(CellLocation::Cent, b, k, j, i, C);
        Real r = std::sqrt(C[1] * C[1] + C[2] * C[2] + C[3] * C[3]);
        if (r <= rc) {
          if (gain) {
            bool is_netheat = ((v(b, internal_variables::GcovHeat(), k, j, i) -
                                v(b, internal_variables::GcovCool(), k, j, i)) >
                               net_heat_threshold); // checks that in the gain region
            bool is_inside_pns = (r < inside_pns_threshold); // checks that inside PNS
            if (do_gain && (is_inside_pns || is_netheat)) {

              lresult += -ComputeDivInPillbox(
                  ndim, b, k, j, i, coords, [=](int b, int dir, int k, int j, int i) {
                    return v.flux(b, dir, c::density(), k, j, i);
                  });
            } else {
              lresult += 0;
            }

          } else {
            lresult += -ComputeDivInPillbox(
                ndim, b, k, j, i, coords, [=](int b, int dir, int k, int j, int i) {
                  return v.flux(b, dir, c::density(), k, j, i);
                });
          }

        } else {
          lresult += 0.0;
        }
      },
      Kokkos::Sum<Real>(result));
  return result;
} // mdot

// using the method of Shankar et al. 2026 + Kaustan et al. 2015 bounding criterion
Real CalculateExplosionEnergy(MeshData<Real> *md) {

  // coords/bounds
  const auto ib = md->GetBoundsI(IndexDomain::interior);
  const auto jb = md->GetBoundsJ(IndexDomain::interior);
  const auto kb = md->GetBoundsK(IndexDomain::interior);

  // namespaces, etc.
  using parthenon::MakePackDescriptor;
  namespace p = fluid_prim;
  auto *pmb = md->GetParentPointer();
  Mesh *pmesh = md->GetMeshPointer();

  // can add comoving magnetic field if desired later
  // we also need the lapse to get the time dependent velocity
  auto &resolved_pkgs = pmesh->resolved_packages;
  static auto desc = MakePackDescriptor<p::density, p::ye, p::temperature, p::velocity>(
      resolved_pkgs.get());

  auto v = desc.GetPack(md);
  const int nblocks = v.GetNBlocks();

  // needed because our conserved variables are densitized
  auto geom = Geometry::GetCoordinateSystem(md);
  // also getting the eos package (on device) for sie/pressure calc
  auto eos = pmb->packages.Get("eos")->Param<Microphysics::EOS::EOS>("d.EOS");
  // lowest possible enthalpy, h -> hmin > 0 instead of h -> 1
  auto h_min = pmb->packages.Get("eos")->Param<Real>("h_min");

  const bool is_monopole_cart =
      (typeid(PHOEBUS_GEOMETRY) == typeid(Geometry::MonopoleCart));
  const bool is_monopole_sph =
      (typeid(PHOEBUS_GEOMETRY) == typeid(Geometry::MonopoleSph));

  Real result;

  parthenon::par_reduce(
      parthenon::LoopPatternMDRange(),
      "Calculates total explosion energy for progenitor.", DevExecSpace(), 0, nblocks - 1,
      kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i, Real &lresult) {
        // getting eos quantities
        Real lambda[2];
        lambda[0] = v(b, p::ye(), k, j, i);
        const Real P = eos.PressureFromDensityTemperature(
            v(b, p::density(), k, j, i), v(b, p::temperature(), k, j, i), lambda);
        const Real eps = eos.InternalEnergyFromDensityTemperature(
            v(b, p::density(), k, j, i), v(b, p::temperature(), k, j, i), lambda);
        const Real eps0 = eos.InternalEnergyFromDensityTemperature(
            v(b, p::density(), k, j, i), eos.MinimumTemperature(), lambda);
        const Real eps_th = eps - eps0;

        const Real rho = v(b, p::density(), k, j, i);

        // enthalpy and u^t
        const Real h = 1 + eps_th + robust::ratio(P, rho);
        const Real vcon[3] = {v(b, p::velocity(0), k, j, i),
                              v(b, p::velocity(1), k, j, i),
                              v(b, p::velocity(2), k, j, i)};
        const Real W =
            phoebus::GetLorentzFactor(vcon, geom, CellLocation::Cent, b, k, j, i);

        Real u[Geometry::NDFULL];                      // four velocity (contravariant)
        Real gcov[Geometry::NDFULL][Geometry::NDFULL]; // full metric (covariant)
        phoebus::GetFourVelocity(vcon, geom, CellLocation::Cent, b, k, j, i, u);
        geom.SpacetimeMetric(CellLocation::Cent, b, k, j, i, gcov);

        // lowering index with full metric...
        Real ut = 0.;
        for (int mu = 0; mu < Geometry::NDFULL; ++mu)
          ut += gcov[0][mu] * u[mu];

        // calculated bounded criterion (-h u_t > 1) over full region
        const bool unbound = (-1. * h * ut) > 1.;

        // d^3x for integral
        const auto &coords = v.GetCoordinates(b);
        const Real vol = coords.CellVolume(k, j, i);

        const Real detg = geom.DetGamma(CellLocation::Cent, b, k, j, i); // sqrt of gamma

        // we also want to make sure radial velocity > 0 (maybe not necessary?)
        Real vr = 0.; // todo: make more robust later

        if (is_monopole_sph) {
          vr = vcon[0];
        } else if (is_monopole_cart) {
          Real X[Geometry::NDFULL];
          geom.Coords(CellLocation::Cent, b, k, j, i, X);
          // not super robust to GR cases, maybe sufficent for ccsne
          vr =
              X[1] * vcon[0] + X[2] * vcon[1] + X[3] * vcon[2]; // projection to cartesian
        }

        if (unbound && vr > 0.) {
          lresult += ((W - 1.) + (W * eps_th)) * rho * detg * vol; // Ekin + Eth
        }
      },
      result);

  return result;
} // explosion energy

// method from Shankar et al. 2026
// TODO: why isn't this working correctly?? double check calculations
Real CalculateEjectaMass(MeshData<Real> *md) {

  // namespaces, etc.
  using parthenon::MakePackDescriptor;
  namespace p = fluid_prim;
  auto *pmb = md->GetParentPointer();
  Mesh *pmesh = md->GetMeshPointer();

  // pull in progenitor properties, bounce criterion
  auto progen = pmb->packages.Get("progenitor").get(); // actual progenitor package
  auto post_bounce = progen->Param<bool>("post_bounce");

  // if we haven't bounced, save memory/calculation time
  if (!post_bounce) {
    return 0.0;
  }

  // also getting the eos package (on device) for sie/pressure calc
  auto eos = pmb->packages.Get("eos")->Param<Microphysics::EOS::EOS>("d.EOS");
  // lowest possible enthalpy, h -> hmin > 0 instead of h -> 1
  auto h_min = pmb->packages.Get("eos")->Param<Real>("h_min");

  // coords/bounds
  const auto ib = md->GetBoundsI(IndexDomain::interior);
  const auto jb = md->GetBoundsJ(IndexDomain::interior);
  const auto kb = md->GetBoundsK(IndexDomain::interior);

  // can add comoving magnetic field if desired later
  // we also need the lapse to get the time dependent velocity
  auto &resolved_pkgs = pmesh->resolved_packages;
  static auto desc = MakePackDescriptor<p::density, p::ye, p::temperature, p::velocity>(
      resolved_pkgs.get());

  auto v = desc.GetPack(md);
  const int nblocks = v.GetNBlocks();

  // needed because our conserved variables are densitized
  auto geom = Geometry::GetCoordinateSystem(md);

  Real result;

  parthenon::par_reduce(
      parthenon::LoopPatternMDRange(), "Calculates ejecta mass for progenitor.",
      DevExecSpace(), 0, nblocks - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i, Real &lresult) {
        // getting eos quantities
        Real lambda[2];
        lambda[0] = v(b, p::ye(), k, j, i);
        const Real P = eos.PressureFromDensityTemperature(
            v(b, p::density(), k, j, i), v(b, p::temperature(), k, j, i), lambda);
        const Real eps = eos.InternalEnergyFromDensityTemperature(
            v(b, p::density(), k, j, i), v(b, p::temperature(), k, j, i), lambda);
        const Real eps0 = eos.InternalEnergyFromDensityTemperature(
            v(b, p::density(), k, j, i), eos.MinimumTemperature(), lambda);
        const Real eps_th = eps - eps0;

        const Real rho = v(b, p::density(), k, j, i);

        // enthalpy and u^t
        const Real h = 1 + eps_th + robust::ratio(P, rho);
        const Real vcon[3] = {v(b, p::velocity(0), k, j, i),
                              v(b, p::velocity(1), k, j, i),
                              v(b, p::velocity(2), k, j, i)};
        const Real W =
            phoebus::GetLorentzFactor(vcon, geom, CellLocation::Cent, b, k, j, i);

        Real u[Geometry::NDFULL];                      // four velocity (contravariant)
        Real gcov[Geometry::NDFULL][Geometry::NDFULL]; // full metric (covariant)
        phoebus::GetFourVelocity(vcon, geom, CellLocation::Cent, b, k, j, i, u);
        geom.SpacetimeMetric(CellLocation::Cent, b, k, j, i, gcov);

        // lowering index with full metric...
        Real ut = 0.;
        for (int mu = 0; mu < Geometry::NDFULL; ++mu)
          ut += gcov[0][mu] * u[mu];

        // calculated bounded criterion (-h u_t > 1) over full region
        const bool unbound = (-1. * h * ut) > 1.;

        const Real detg = geom.DetGamma(CellLocation::Cent, b, k, j, i); // sqrt of gamma

        // d^3x for integral
        const auto &coords = v.GetCoordinates(b);
        const Real vol = coords.CellVolume(k, j, i);

        if (unbound) {
          lresult += W * rho * detg * vol;
        }
      },
      result);
  return result;
} // ejecta mass

// method from Perego et al. 2015, Shankar et al. 2026
// assume that PNS boundary at the isosurface where rho ~ 1e11 g/cc
Real CalculatePNSRadius(MeshData<Real> *md) {

  // namespaces, etc.
  using parthenon::MakePackDescriptor;
  namespace p = fluid_prim;
  auto *pmb = md->GetParentPointer();
  Mesh *pmesh = md->GetMeshPointer();

  // pull in progenitor properties, bounce + pns criterion
  auto progen = pmb->packages.Get("progenitor").get(); // actual progenitor package
  auto post_bounce = progen->Param<bool>("post_bounce");
  auto pns_rho = progen->Param<Real>("pns_surf_rho");
  auto pns_tol = progen->Param<Real>("pns_surf_tol");
  auto pns_rad = progen->MutableParam<Real>("pns_avg_rad");

  const bool is_monopole_cart =
      (typeid(PHOEBUS_GEOMETRY) == typeid(Geometry::MonopoleCart));
  const bool is_monopole_sph =
      (typeid(PHOEBUS_GEOMETRY) == typeid(Geometry::MonopoleSph));

  // if we haven't bounced, save memory/calculation time
  if (!post_bounce) {
    return 0.0;
  }

  // coords/bounds
  const auto ib = md->GetBoundsI(IndexDomain::interior);
  const auto jb = md->GetBoundsJ(IndexDomain::interior);
  const auto kb = md->GetBoundsK(IndexDomain::interior);

  // just the density!
  auto &resolved_pkgs = pmesh->resolved_packages;
  static auto desc = MakePackDescriptor<p::density>(resolved_pkgs.get());

  auto v = desc.GetPack(md);
  const int nblocks = v.GetNBlocks();
  auto geom = Geometry::GetCoordinateSystem(md);

  // probably makes most sense that we include the maximum average radius?
  // min max here, max over mpi reduction in history (e.g. progenitordata.cpp)
  typename Kokkos::MinMax<Real>::value_type minmax;

  parthenon::par_reduce(
      parthenon::LoopPatternMDRange(), "Calculates PNS radius (avg.) for progenitor.",
      DevExecSpace(), 0, nblocks - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i,
                    typename Kokkos::MinMax<Real>::value_type &lminmax) {
        const Real rho = v(b, p::density(), k, j, i);
        const bool is_pns_surf =
            rho >= (1. - pns_tol) * pns_rho && rho <= (1. + pns_tol) * pns_rho ? true
                                                                               : false;

        if (is_pns_surf) {

          Real X[Geometry::NDFULL];
          geom.Coords(CellLocation::Cent, b, k, j, i, X);
          Real r = 0;

          if (is_monopole_sph) {
            r = std::abs(X[1]);
          } else if (is_monopole_cart) {
            // calculate the radius
            r = std::sqrt(X[1] * X[1] + X[2] * X[2] + X[3] * X[3]);
          }

          lminmax.min_val = r < lminmax.min_val ? r : lminmax.min_val;
          lminmax.max_val = r > lminmax.max_val ? r : lminmax.max_val;
        }
      },
      Kokkos::MinMax<Real>(minmax));

  // shouldn't need an mpi reduction here since the history framework does that...?
  // radius is either average or if no new radius found, retain existing value.
  const Real avg_rad = ((minmax.min_val + minmax.max_val) / 2);

  if (avg_rad > 0.) {
    progen->UpdateParam<Real>("pns_avg_rad", avg_rad);
  }

  return progen->Param<Real>("pns_avg_rad");
} // PNS radius

// TODO: also debug this, seems like mass values are several oom too high??
Real CalculatePNSMass(MeshData<Real> *md) {

  // namespaces, etc.
  using parthenon::MakePackDescriptor;
  namespace p = fluid_prim;
  namespace c = fluid_cons;
  auto *pmb = md->GetParentPointer();
  Mesh *pmesh = md->GetMeshPointer();

  // pull in progenitor properties, bounce + pns criterion
  auto progen = pmb->packages.Get("progenitor").get(); // actual progenitor package
  auto post_bounce = progen->Param<bool>("post_bounce");
  auto pns_rad = progen->Param<Real>("pns_avg_rad");

  // if we haven't bounced, save memory/calculation time
  if (!post_bounce) {
    return 0.0;
  }

  // coords/bounds
  const auto ib = md->GetBoundsI(IndexDomain::interior);
  const auto jb = md->GetBoundsJ(IndexDomain::interior);
  const auto kb = md->GetBoundsK(IndexDomain::interior);

  // just the density!
  auto &resolved_pkgs = pmesh->resolved_packages;
  static auto desc = MakePackDescriptor<c::density>(resolved_pkgs.get());

  auto v = desc.GetPack(md);
  const int nblocks = v.GetNBlocks();
  auto geom = Geometry::GetCoordinateSystem(md);

  Real result;

  parthenon::par_reduce(
      parthenon::LoopPatternMDRange(), "Calculates PNS mass for progenitor.",
      DevExecSpace(), 0, nblocks - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i, Real &lresult) {
        // calculate the radius
        Real X[Geometry::NDFULL];
        geom.Coords(CellLocation::Cent, b, k, j, i, X);
        const Real r = std::sqrt(X[1] * X[1] + X[2] * X[2] + X[3] * X[3]);

        const auto &coords = v.GetCoordinates(b);
        const Real vol = coords.CellVolume(k, j, i);

        if (r < pns_rad) {
          lresult += v(b, c::density(), k, j, i) * vol;
        }
      },
      result);

  return result;
} // PNS mass

} // namespace History
