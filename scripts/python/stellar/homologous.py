'''
    implementation of the self similar collapse from Yahil 1983:

    "it follows that the solution must satisfy a regularity criterion at the sonic point, and this condition determines a unique critical solution. The desired critical solution is obtained by numerically integrating the Euler equation (20), using equations (10) and (21) for M and U. The value of the dimensionless central density D0 is used as a trial parameter in a search for the solution. If D0 is too high, the sonic point is reached with infinite derivatives; and if it is too low, the wind velocity U reaches a subsonic maximum, and then falls to zero at infinity, which is unphysical. Once the wind’s critical sonic point is found, the solution can be integrated through it (with some numerical care), and on to infinity."

    todo: write up more concrete documentation for this soon!
    todo: refactor to include GW80 homologous collapse from `homologous/in_solution.py`, not sure if needed...
            may be useful to show similar behavior at same limit of gamma -> 4/3

'''

import numpy as np
import astropy.constants as const
from scipy.integrate import solve_ivp

#.....nice constants
FOURPI = np.pi * 4
SONIC_EPS = 1e-9 # 0 + epsilon for our sonic point/critical solution
X_MAX = 200 # outer solution for x (before asymptotic behavior)
RTOL, ATOL = 1e-12, 1e-14 # tolerances

#.....differential equations and initial conditions

def _U( X, D, M, gamma): # eq. 21
    return ((4 - 3*gamma) * M) / (FOURPI * (X ** 2) * D)

def _delta( X, D, M, gamma): # isolating a denominator (if D' -> 0, at turn around, if D' -> inf, at sonic point)
    return (gamma * D ** (gamma - 1)) - (_U(X, D, M, gamma) ** 2)

def _f( X, D, M, gamma): # eq. 20, with substitution for U' from differentiating eq. 21
    u = _U(X, D, M, gamma)
    return 2*(u**2)/X + (gamma - 1)*u + (gamma - 1)*(2 - gamma)*X - M/(X**2)

def _rhs( X, y, gamma): # two differential equations in D', m' (from eq 20 + 21, poisson to solve for m')
    D, M = y
    return [ D * _f(X, D, M, gamma) / _delta(X, D, M, gamma), FOURPI * (X**2) * D]

def _V(X, D, M, gamma): # from eq. 18, 21
    return _U(X, D, M, gamma) - (2.0 - gamma) * X

'''
    generates initial conditions for some "guessed" central density, D0.

    assume: 
        - X0 is some small number 
        - a small-x expansion of D, s.t. D = D0 + 0.5 * D2 * X^2 (no linear term as derivative goes to zero for critical solution)
        - solve for D2 using eq. 20 and the appropriate substitutions for U given the small-x def. of V = - 2X/3
        - mass is from "traditional" def. using D0, X0.
'''
def ic( D0, gamma ):

    X0 = 1e-6 # arbitrarily small
    D2 = (2/9 - FOURPI*D0/3) / (gamma * D0**(gamma-2))
    return X0, np.array([D0 + 0.5 * D2 * X0**2, (FOURPI/3) * D0 * (X0**3)]) # X0, D(X0), m0(00)

#.....solving algorithm(s) >> shooting method, bisection, criterion check

def shooting( D0, gamma): # shooting method to find D0 given some initial gamma.

    def near_sonic( X, y ): # e.g. is D' going to inf
        return _delta(X, *y, gamma) / (gamma * y[0] ** (gamma - 1)) - SONIC_EPS

    def turn_around( X, y ): # e.g. is D' -> 0 (or f -> 0)
        return _f(X, *y, gamma)

    # makes sure the event ends the solver, 
    near_sonic.terminal, near_sonic.direction = True, -1
    turn_around.terminal, turn_around.direction = True, +1

    x0, y0 = ic(D0, gamma) # initial conditions
    return solve_ivp( lambda X, y: _rhs(X, y, gamma), [x0, X_MAX], y0, \
                     rtol = RTOL, atol = ATOL, events=[near_sonic, turn_around], dense_output=True)
    

def check_sol( D0, gamma ): # checks which part of the solution our shooting method is approaching
    
    # shoot with our trial value of central density
    sol = shooting(D0, gamma)

    # which of our events triggered?
    sonic, turnaround =  sol.t_events[0].size > 0, sol.t_events[1].size > 0

    if (sonic and turnaround): # if both have occurred, did we reach the sonic point first?
        return sol.t_events[0][0] < sol.t_events[1][0]
    if (sonic or turnaround): # have we reached the sonic point?
        return sonic 
    return sol.status == -1 # did the integrator fail?? we check here


def bisection( gamma, D0_low = 0.1, D0_upper = 15, n = 5000, eps = 1e-15):
    
    D0 = np.linspace(D0_low, D0_upper, n) # range of central densities to try, from tab. 2
    results = [check_sol(D, gamma) for D in D0] # results of shooting method
    
    # finds the initial bracket
    i = next((k for k in range(n - 1) if not results[k] and results[k + 1]), None)
    if i is None:
        raise RuntimeError("could not bracket the critical central density D0")
    
    # bisetion, with small tolerance eps
    lo, hi = D0[i], D0[i + 1]
    while hi - lo > eps * hi:
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if check_sol(mid, gamma) else (mid, hi)

    return lo, hi # returns best value of D0! 

#.....full integration across sonic point!

'''
    l'hopital to cross the sonic point (e.g. "numerical care" in the paper)

        assume D' -> 0/0 at the sonic point, so we want to find the limit using l'hopital, 
        s.t. for D' = Df/delta,  we find D' -> D f'/delta' and then solve for D' using 
        the quadratic eq. to find roots!
'''

def cross_sonic( X, D, M, gamma ):

    g = gamma

    U = _U(X, D, M, g)
    a, b = 4 - 3 * g - 2 * U / X, U / D
    c1 = 4 * U / X + (g - 1)
    A1, B1 = -2 * U * a, g * (g - 1) * D ** (g - 2) + 2 * U * b
    A2 = c1 * a - 2 * U**2 / X**2 + (g - 1) * (2 - g) - FOURPI * D + 2 * M / X**3
    B2 = -c1 * b
    p, q = A1 - D * B2, -D * A2
    disc = p * p - 4 * B1 * q # discriminant for quad. eq.

    if disc < 0:
        raise RuntimeError("complex slopes at the sonic point")
    roots = [(-p + sgn * np.sqrt(disc)) / (2 * B1) for sgn in (-1, 1)]
    good = [s for s in roots if A1 + B1 * s < 0]
    if len(good) != 1:
        raise RuntimeError("could not select the transonic branch")
    return good[0]


def full_sol( gamma ): # now we finally solve for the full solution

    dlo, dhi = bisection(gamma) # finding D0 through bisection method
    D0_actual = (dlo + dhi) / 2
    inner = shooting(dhi, gamma) # now we use shooting method to reach sonic point (solve_ivp)

    # edge case
    if inner.t_events[0].size == 0:
        raise RuntimeError("inner integration did not reach the sonic point")
    
    # edge of our inner core (X, D, M) at sonic point
    Xs = inner.t_events[0][0]
    Ds, Ms = inner.y_events[0][0]
    
    D_prime = cross_sonic(Xs, Ds, Ms, gamma) # getting slope at sonic point (D')

    dX = 1e-6 # some small shift past the sonic point
    outer_ic =  np.array([Ds + (dX * D_prime), Ms + dX * FOURPI * Xs**2 * Ds]) # initial conditions to solve for outer core

    def near_sonic_again( X, y ): 
        return _delta(X, *y, gamma)
    
    near_sonic_again.terminal, near_sonic_again.direction = True, +1

    outer = solve_ivp(lambda X, y: _rhs(X, y, gamma), [Xs + dX, X_MAX], outer_ic, \
                    rtol = RTOL, atol = ATOL, events = near_sonic_again, \
                    dense_output=True)
    
    return D0_actual, [inner.t[0], Xs, outer.t[-1]], inner.sol, outer.sol


#.....building the dimensionless profile, then assigning some dimensionful solution + initial time before bounce/collapse

def profile( gamma, X ):

    # getting our solution and bounds
    D0, bounds, inner_sol, outer_sol = full_sol(gamma)

    D, V, M = np.zeros(X.size), np.zeros(X.size), np.zeros(X.size)

    # in to the center (X << 1; eq. 23, mass from density)
    core = X < bounds[0] 
    if core.sum() > 0:
        D[core] = D0
        V[core] = -2.0 * X[core] / 3.0
        M[core] = (FOURPI/3.) * D0 * X[core] ** 3 

    # inner core (ivp)
    inner = (X >= bounds[0]) & (X < bounds[1])
    if inner.sum() > 0:
        D[inner], M[inner] = inner_sol(X[inner])
        V[inner] = _V(X[inner], D[inner], M[inner], gamma)

    # outer core (ivp)
    outer = (X >= bounds[1]) & (X < bounds[2])
    if outer.sum() > 0:
        D[outer], M[outer] = outer_sol(X[outer])
        V[outer] = _V(X[outer], D[outer], M[outer], gamma)

    # envelope (X >> 1; eq. 12-14)
    env = (X >= bounds[2])
    if env.sum() > 0:
        Denv, Menv = outer_sol(bounds[2]) # edge of ivp solution (e.g. continious)
        Venv = _V(bounds[2], Denv, Menv, gamma)
        Xnorm = X[env] / bounds[2]
    
        D[env] = Denv * Xnorm ** (-2 /(2 - gamma))
        V[env] = Venv * Xnorm ** ((gamma - 1) / ( 2 - gamma))
        M[env] = Menv * Xnorm ** ((4 - 3*gamma) / ( 2 - gamma))

    return D, V, M

def yahil_profile( r, t0, pc, rhoc, gamma, Cv = 1.0):

    kappa = pc / (rhoc ** gamma) # set a physical scale based on central pressure and density...
    # todo: is there a more physical/intuitive way to determine kappa? maybe for some msun, rhoc, etc.
    G = const.G.cgs.value
    R = const.R.cgs.value

    scaling = (kappa ** -0.5) * (G ** ((gamma - 1.) / 2.)) * (t0 ** (gamma - 2.))
    X = r * scaling

    D, V, _ = profile(gamma, X)

    rho = D / (G * (t0 ** 2))
    vel = np.sqrt(kappa) * (G ** ((1. - gamma) / 2.)) * (t0 ** (1. - gamma)) * V
    press = kappa * (rho ** gamma)
    eps = press / ((gamma - 1.) * rho)
    ye = 0.5 * np.ones(r.size)
    temp = eps / Cv # from specific heat capacity (assumed Cv = 1.0 like GW80 solution). 
    # the pipeline needs these but they're zero for homologous/self-similar collapses.
    omega, abar, zbar = np.zeros(r.size), np.zeros(r.size), np.zeros(r.size)

    yahil = np.column_stack([
            r,
            vel,
            rho,
            press,
            ye,
            temp,
            eps,
            omega,
            abar,
            zbar
        ])
    
    return yahil