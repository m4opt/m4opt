Multimessenger follow-up as an MILP problem
===========================================

Here we document our representation of the multimessenger follow-up problem as a mixed integer linear program.

Problem 1: Fixed exposure time
------------------------------

We receive a :doc:`HEALPix probability sky map <userguide:tutorial/skymaps>` that describes the probability distribution of the true but unknown position of a target of interest as a function of position on the sky. There is a delay between the time that the event occurred and when we can start observations due to the time it takes to uplink commands to the spacecraft, and there is a deadline by which we must complete our observations.

Our telescope can observe any of a set of :math:`n_J` reference fields at predetermined sky locations in order to tile the sky map. For each reference field that we select, our telescope must visit the reference field at least :math:`n_K` times. We have a cadence requirement: each visit of a given reference field must occur at least a time :math:`\gamma` after the previous visit.

Every visit takes a certain amount of exposure time, and it takes a known amount of time to slew between different reference fields. We may only a visit a reference field when it is within the field of regard, the region that constrains where the telescope may point at any given instant of time.

Data preparation
^^^^^^^^^^^^^^^^

1. Construct a discrete 1D grid of times that stretch from the delayed start of observations up to the deadline.

2. Propagate the orbit of the spacecraft to calculate the position of the spacecraft at each time step.

3. For each reference field and each time step, test whether the reference field is within the instantaneous field of regard, creating an observability bit map.

4. Transform the observability bit map into a list of time segments during which each reference field is observable.

5. Discard segments that are shorter than the exposure time.

6. Discard reference fields that have no observable segments.

7. For each reference field, find the HEALPix pixel indices that are within the field's footprint.

8. Select the top 50 reference fields that contain the greatest probability.

9. Discard pixels that are not contained in any reference field.

10. Calculate the slew times between fields.

MILP problem formulation
^^^^^^^^^^^^^^^^^^^^^^^^

Index sets
""""""""""

- :math:`I = \{0, 1, \dots, n_I - 1\}`: pixels
- :math:`J = \{0, 1, \dots, n_J - 1\}`: reference fields
- :math:`K = \{0, 1, \dots, n_K - 1\}`: visits
- :math:`\left(M_j = \{0, 1, \dots, {n_M}_j\}\right)_{j \in J}`: observable segments for reference field :math:`j`
- :math:`\left(J_i = \{0, 1, \dots, {n_J}_i\}\right)_{i \in I}`: set of indices of fields that contain pixel :math:`i`

Parameters
""""""""""

- :math:`\left(\rho_i\right)_{i \in I}`: probability that source is inside pixel :math:`i`
- :math:`\left(\sigma_{jj^\prime}\right)_{j \in J, j^\prime \in J}`: slew time from reference field :math:`j` to reference field :math:`j^\prime`
- :math:`\left(\alpha_{jm}\right)_{j \in J, m \in M}`: start time of observable segment :math:`m` of reference field :math:`j`
- :math:`\left(\omega_{jm}\right)_{j \in J, m \in M}`: end time of observable segment :math:`m` of reference field :math:`j`
- :math:`\epsilon`: exposure time
- :math:`\gamma`: cadence, minimum time between visits
- :math:`\beta`: delay from event time to start of observations
- :math:`\delta`: deadline from event time to end of last observation

Decision variables
""""""""""""""""""

Binary decision variables:

- :math:`\left(p_i\right)_{i \in I}`: pixel :math:`i` is inside the footprint of one or more selected reference fields
- :math:`\left(r_j\right)_{j \in J}`: reference field :math:`j` is selected for observation
- :math:`\left(s_{jkm}\right)_{j \in J, k \in K, m \in M \mid {n_M}_j > 1}`: whether reference field :math:`j` visit :math:`k` occurs in segment :math:`m`

Continuous decision variables:

- :math:`\left(t_{jk}\right)_{j \in J, k \in K}`: midpoint time of observation :math:`j` visit :math:`k`

Constraints
"""""""""""

**Containment.** Only count pixels that are inside one or more reference fields.

.. math::
    :label: fixed-exptime-constraint-containment

    \forall i :\quad p_i \leq \sum_{j \in J_i} r_j

**Cadence.** If a reference field is selected for observation, then enforce a minimum time between visits.

.. math::
    :label: fixed-exptime-constraint-cadence

    \forall k > 1 ,\; j :\quad t_{jk} - t_{j,k-1} \geq (\epsilon + \gamma) r_j

**No overlap.** Observations cannot overlap in time; they must be separated by at least the exposure time plus the slew time.

.. math::
    :label: fixed-exptime-constraint-no-overlap

    \forall j^\prime > j,\; k ,\; k^\prime :\quad \left|t_{jk} - t_{j^\prime k^\prime}\right|  \geq \left(\sigma_{jj^\prime} + \epsilon\right) \left( r_j + r_{j^\prime} - 1\right)

**Field of regard.** An observation of a reference field can only occur while the coordinates of the reference field are within the field of regard.

For fields that have one observable segment (:math:`{n_M}_j = 1`), this constraint is simply an inequality:

.. math::
    :label: fixed-exptime-constraint-for-one

    \forall j ,\; k \;, m \mid {n_M}_j = 1 :\quad \alpha_{jm} + \epsilon / 2 \leq t_{jk} \leq \omega_{jm} - \epsilon / 2

For fields that have more than one observable segment (:math:`{n_M}_j > 1`), we use the decision variable :math:`s_{jkm}` to determine which inequality is satisfied:

.. math::
    :label: fixed-exptime-constraint-for-many

    \forall j ,\; k \;, m \mid {n_M}_j > 1 :\quad s_{jkm} &= 1 \;\Rightarrow\; \alpha_{jm} + \epsilon / 2 \leq t_{jk} \leq \omega_{jm} - \epsilon / 2,

    \sum_m s_{jkm} &\geq 1

Cuts
""""

**Total exposure time.** Although it is implied by other constraints, the constraint that the total exposure time cannot exceed the total available time is found to speed up the search.

.. math::
    :label: fixed-exptime-cut-total-time

    \sum_{j \in J} r_j \leq \frac{\delta - \beta}{\epsilon n_K}

Objective
"""""""""

Maximize the sum of the probability of all of the pixels that are contained within selected fields:

.. math::
    :label: fixed-exptime-objective

    \sum_{i \in I} \rho_i p_i

Problem 2: Filter changes with fixed exposure time
--------------------------------------------------

In this variation, we enforce that every field must be visited for the :math:`k`\ th time before any field is visited for the :math:`(k + 1)`\ th time to allow for length filter changes to occur between visits. The exposure time is fixed for all fields and visits.

MILP problem formulation
^^^^^^^^^^^^^^^^^^^^^^^^

Constraints
"""""""""""

The constraints are slightly different:

**Depth.** Same as above.

**Cadence.** Same as above.

**No overlap.** This is similar to Equation :eq:`fixed-exptime-constraint-no-overlap`, but is broken down into two cases with slightly different left-hand sides. The first case is one sided, so unlike the second it does not relax away once its right-hand side drops to zero; it must instead fall all the way to :math:`-(\delta-\beta)`, the most negative that either visit time can be relative to the other, whenever a field is unselected.

.. math::
    :label: filter-change-constraint-no-overlap

    \forall j \neq j',\; k > 1 :\quad t_{jk} - t_{j^\prime, k-1} &\geq \left(\sigma_{jj^\prime} + \epsilon + \delta - \beta\right) \left( r_j + r_{j^\prime} - 1\right) - \left(\delta - \beta\right)

    \forall j \neq j',\; k :\quad \left|t_{jk} - t_{j^\prime k}\right| &\geq \left(\sigma_{jj^\prime} + \epsilon\right) \left( r_j + r_{j^\prime} - 1\right)

**Field of regard.** Same as above.

Objective
"""""""""

Same as above.

Problem 3: Variable exposure time
---------------------------------

The exposure time needed to detect the source depends on its position and on the bandpass.
The scheduler chooses one exposure time per field and bandpass and uses it on every visit to that field in that bandpass.
A pixel contributes to the objective only when the selected fields reach the required depth in every bandpass.

MILP problem formulation
^^^^^^^^^^^^^^^^^^^^^^^^

Additional index sets and parameters
""""""""""""""""""""""""""""""""""""

- :math:`B` is the set of bandpasses used by the visits. The function :math:`b(k) \in B` assigns a bandpass to visit :math:`k`.
- :math:`n_b = |\{k \in K : b(k) = b\}|` is the number of visits in bandpass :math:`b`.
- :math:`\epsilon_{ib}` is the exposure time needed to detect a source in pixel :math:`i` in bandpass :math:`b`.
- :math:`\epsilon_{\min,b}` is the effective lower bound for bandpass :math:`b`. When visits in a bandpass specify different minima, the largest requested minimum applies to all of them. The scheduler can further tighten this lower bound using the detection thresholds.
- :math:`\epsilon_{\max}` is the common upper bound on exposure time.
- :math:`\tau_k` is the filter exchange time if visits :math:`k-1` and :math:`k` use different bandpasses, and zero otherwise.
- :math:`W` is the span from the first to the last sample on the observing-time grid.

Additional decision variables
"""""""""""""""""""""""""""""

- :math:`e_{jb}` is the exposure time of reference field :math:`j` in bandpass :math:`b`. For compactness, write :math:`h_{jk} = e_{j,b(k)}/2` for half the duration of visit :math:`k` to field :math:`j`.

Constraints
"""""""""""

**Depth.** For a pixel to count, at least one covering field must reach the required depth in each bandpass. The covering field may differ by bandpass.

.. math::
    :label: variable-exptime-constraint-depth

    \forall i \in I,\; b \in B :\quad p_i = 1 \Rightarrow \max_{j \in J_i} e_{jb} \geq \epsilon_{ib}

**Exposure time.** An unselected field has zero exposure time in every bandpass. A selected field meets the bounds in every bandpass.

.. math::
    :label: variable-exptime-constraint-exptime

    \forall j \in J,\; b \in B :\quad \epsilon_{\min,b} r_j \leq e_{jb} \leq \epsilon_{\max} r_j

**Cadence.** Consecutive visits to a field are separated by the cadence and half of each visit's exposure time.

.. math::
    :label: variable-exptime-constraint-cadence

    \forall j \in J,\; k > 0 :\quad t_{jk} - t_{j,k-1} \geq \gamma r_j + h_{jk} + h_{j,k-1}

**No overlap.** Write :math:`q_{jj^\prime} = r_j + r_{j^\prime} - 1` for the selection term for two fields. With a single bandpass, different fields' visits obey the following separation constraint.

.. math::
    :label: variable-exptime-constraint-no-overlap

    \forall j^\prime > j,\; k,\; k^\prime :\quad
    \left|t_{jk} - t_{j^\prime k^\prime}\right|
    \geq \sigma_{jj^\prime} q_{jj^\prime} + h_{jk} + h_{j^\prime k^\prime}

When there is a filter change, visits are ordered in blocks as in Problem 2.
For consecutive blocks, the ordered separation includes the slew time and any filter exchange.
The field-of-regard bounds ensure that the difference between the start of the later visit and the end of the earlier visit is at least :math:`-W`.
This makes the ordered inequality redundant whenever either field is unselected.

.. math::
    :label: variable-exptime-constraint-filter-change

    \forall j \ne j^\prime,\; k > 0 :\quad
    t_{jk} - t_{j^\prime,k-1} \geq
    h_{jk} + h_{j^\prime,k-1} + \left(\sigma_{jj^\prime} + \tau_k + W\right) q_{jj^\prime} - W

Within the same block, the visits can occur in either order.
If only one field is selected, the remaining half-exposure can be at most :math:`\epsilon_{\max}/2`, so the subtraction below relaxes the constraint.

.. math::
    :label: variable-exptime-constraint-within-visit

    \forall j^\prime > j,\; k :\quad
    \left|t_{jk} - t_{j^\prime k}\right|
    \geq \sigma_{jj^\prime} q_{jj^\prime} + h_{jk} + h_{j^\prime k}
    - \frac{\epsilon_{\max}}{2}(1-q_{jj^\prime})

**Field of regard.** Use the exposure time for the visit's bandpass in the segment bounds.

For fields that have one observable segment:

.. math::
    :label: variable-exptime-constraint-for-one

    \forall j,\; k,\; m \mid {n_M}_j = 1 :\quad
    \alpha_{jm} + h_{jk} \leq t_{jk} \leq \omega_{jm} - h_{jk}

For fields that have more than one observable segment:

.. math::
    :label: variable-exptime-constraint-for-many

    \forall j,\; k,\; m \mid {n_M}_j > 1 :\quad
    s_{jkm} &= 1 \;\Rightarrow\; \alpha_{jm} + h_{jk} \leq t_{jk} \leq \omega_{jm} - h_{jk}

    \sum_{m \in M_j} s_{jkm} &\geq 1

Additional cuts
"""""""""""""""

**Total exposure time.** A selected field uses at least :math:`L = \sum_{b \in B} n_b \epsilon_{\min,b}` of exposure time. The first cut applies when :math:`L > 0`. The second counts the chosen exposure time once per visit in each bandpass.

.. math::
    :label: variable-exptime-cut-total-time

    \sum_{j \in J} r_j &\leq \frac{\delta - \beta}{L}

    \sum_{j \in J} \sum_{b \in B} n_b e_{jb} &\leq \delta - \beta

Objective
"""""""""

Maximize :math:`\sum_{i \in I} \rho_i p_i`, as in Problem 1.

Problem 4: Variable exposure time with prior distribution of absolute magnitude
-------------------------------------------------------------------------------

In this variation, we don't know the precise absolute magnitude :math:`X` of the source. In the case of kilonovae, our prior knowledge about the absolute magnitude is scant; for the sake of mathematical convenience, we assume that the absolute magnitude has a normal distribution, :math:`X \sim~ \mathcal{N}[\mu_X, \sigma_X]`. We need to compute the distribution of *apparent* magnitudes :math:`x` in order to determine the probability of detection as a function of exposure time for each pixel.

Gravitational-wave sky maps provide the posterior distribution of distance, as a parametric ansatz distribution,

.. math::
    p(r) = \frac{N}{\sqrt{2 \pi}\sigma} \exp\left[-\frac{1}{2}\left(\frac{r - \mu}{\sigma}\right)^2\right] r^2,

with the location parameter :math:`\mu`, scale parameter :math:`\sigma`, and normalization :math:`N` tabulated for each pixel. This is an inconvenient distribution for integration, so instead we construct a log-normal distance distribution with the same mean and standard deviation as the ansatz distribution.

We calculate the mean :math:`m` and standard deviation :math:`s` from :math:`\mu` and :math:`\sigma` using the function :obj:`ligo.skymap.distance.parameters_to_moments`. Then, the location and scale parameters of the log-normal distribution are given by

.. math::
    :label: log-distance-parameters

    \mu_{\ln r} &= \ln m - \frac{1}{2} \ln \left(1 + \frac{s^2}{m^2}\right)

    {\sigma_{\ln r}}^2 &= \ln \left(1 + \frac{s^2}{m^2}\right).

The logarithm of the distance then has the distribution :math:`\ln r \sim \mathcal{N}[\mu_{\ln r}, \sigma_{\ln r}]`. The apparent magnitude is related to the absolute magnitude through :math:`x = X + 5 \log_{10} r + 25`, assuming that :math:`r` is in the units of Mpc. Therefore the apparent magnitude has the distribution :math:`x \sim \mathcal{N}[\mu_x, \sigma_x]`, with

.. math::
    :label: appmag-parameters

    \mu_x &= \mu_X + \left(\frac{5}{\ln 10}\right) \mu_{\ln r} + 25

    {\sigma_x}^2 &= {\sigma_{X}}^2 + \left(\frac{5}{\ln 10}\right)^2 {\sigma_{\ln r}}^2.

With this Gaussian distribution of apparent magnitudes, we can now calculate the detection efficiency for each pixel: the probability that we detect the source assuming that the source is in that pixel, as a function of exposure time. For the purpose of implementation of this function in a MILP, we approximate it with a piecewise linear function.

.. plot::
    :include-source: False
    :caption: Piecewise linear approximation of the detection efficiency for a given pixel

    from matplotlib import pyplot as plt
    import numpy as np
    from scipy import stats

    approx_color, exact_color, *_ = (props['color'] for props in iter(plt.rcParams['axes.prop_cycle']))

    q = np.pad(np.linspace(0.05, 0.95, 5), (1, 0))
    log_flux = np.linspace(-3, 3)
    p = stats.norm.cdf(log_flux)
    t = np.exp(0.5 * log_flux)
    fig, ax = plt.subplots(tight_layout=True)
    ax.plot(t, p, color=exact_color)
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 1)

    tq = np.exp(0.5 * stats.norm.ppf(q))
    ax.plot(tq, q, ":", marker="o", color=approx_color, clip_on=False)
    for n, (x, y) in enumerate(zip(tq, q)):
        kwargs = {}
        if n == 0:
            kwargs["ha"] = 'left'
            kwargs['va'] = 'top'
            kwargs['xytext'] = (0, -4)
        elif n == 1:
            kwargs["ha"] = 'left'
            kwargs['va'] = 'center'
            kwargs['xytext'] = (2, 0)
        else:
            kwargs['ha'] = 'right'
            kwargs['va'] = 'bottom'
            kwargs['xytext'] = (-2, 2)
        ax.annotate(
            rf" $(\epsilon_{{i{n}}}, \xi_{n})$", (x, y),
            textcoords='offset points', color=approx_color,
            **kwargs)
    ax.spines["right"].set_color("none")
    ax.spines["top"].set_color("none")
    ax.plot(3, 0, ">k", clip_on=False)
    ax.set_xlabel("Exposure time")
    ax.set_ylabel("Detection efficiency")
    ax.set_xticks([])

Additional data preparation
^^^^^^^^^^^^^^^^^^^^^^^^^^^

1. Use the function :obj:`ligo.skymap.distance.parameters_to_moments` and Equations :eq:`log-distance-parameters` and :eq:`appmag-parameters` to calculate the mean and standard deviation of the apparent magnitude in each pixel.

2. Select desired quantiles for the approximation of the detection efficiency curve: for example, :math:`(0, 0.05 , 0.275, 0.5  , 0.725, 0.95)`. For each pixel and bandpass, calculate the exposure time required to achieve the specified detection efficiencies.

MILP problem formulation
^^^^^^^^^^^^^^^^^^^^^^^^

Additional index sets
"""""""""""""""""""""

- :math:`N = \{0, 1, \dots, n_N\}`: indices of quantiles of detection efficiency function approximation

Additional parameters
"""""""""""""""""""""

- :math:`\left(\xi_n\right)_{n \in N}`: quantiles for piecewise linear approximation of detection efficiency curve
- :math:`\epsilon_{ibn}` is the exposure time required to achieve a detection efficiency of :math:`\xi_n` in pixel :math:`i` in bandpass :math:`b`.
- :math:`f_{ib}` is the piecewise linear function interpolating the points :math:`(\xi_n, \epsilon_{ibn})` for pixel :math:`i` and bandpass :math:`b`.

Additional decision variables
"""""""""""""""""""""""""""""

- :math:`p_i` is continuous. Its upper bound is the smallest of the highest supported detection efficiencies across the bandpasses for pixel :math:`i`.

Additional constraints
""""""""""""""""""""""

**Depth.** Replace Equation :eq:`variable-exptime-constraint-depth` with:

.. math::

    \forall i \in I,\; b \in B :\quad \max_{j \in J_i} e_{jb} \geq f_{ib}(p_i)

Every bandpass bounds the same variable :math:`p_i`, so the bandpass with the lowest achievable efficiency limits the pixel's contribution.

Objective
"""""""""

Maximize :math:`\sum_{i \in I} \rho_i p_i`, as in Problem 3.
