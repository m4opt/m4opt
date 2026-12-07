Multimessenger follow-up as an MILP problem
===========================================

Here we document our representation of the multimessenger follow-up problem as a mixed integer linear program.

Problem 1: Fixed exposure time
------------------------------

We receive a :doc:`HEALPix probability sky map <userguide:tutorial/skymaps>` that describes the probability distribution of the true but unknown position of a target of interest as a function of position on the sky. There is a delay between the time that the event occurred and when we can start observations due to the time it takes to uplink commands to the spacecraft, and there is a deadline by which we must complete our observations.

Our telescope can observe any of a set of :math:`n_J` reference fields at predetermined sky locations in order to tile the sky map. For each reference field that we select, our telescope must visit the reference field at least :math:`n_K` times. We have a cadence requirement: consecutive visits to a reference field must be separated by at least the required cadence.

Every visit takes a certain amount of exposure time, and it takes a known amount of time to slew between different reference fields. We may only a visit a reference field when it is within the field of regard, the region that constrains where the telescope may point at any given instant of time.

Data preparation
^^^^^^^^^^^^^^^^

1. Construct a discrete 1D grid of times that stretch from the delayed start of observations up to the deadline.

2. Propagate the orbit of the spacecraft to calculate the position of the spacecraft at each time step.

3. For each reference field and each time step, test whether the reference field is within the instantaneous field of regard, creating an observability bit map.

4. Transform the observability bit map into a list of time segments during which each reference field is observable.

5. Discard segments that are shorter than the shortest exposure time, :math:`\min_{k\in K}\epsilon_k`.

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
- :math:`\left(\epsilon_k\right)_{k \in K}`: exposure time on visit :math:`k`
- :math:`\left(\gamma_k\right)_{k \in K \setminus \{n_K-1\}}`: minimum gap between the end of visit :math:`k` and the start of visit :math:`k+1` to the same field. A single cadence value is used for every gap.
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

    \forall j,\; k < n_K-1 :\quad t_{j,k+1} - t_{jk} \geq \left(\gamma_k + \frac{\epsilon_k + \epsilon_{k+1}}{2}\right) r_j

**No overlap.** Observations cannot overlap in time; their midpoints must be separated by at least half of each exposure plus the slew time.

.. math::
    :label: fixed-exptime-constraint-no-overlap

    \forall j^\prime > j,\; k ,\; k^\prime :\quad \left|t_{jk} - t_{j^\prime k^\prime}\right|  \geq \left(\sigma_{jj^\prime} + \frac{\epsilon_k + \epsilon_{k^\prime}}{2}\right) \left(r_j + r_{j^\prime} - 1\right)

**Field of regard.** An observation of a reference field can only occur while the coordinates of the reference field are within the field of regard.

For fields that have one observable segment (:math:`{n_M}_j = 1`), this constraint is simply an inequality:

.. math::
    :label: fixed-exptime-constraint-for-one

    \forall j ,\; k \;, m \mid {n_M}_j = 1 :\quad \alpha_{jm} + \epsilon_k / 2 \leq t_{jk} \leq \omega_{jm} - \epsilon_k / 2

For fields that have more than one observable segment (:math:`{n_M}_j > 1`), we use the decision variable :math:`s_{jkm}` to determine which inequality is satisfied:

.. math::
    :label: fixed-exptime-constraint-for-many

    \forall j ,\; k \;, m \mid {n_M}_j > 1 :\quad s_{jkm} &= 1 \;\Rightarrow\; \alpha_{jm} + \epsilon_k / 2 \leq t_{jk} \leq \omega_{jm} - \epsilon_k / 2,

    \sum_m s_{jkm} &\geq 1

Cuts
""""

**Total exposure time.** Although it is implied by other constraints, the constraint that the total exposure time cannot exceed the total available time is found to speed up the search.

.. math::
    :label: fixed-exptime-cut-total-time

    \sum_{j \in J} r_j \leq \frac{\delta - \beta}{\sum_{k \in K} \epsilon_k}

Objective
"""""""""

Maximize the sum of the probability of all of the pixels that are contained within selected fields:

.. math::
    :label: fixed-exptime-objective

    \sum_{i \in I} \rho_i p_i

Problem 2: Filter changes with fixed exposure time
--------------------------------------------------

In this variation, we enforce that every field must be visited for the :math:`k`\ th time before any field is visited for the :math:`(k + 1)`\ th time to allow for filter changes between visits. The exposure time :math:`\epsilon_k` is fixed across fields for visit :math:`k`.

MILP problem formulation
^^^^^^^^^^^^^^^^^^^^^^^^

Constraints
"""""""""""

The constraints are slightly different:

**Depth.** Same as above.

**Cadence.** Same as above.

**No overlap.** Let :math:`b(k)` be the bandpass of visit :math:`k` and :math:`\tau_k` the filter exchange time when :math:`b(k)\ne b(k-1)`, or zero otherwise.
Let :math:`W` be the span of the sampled observing window and :math:`q_{jj^\prime}=r_j+r_{j^\prime}-1`.
The ordered bound falls to :math:`-W` or below whenever either field is unselected.

.. math::
    :label: filter-change-constraint-no-overlap

    \forall j \neq j^\prime,\; k > 0 :\quad t_{jk} - t_{j^\prime,k-1}
    &\geq \left(\sigma_{jj^\prime} + \frac{\epsilon_k + \epsilon_{k-1}}{2} + \tau_k + W\right)q_{jj^\prime} - W

    \forall j^\prime > j,\; k :\quad \left|t_{jk} - t_{j^\prime k}\right|
    &\geq \left(\sigma_{jj^\prime} + \epsilon_k\right)q_{jj^\prime}

**Field of regard.** Same as above.

Objective
"""""""""

Same as above.

Problem 3: Variable exposure time
---------------------------------

The exposure time required to detect the source depends on its position and bandpass. The exposure time can vary by field and bandpass. A pixel counts toward the objective only if it is observed to sufficient depth in every bandpass.

MILP problem formulation
^^^^^^^^^^^^^^^^^^^^^^^^

Additional parameters
"""""""""""""""""""""

- :math:`B=\{b(k):k\in K\}`: bandpasses used by the visits
- :math:`\left(\epsilon_{ib}\right)_{i \in I,\,b \in B}`: minimum exposure time to detect a source in pixel :math:`i` in bandpass :math:`b`
- :math:`\left(\epsilon_{\min,b}\right)_{b\in B}`: minimum allowed exposure time in bandpass :math:`b`. Visits in the same bandpass share the largest requested minimum.
- :math:`\epsilon_\mathrm{max}`: maximum allowed exposure time

Additional decision variables
"""""""""""""""""""""""""""""

- :math:`\left(e_{jb}\right)_{j\in J,\,b\in B}`: exposure time of field :math:`j`, shared by its visits in bandpass :math:`b`. Write :math:`h_{jk}=e_{j,b(k)}/2` for half of the exposure time on visit :math:`k`.

Constraints
"""""""""""

The constraints are slightly different:

**Depth.** A counted pixel must reach the required depth in every bandpass.

.. math::
    :label: variable-exptime-constraint-depth

    \forall i \in I,\; b \in B :\quad p_i = 1 \Rightarrow \max_{j \in J_i} e_{jb} \geq \epsilon_{ib}

**Exposure time.** Apply the exposure bounds in every bandpass of a selected field.

.. math::
    :label: variable-exptime-constraint-exptime

    \forall j \in J,\; b \in B :\quad \epsilon_{\min,b}r_j \leq e_{jb} \leq \epsilon_\mathrm{max}r_j

**Cadence.** This is similar to Equation :eq:`fixed-exptime-constraint-cadence`, except that we replace the right-hand side of the inequality.

.. math::
    :label: variable-exptime-constraint-cadence

    \forall j,\; k<n_K-1 :\quad t_{j,k+1} - t_{jk} \geq \gamma_k r_j + h_{jk} + h_{j,k+1}

**No overlap.** With one bandpass, different fields' visits obey:

.. math::
    :label: variable-exptime-constraint-no-overlap

    \forall j^\prime > j,\; k,\; k^\prime :\quad \left|t_{jk} - t_{j^\prime k^\prime}\right|
    \geq \sigma_{jj^\prime}q_{jj^\prime} + h_{jk} + h_{j^\prime k^\prime}

When bandpasses change, order the visit blocks as in Problem 2:

.. math::

    \forall j \neq j^\prime,\; k > 0 :\quad t_{jk} - t_{j^\prime,k-1}
    &\geq h_{jk}+h_{j^\prime,k-1} + (\sigma_{jj^\prime}+\tau_k+W)q_{jj^\prime} - W

    \forall j^\prime > j,\; k :\quad \left|t_{jk} - t_{j^\prime k}\right|
    &\geq h_{jk}+h_{j^\prime k} + \sigma_{jj^\prime}q_{jj^\prime} - \frac{\epsilon_\mathrm{max}}{2}(1-q_{jj^\prime})

**Field of regard.** This is similar to Equations :eq:`fixed-exptime-constraint-for-one` and :eq:`fixed-exptime-constraint-for-many`, except that we replace :math:`\epsilon_k/2` with :math:`h_{jk}`.

For fields that have one observable segment:

.. math::
    :label: variable-exptime-constraint-for-one

    \forall j ,\; k \;, m \mid {n_M}_j = 1 :\quad \alpha_{jm} + h_{jk} \leq t_{jk} \leq \omega_{jm} - h_{jk}

For fields that have more than one observable segment:

.. math::
    :label: variable-exptime-constraint-for-many

    \forall j ,\; k \;, m \mid {n_M}_j > 1 :\quad s_{jkm} &= 1 \;\Rightarrow\; \alpha_{jm} + h_{jk} \leq t_{jk} \leq \omega_{jm} - h_{jk},

    \sum_m s_{jkm} &\geq 1

Additional cuts
"""""""""""""""

**Total exposure time.** Replace Equation :eq:`fixed-exptime-cut-total-time` with the following cuts. The first applies when :math:`\sum_{k\in K}\epsilon_{\min,b(k)}>0`.

.. math::
    :label: variable-exptime-cut-total-time

    \sum_{j \in J} r_j &\leq \frac{\delta-\beta}{\sum_{k\in K} \epsilon_{\min,b(k)}}

    \sum_{j \in J}\sum_{k\in K} e_{j,b(k)} &\leq \delta-\beta

Objective
"""""""""

Same as above.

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
- :math:`\left(\epsilon_{ibn}\right)_{i \in I,\,b \in B,\,n \in N}`: exposure time required to achieve a detection efficiency of :math:`\xi_n` in pixel :math:`i` and bandpass :math:`b`
- :math:`\left(f_{ib}\right)_{i \in I,\,b \in B}`: piecewise linear function interpolating between the points :math:`(\xi_n,\epsilon_{ibn})_{n\in N}`

Additional decision variables
"""""""""""""""""""""""""""""

- :math:`\left(p_i\right)_{i \in I}`: change from a binary variable to a continuous variable

Additional constraints
""""""""""""""""""""""

**Depth.** Replace Equation :eq:`variable-exptime-constraint-depth` with:

.. math::
    \forall i \in I,\; b \in B :\quad \max_{j \in J_i} e_{jb} \geq f_{ib}(p_i)

Objective
"""""""""

Same as above.
