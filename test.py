from blending import Blending
import scipy
bln = Blending(2)

# exponential
stage_transition = [[0, lambda x: scipy.stats.expon.cdf(x, scale=3.7716983282904692)],
                    [lambda x: scipy.stats.expon.cdf(x, scale=2.02665393479909), 0]]

# general distribution
# stage_transition = [[0, lambda x: scipy.stats.lognorm.cdf(x, s=1.0157494068801334,loc=0,scale=2.2516245011062908)],
#                     [lambda x: scipy.stats.weibull_min.cdf(x, c=0.5063063063063064, loc=0, scale=1.036763162150096), 0]]
#
bln.add_stage_transitions(stage_transition)

bln.state_indep_v2()

