import mpmath
import numpy as np
import utils

class Blending:
    def __init__(self, stage_num, err_tol=1e-8, max_iter=1000, timespan=5e2, steps=int(1e5)):
        "precision related params"
        self._err_tol = err_tol
        self.max_iter = max_iter
        self._timespan = timespan  # the integration interval for all
        self._steps = steps

        # a matrix
        self._stage_transitions = [[]]
        self._stage_num = stage_num

        # self._F_k = None    # store the sojourn time distribution F_k

        self._mean_ij = None    # transition time from i to j
        self._dtmc_eqprob = None    # emb dtmc stationary prob for smp
        self._mean_k = None    # sojourn time in each stage
        self._equilibrium = None    # time stationary prob for smp
        self._P = None  ##new

        self._int_start = 1e-10 # start point of the integral

    def add_stage_transitions(self, transitions):
        self._stage_transitions = transitions

    def cal_Fk(self):
        "deprecated: cal sojourn time dist"
        self._F_k = []  # store the sojourn time distribution F_k
        for i in range(self._stage_num):
            tmp_Fk = lambda x: 1
            for j in range(self._stage_num):
                if self._stage_transitions[i][j] != 0:
                    tmp_Fk = lambda x: tmp_Fk(x) * (1 -self._stage_transitions[i][j](x))

            self._F_k.append(tmp_Fk)

    def cal_rate_expectation(self):
        # calculate the mean for each cell, needed by emb weight
        stage_rates = np.zeros([self._stage_num, self._stage_num])
        mean_ij = np.zeros([self._stage_num, self._stage_num])
        for i in range(self._stage_num):
            for j in range(self._stage_num):
                if self._stage_transitions[i][j] != 0:
                    # timespan = np.linspace(self._int_start, self._timespan, self._steps)
                    # dx = timespan[1] - timespan[0]
                    # F = self._stage_transitions[i][j](timespan)
                    # d_dx = Diff(0, dx)
                    # f = d_dx(F)
                    # integrand = timespan * f
                    # expectation = np.trapz(integrand, timespan)
                    expectation = utils.expectation_from_cdf(
                        self._stage_transitions[i][j],
                        dps=20,tol=1e-15,max_dps=40,support=(0, mpmath.inf), cdf_input='auto'
                                                    #support=(1e-5,mpmath.inf),cdf_input='float'
                    )
                    mean_ij[i][j] = expectation
                    stage_rates[i][j] = 1. / expectation
        # return the rates
        return stage_rates, mean_ij

    # def cal_dtmc_eq_prob(self):
    #     tspan = np.linspace(self._int_start, self._timespan, self._steps)
    #     T = len(tspan)
    #     # stores 1-F_{ij}
    #     S = np.ones((self._stage_num,self._stage_num,T), dtype=float)
    #     # stores f_{ij}
    #     f = np.zeros((self._stage_num,self._stage_num,T), dtype=float)
    #     for i in range(self._stage_num):
    #         for j in range(self._stage_num):
    #             if self._stage_transitions[i][j] != 0:
    #                 F = np.asarray(self._stage_transitions[i][j](tspan), dtype=float)
    #
    #                 S[i,j,:] = 1-F
    #                 f[i,j,:] = np.gradient(F, tspan, edge_order=2)
    #
    #     # build the dtmc
    #     P = np.zeros((self._stage_num, self._stage_num), dtype=float)
    #     for i in range(self._stage_num):
    #         valid_k = [k for k in range(self._stage_num) if self._stage_transitions[i][k] != 0]
    #         if not valid_k:
    #             pass
    #         # Precompute sum of logs for product of survivals across competitors
    #         if valid_k:
    #             eps = 1e-20
    #             logS_row = np.log(np.clip(S[i, valid_k, :], eps, 1.0))  # shape (len(valid_k), T)
    #             sum_logS = np.sum(logS_row, axis=0)
    #
    #             for j in range(self._stage_num):
    #                 if self._stage_transitions[i][j] != 0:
    #                     # product_{k ≠ j} S_{ik}(t) = exp(sum_logS - log(S_{ij}(t)))
    #                     prod_terms = np.exp(sum_logS - np.log(np.clip(S[i, j, :],eps,1.0)))
    #
    #                     integrand = f[i,j,:] * prod_terms
    #                     P[i,j] = np.trapz(integrand, tspan)
    #     self._P = P.copy() ##new
    #     v = utils.dtmc_solve(P)
    #     return v

    def cal_dtmc_eq_prob(self):
        """
        计算嵌入 DTMC 的平衡概率向量 v，并把 P 存到 self._P
        关键优化：不再分配 (N,N,T) 的 f 和 s，改为逐 i 流式计算
        """
        tspan = np.linspace(0, self._timespan, self._steps)
        dt = tspan[1] - tspan[0]

        N = self._stage_num
        P = np.zeros((N, N), dtype=float)

        # 先预计算每一条边的 pdf(t) 和 survival(t) 的“按需函数”
        # 注意：self._stage_transitions[i][j] 可能是 0 或 callable(CDF)
        for i in range(N):
            # 找出 i 的所有出边
            outs = [j for j in range(N) if callable(self._stage_transitions[i][j])]
            if not outs:
                continue

            # 为每条出边 j 计算一条 survival 序列 S_ij(t) = 1 - F_ij(t)
            # 以及 pdf 序列 f_ij(t) = dF/dt（用差分）
            S = {}
            f = {}
            for j in outs:
                Fij = self._stage_transitions[i][j](tspan)  # vector
                Sij = 1.0 - np.clip(Fij, 0.0, 1.0)
                S[j] = Sij

                # pdf 用差分：f(t_k) ~ (F[k]-F[k-1])/dt，首项设 0
                fij = np.zeros_like(Fij)
                fij[1:] = (Fij[1:] - Fij[:-1]) / dt
                fij = np.maximum(fij, 0.0)  # 数值误差可能出现极小负数
                f[j] = fij

            # 预计算“总生存乘积” ProdAll(t) = Π_{k in outs} S_ik(t)
            ProdAll = np.ones_like(tspan)
            for k in outs:
                ProdAll *= S[k]

            # 对每个目的边 j：integrand = f_j(t) * Π_{k!=j} S_k(t) = f_j(t) * ProdAll / S_j(t)
            for j in outs:
                denom = S[j].copy()
                # 避免除 0：S_j(t)=0 代表该边在此刻几乎必发生，integrand 本身也会趋于 0/有限
                denom[denom < 1e-15] = 1e-15
                integrand = f[j] * (ProdAll / denom)
                P[i, j] = np.trapz(integrand, tspan)

            # 行归一化（数值误差修正）
            row_sum = P[i, :].sum()
            if row_sum > 0:
                P[i, :] /= row_sum

        self._P = P.copy()
        v = utils.dtmc_solve(P)
        return v

    def cal_sojourn_cdf(self, stage, time):
        tmp = 1
        for k in range(self._stage_num):
            if self._stage_transitions[stage][k] != 0:
                tmp = tmp * (1 - (self._stage_transitions[stage][k](time)))
        return 1 - tmp

    def cal_sojourn_time(self):
        mean_k = np.zeros(self._stage_num)
        tspan = np.linspace(self._int_start, self._timespan, self._steps)
        for i in range(self._stage_num):
            integrand = self.cal_sojourn_cdf(i,tspan)
            mean_k[i] = np.trapz(1-integrand, tspan)
        return mean_k

    def cal_equilibrium(self, v, T):
        vT = v*T
        pi = vT / sum(vT)
        return pi

    def cal_emb_weight(self, pi, transition_rate):
        emb_weight = np.zeros([self._stage_num, self._stage_num])
        for k in range(self._stage_num):
            for j in range(self._stage_num):
                if j != k:
                    emb_weight[k][j] = pi[j] * transition_rate[j][k]
            emb_weight[k, :] = emb_weight[k, :] / sum(emb_weight[k, :])
        return emb_weight

    def state_indep_v2(self):
        # 1. calculate the mean transition rate and time from i to j
        transition_rates, self._mean_ij = self.cal_rate_expectation()
        # 2. calculate the emb dtmc eq prob
        self._dtmc_eqprob = self.cal_dtmc_eq_prob()
        # 3. calculate the sojourn time in each stage
        self._mean_k = self.cal_sojourn_time()
        # 4. calculate the time stationary eq prob
        self._equilibrium = self.cal_equilibrium(self._dtmc_eqprob,self._mean_k)
        print(self._equilibrium)