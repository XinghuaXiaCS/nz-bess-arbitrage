
import math, datetime as dt
import numpy as np
import pandas as pd

class BatteryEnv:
    """
    Minute-level BESS arbitrage env with 15-min settlement.
    State: [Tqh_minute(0-14), qh_of_day(0-95), month(1-12), soc, forecast_price, n_cyc_used]
    Actions: {-Pmax, 0, +Pmax} (MW)  => Discharge / Idle / Charge
    Reward: r_t = - a_t * settle_price(quarter-hour of t)  [€/MWh * MW * hour? -> Here price*power*dt]
    """
    def __init__(self, df_day, p_max=1.0, capacity_mwh=2.0, eta_ch=0.95, eta_dis=0.95,
                 soc_min=0.0, soc_max=1.0, dt_hours=1/60.0, ncyc_daily_max=1.1, price_clip=2000.0):
        self.df = df_day.reset_index(drop=True)
        self.N = len(self.df)
        self.p_max = p_max
        self.C = capacity_mwh
        self.eta_ch = eta_ch
        self.eta_dis = eta_dis
        self.soc_min = soc_min
        self.soc_max = soc_max
        self.dt = dt_hours
        self.ncyc_daily_max = ncyc_daily_max
        self.price_clip = price_clip
        # action space
        self.actions = np.array([-p_max, 0.0, p_max], dtype=np.float32)
        self.reset()

    def _time_feats(self, ts: dt.datetime):
        minute_in_qh = ts.minute % 15
        qh_of_day = (ts.hour * 60 + ts.minute)//15
        month = ts.month
        return minute_in_qh, qh_of_day, month

    def reset(self, soc=0.5):
        self.t = 0
        self.soc = float(soc)
        self.n_cyc = 0.0
        return self._get_state()

    def _get_state(self):
        row = self.df.iloc[self.t]
        ts = row['timestamp']
        m, qh, mo = self._time_feats(ts)
        f = float(np.clip(row['forecast_price_1min'], -self.price_clip, self.price_clip))
        return np.array([m/14.0, qh/95.0, mo/12.0, self.soc, f/ self.price_clip, self.n_cyc/ self.ncyc_daily_max], dtype=np.float32)

    def step(self, a_idx: int):
        assert 0 <= a_idx < 3
        # backup controller for cycle constraint
        a = float(self.actions[a_idx])
        if a < 0 and self.n_cyc >= self.ncyc_daily_max:  # block discharge when over daily cycles
            a = 0.0

        # enforce SoC constraints by clipping feasible power
        if a > 0: # charge
            # max charge energy allowed by soc_max
            e_allow = (self.soc_max - self.soc) * self.C  # MWh
            p_allow = e_allow / (self.dt * self.eta_ch) if self.dt*self.eta_ch>0 else 0.0
            a = float(np.clip(a, 0.0, p_allow))
        elif a < 0: # discharge
            e_allow = (self.soc - self.soc_min) * self.C
            p_allow = e_allow * self.eta_dis / self.dt if self.dt>0 else 0.0
            a = float(-np.clip(-a, 0.0, p_allow))

        # prices
        row = self.df.iloc[self.t]
        settle = float(np.clip(row['settle_price_15min'], -self.price_clip, self.price_clip))

        # reward (€/MWh * MW * h) = €
        reward_eur = - a * settle * self.dt

        # state transition for SoC and cycles
        if a > 0:
            dE = a * self.dt * self.eta_ch      # MWh into battery
            self.soc = min(self.soc + dE / self.C, self.soc_max)
        elif a < 0:
            dE = (-a) * self.dt / self.eta_dis  # MWh out of battery
            self.soc = max(self.soc - dE / self.C, self.soc_min)
            self.n_cyc += dE / self.C          # discharge energy as cycle fraction

        self.t += 1
        done = (self.t >= self.N)

        return self._get_state() if not done else None, reward_eur, done, {"settle": settle, "power": a}

