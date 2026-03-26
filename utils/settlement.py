# settlement.py
class HalfHourSettlement:
    """
    Half-hour settlement: accumulate energy each 5-min step, settle using previous half-hour FinalPrice at boundary.
    dt_hours = 1/12
    """
    def __init__(self, dt_hours: float):
        self.dt_hours = dt_hours
        self._bucket_mwh = 0.0
        self._cur_date = None
        self._cur_tp30 = None

    def reset(self, first_row):
        self._bucket_mwh = 0.0
        self._cur_date = first_row["date"]
        self._cur_tp30 = int(first_row["tp30"])

    def step_accumulate(self, action_mw: float):
        self._bucket_mwh += float(action_mw) * self.dt_hours  # +discharge, -charge

    def maybe_settle(self, row) -> float:
        """If crossing half-hour boundary, settle previous bucket and return reward; otherwise return 0."""
        reward = 0.0
        date, tp30 = row["date"], int(row["tp30"])
        if (date != self._cur_date) or (tp30 != self._cur_tp30):
            price = float(row["settle_price_prev"])  # Previous half-hour price
            reward = self._bucket_mwh * price
            self._bucket_mwh = 0.0
            self._cur_date = date
            self._cur_tp30 = tp30
        return reward
