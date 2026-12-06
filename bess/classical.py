"""Classical controls: ridge and LightGBM on flattened features (CPU)."""
from __future__ import annotations
import numpy as np
from .features import build_dataset, fit_norm, obs_to_inputs, flatten_inputs


def _flat(X):
    return np.concatenate([X["today"].reshape(len(X["today"]), -1), X["hist"].reshape(len(X["hist"]), -1),
                           X["cal"], X["extra"]], 1)


class ClassicalForecaster:
    def __init__(self, cfg):
        self.cfg = cfg
        self.norm = None
        self.models = None

    def fit(self, market, train_days, seed=0):
        cfg = self.cfg
        self.norm = fit_norm(market, train_days)
        X = build_dataset(market, train_days, cfg["hist_days"], self.norm, horizon=cfg.get("horizon", 1),
                          target_mode=cfg.get("target_mode", "mean"))
        F_, Y = _flat(X), X["y"].reshape(len(train_days), -1)
        if cfg["model"] == "ridge":
            from sklearn.linear_model import Ridge
            self.models = Ridge(alpha=cfg.get("alpha", 10.0)).fit(F_, Y)
        elif cfg["model"] == "lgbm":
            import lightgbm as lgb
            params = dict(n_estimators=cfg.get("n_estimators", 400), learning_rate=cfg.get("lr", 0.03),
                          num_leaves=cfg.get("num_leaves", 15), min_child_samples=cfg.get("min_child", 10),
                          subsample=cfg.get("subsample", 0.8), subsample_freq=1, colsample_bytree=cfg.get("colsample", 0.5),
                          reg_lambda=cfg.get("reg_lambda", 1.0), verbose=-1, random_state=seed, n_jobs=2)
            # one model per output hour, with the hour's own target
            self.models = [lgb.LGBMRegressor(**params).fit(F_, Y[:, j]) for j in range(Y.shape[1])]
        else:
            raise ValueError(cfg["model"])
        return self

    def predict_obs(self, obs_list):
        Xs = [obs_to_inputs(o, self.cfg["hist_days"], self.norm) for o in obs_list]
        X = {k: np.stack([d[k] for d in Xs]) for k in Xs[0]}
        F_ = _flat(X)
        if self.cfg["model"] == "ridge":
            Y = self.models.predict(F_)
        else:
            Y = np.stack([m.predict(F_) for m in self.models], 1)
        H = self.cfg.get("horizon", 1)
        Y = Y.reshape(len(obs_list), H, 24, 1) * self.norm["price_std"]
        if self.cfg.get("target_mode", "mean") == "resid_mean7":
            return Y + X["base"][:, None, :, None]
        return Y + self.norm["price_mean"]
