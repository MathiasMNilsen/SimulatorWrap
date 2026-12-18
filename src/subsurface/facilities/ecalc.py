"""eCalc: the facility's power, fuel and emissions, added to the output of a reservoir simulator."""

from __future__ import annotations

import io
import re
import warnings
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd
import yaml

__all__ = ['Ecalc', 'EcalcModel', 'EcalcResult', 'Feedback', 'co2_rate']

# Default inputs: field rates [Sm3/day] from the cumulative volumes, as eCalc names them -> summary vector
FIELD_RATES = {'FOPR': 'FOPT', 'FGPR': 'FGPT', 'FWPR': 'FWPT', 'FWIR': 'FWIT'}


class Ecalc:
    """A reservoir simulator followed by eCalc, run together for every member.

    The reservoir simulator runs as usual, then eCalc computes the facility's power,
    fuel and emissions from that member's production, and the model's outputs are added
    to the member's output: by default the CO2 emission rate ``FU_CO2R`` [ton/day]
    (see :class:`EcalcModel` for other outputs). Entry k of an output is its value in
    the report step between report dates k-1 and k, entry 0 is zero.
    ``subsurface.cost_functions.npv`` prices ``FU_CO2R`` at ``wem`` USD/ton.

    eCalc runs inside each member's simulation, so it runs in parallel like the
    simulations do. Everything not defined here is taken from the reservoir
    simulator, so the wrapper can be used wherever the simulator itself is. The HPC
    queue reads the simulator's files directly and skips eCalc.

    A member for which eCalc fails counts as a failed simulation (``False``).

    Parameters
    ----------
    reservoir : simulator
        The reservoir simulator, e.g. ``subsurface.multphaseflow.opm.flow``. Its
        report points must be dates, and its ``datatype`` must include the summary
        vectors the eCalc model uses (:attr:`EcalcModel.summary_keys`; by default the
        cumulative field volumes FOPT, FGPT, FWPT and FWIT).
    ecalc_config : str, Path or EcalcModel
        The eCalc model file, used with the default inputs and outputs, or an
        :class:`EcalcModel`.
    """

    def __init__(self, reservoir: Any, ecalc_config: str | Path | EcalcModel) -> None:
        if reservoir.true_order[0] != 'dates':
            raise ValueError(f"eCalc needs report dates, not '{reservoir.true_order[0]}'.")
        self.reservoir = reservoir
        self.model = ecalc_config if isinstance(ecalc_config, EcalcModel) else EcalcModel(ecalc_config)
        available = {key.upper() for key in reservoir.input_dict['datatype']}
        missing = [key for key in self.model.summary_keys if key.upper() not in available]
        if missing:
            raise ValueError(f'The eCalc model needs {missing} in the simulator datatype.')

    def __getattr__(self, name: str) -> Any:
        # Only called for attributes not found on the wrapper itself
        if name == 'reservoir':
            raise AttributeError(name)
        return getattr(self.reservoir, name)

    @property
    def redund_sim(self) -> Any:
        return self.reservoir.redund_sim

    @redund_sim.setter
    def redund_sim(self, sim: Any) -> None:
        # The backup simulator replaces the reservoir simulator when it fails, so it belongs there
        self.reservoir.redund_sim = sim

    @property
    def outputs(self) -> list[str]:
        return list(self.model.outputs)

    @property
    def datatype(self) -> list[str]:
        return [*self.reservoir.input_dict['datatype'], *self.outputs]

    def setup_fwd_run(self, **kwargs: Any) -> None:
        self.reservoir.setup_fwd_run(**kwargs)

    def run_fwd_sim(self, state: dict, member_i: int, *args: Any, **kwargs: Any) -> list[dict] | bool:
        """Run the reservoir simulator for one member, then add the eCalc model's outputs."""
        output = self.reservoir.run_fwd_sim(state, member_i, *args, **kwargs)
        if output is False:
            return False

        summary = pd.DataFrame.from_records(output, index=pd.DatetimeIndex(self.reservoir.true_order[1]))
        try:
            values = self.model.evaluate(summary)
        except Exception as err:  # e.g. NeqSim (Java) crashed: the member fails, the run goes on
            print(f'eCalc failed for member {member_i}: {err!r}', flush=True)
            return False
        for name, series in values.items():
            for record, value in zip(output, series):
                record[name] = value

        return output


@dataclass(frozen=True)
class Feedback:
    """An input of the eCalc model that is one of its own results in the previous report step.

    For example the fuel gas the turbines used, drawn off the gas before export. The
    input in step k is ``result(r)[k - 1]``, and ``initial`` in the first step.
    ``initial`` is a value, or ``{date: value}`` with the value from each date on; it is
    also the first guess for all steps.
    """
    initial: float | Mapping[date, float]
    result: Callable[['EcalcResult'], np.ndarray]

    def initial_at(self, dates: pd.DatetimeIndex) -> np.ndarray:
        if not isinstance(self.initial, Mapping):
            return np.full(len(dates), float(self.initial))
        keys = sorted(self.initial, key=pd.Timestamp)
        changes = pd.DatetimeIndex([pd.Timestamp(k) for k in keys])
        i = np.searchsorted(changes, dates, side='right') - 1
        return np.array([float(self.initial[keys[j]]) if j >= 0 else float(self.initial[keys[0]]) for j in i])


def co2_rate(result: EcalcResult) -> np.ndarray:
    """CO2 emission rate [ton/day] of the asset: every emission whose name contains "co2"."""
    emissions = result.asset.component_result.emissions
    return sum((result.per_step(e.rate) for name, e in emissions.items() if 'co2' in name.lower()),
               np.zeros(result.n_steps))


class EcalcModel:
    """An eCalc model whose time series comes from a reservoir simulation, supplied in memory.

    The model file needs exactly one ``TIME_SERIES`` entry; its columns are supplied
    from the simulation, one row per report step, dated at the start of the step (eCalc
    holds a value until the next date). The model refers to them as e.g. ``SIM;FOPR``.
    The model's END is set to the last report date, and its START to the first report
    date, or kept if it is later (steps before it get the model's first values).

    Parameters
    ----------
    config_file : str or Path
        The eCalc model (YAML).
    rates : dict, optional
        Columns that are rates, from cumulative summary vectors: ``{column: vector}``,
        each the average over the report step. Default: the field rates FOPR, FGPR,
        FWPR and FWIR from FOPT, FGPT, FWPT and FWIT.
    values : list, optional
        Summary vectors used as they are, at the end of each report step, e.g.
        ``['WTHP:I-F-4']``; the column has the vector's name.
    feedback : dict, optional
        Columns that are the model's own results in the previous step,
        ``{column: Feedback}``. The whole period is evaluated again with the results of
        the previous evaluation until the columns change by less than ``rtol`` (at most
        ``max_passes`` evaluations), which gives the same result as evaluating one step
        after the other.
    outputs : dict, optional
        ``{name: function}``: the outputs, each a function of the :class:`EcalcResult`
        that returns one value per report step. Default: ``{'FU_CO2R': co2_rate}``.
    max_passes, rtol : optional
        Limits of the feedback iteration.
    """

    def __init__(self, config_file: str | Path, rates: Mapping[str, str] | None = None, values: list[str] = (),
                 feedback: Mapping[str, Feedback] | None = None,
                 outputs: Mapping[str, Callable[[EcalcResult], np.ndarray]] | None = None,
                 max_passes: int = 10, rtol: float = 1e-6) -> None:
        self.path = Path(config_file).resolve()
        self.text = self.path.read_text()
        self.config = yaml.safe_load(self.text)
        series = self.config.get('TIME_SERIES', [])
        if len(series) != 1:
            raise ValueError(f'{self.path.name} must have exactly one TIME_SERIES entry, it has {len(series)}.')
        self.series_file = series[0]['FILE']
        start = self.config.get('START')
        self.start = pd.Timestamp(start) if start is not None else None

        self.rates = dict(FIELD_RATES if rates is None else rates)
        self.values = list(values)
        self.feedback = dict(feedback or {})
        self.outputs = dict({'FU_CO2R': co2_rate} if outputs is None else outputs)
        self.max_passes, self.rtol = max_passes, rtol

    @property
    def summary_keys(self) -> list[str]:
        """The summary vectors the model needs from the simulation."""
        return [*self.rates.values(), *self.values]

    def evaluate(self, summary: pd.DataFrame) -> dict[str, np.ndarray]:
        """The outputs in each report step, from the simulation's summary vectors indexed by report date.

        Entry k is the value between report dates k-1 and k; entry 0 is zero.
        """
        from ecalc_neqsim_wrapper import NeqsimService

        dates = pd.DatetimeIndex(summary.index)
        days = np.diff(dates.asi8) / 86400e9
        columns = {rate: np.diff(summary[total].to_numpy(dtype=float)) / days for rate, total in self.rates.items()}
        columns.update({key: summary[key].to_numpy(dtype=float)[1:] for key in self.values})
        state = {name: fb.initial_at(dates[:-1]) for name, fb in self.feedback.items()}

        with NeqsimService.factory().initialize():
            for _ in range(self.max_passes):
                result = self.run(dates, {**columns, **state})
                if not self.feedback:
                    break
                new = {name: np.concatenate([fb.initial_at(dates[:1]), fb.result(result)[:-1]])
                       for name, fb in self.feedback.items()}
                change = max(np.max(np.abs(new[k] - state[k]) / np.maximum(np.abs(new[k]), 1e-12), initial=0.0)
                             for k in new)
                if change <= self.rtol:
                    break
                state = new
            else:
                warnings.warn(f'eCalc feedback not converged after {self.max_passes} evaluations '
                              f'(relative change {change:.2g}).')

        return {name: np.concatenate([[0.0], np.asarray(f(result), dtype=float)]) for name, f in self.outputs.items()}

    def run(self, dates: pd.DatetimeIndex, columns: Mapping[str, np.ndarray]) -> EcalcResult:
        """Evaluate the model once for the report dates, with one value per report step of each column.

        Needs a running NeqSim service (``NeqsimService.factory().initialize()``).
        """
        from ecalc_cli.infrastructure.file_resource_service import FileResourceService
        from libecalc.presentation.json_result.mapper import get_asset_result
        from libecalc.presentation.yaml.domain.time_series_resource import TimeSeriesResource
        from libecalc.presentation.yaml.model import YamlModel
        from libecalc.presentation.yaml.yaml_entities import MemoryResource, ResourceStream
        from libecalc.presentation.yaml.yaml_models.yaml_model import ReaderType, YamlConfiguration

        # One row per step, at its start; steps that start before the model's START start at it. Of steps that then
        # start on the same date, the last one is kept (the others end before START or at it).
        start = max(dates[0], self.start) if self.start is not None else dates[0]
        rows = pd.DataFrame(columns, index=dates[:-1].where(dates[:-1] >= start, start))
        rows = rows[~rows.index.duplicated(keep='last')]
        series = MemoryResource(
            headers=['DATE', *rows.columns],
            data=[[d.strftime('%Y-%m-%d %H:%M:%S') for d in rows.index], *[list(map(float, rows[c])) for c in rows]],
        )

        text = _set_key(self.text, 'START', start)
        text = _set_key(text, 'END', dates[-1])
        stream = ResourceStream(name=self.path.stem, stream=io.StringIO(text))
        configuration = YamlConfiguration.Builder.get_yaml_reader(ReaderType.PYYAML).get_validator(
            main_yaml=stream, base_dir=self.path.parent, enable_include=True,
        )
        series_file = self.series_file

        class Resources(FileResourceService):
            """Facility inputs from file, the production time series from memory."""
            def get_time_series_resources(self) -> tuple[dict[str, TimeSeriesResource], list]:
                return {series_file: TimeSeriesResource(series).validate()}, []

        model = YamlModel(
            configuration=configuration,
            resource_service=Resources(working_directory=self.path.parent, configuration=configuration),
        ).validate_for_run()
        model.evaluate_energy_usage()
        return EcalcResult(model, get_asset_result(model), dates)


class EcalcResult:
    """The results of one eCalc evaluation, per report step.

    eCalc reports its results per period: from one date of the time series or of the
    model to the next. A report step's value is the time-weighted mean over the
    periods it spans, and the first period's value for a step before the model's START.
    Missing values (NaN) count as 0.

    Attributes
    ----------
    model : libecalc YamlModel
        The evaluated model (e.g. ``model.variables``).
    asset : libecalc asset result
        The results (``get_asset_result``), e.g. ``asset.components``.
    components : dict
        The component results by name.
    dates : pandas.DatetimeIndex
        The report dates; step k is from ``dates[k]`` to ``dates[k + 1]``.
    """

    def __init__(self, model: Any, asset: Any, dates: pd.DatetimeIndex) -> None:
        self.model, self.asset, self.dates = model, asset, dates
        self.components = {c.name: c for c in asset.components}
        self.n_steps = len(dates) - 1

    def per_step(self, series: Any, periods: Any = None) -> np.ndarray:
        """The values of a result (an eCalc time series, or values with their periods) in each report step."""
        if periods is None:
            periods = series.periods
            series = series.values
        bounds = getattr(periods, 'periods', periods)
        start = np.array([pd.Timestamp(p.start).value for p in bounds], dtype=float)
        end = np.array([pd.Timestamp(p.end).value for p in bounds], dtype=float)
        values = np.nan_to_num(np.asarray(series, dtype=float))

        t = self.dates.asi8.astype(float)
        overlap = np.clip(np.minimum(t[1:, None], end[None, :]) - np.maximum(t[:-1, None], start[None, :]), 0, None)
        weight = overlap.sum(axis=1)
        mean = np.divide(overlap @ values, weight, out=np.full(self.n_steps, values[0] if len(values) else 0.0),
                         where=weight > 0)
        return mean

    def component(self, name: str, attribute: str = 'power') -> np.ndarray:
        """A component's result in each report step, e.g. its power [MW] or energy usage; 0 if it has none."""
        series = getattr(self.components.get(name), attribute, None)
        return np.zeros(self.n_steps) if series is None else self.per_step(series)

    def valid(self, name: str) -> np.ndarray:
        """The fraction of each report step in which the component is valid (1 if it reports no validity)."""
        series = getattr(self.components.get(name), 'is_valid', None)
        return np.ones(self.n_steps) if series is None else self.per_step(series)

    def emission(self, name: str, component: str | None = None) -> np.ndarray:
        """The rate of emission ``name`` (e.g. 'co2') [ton/day] of a component, or summed over the installations."""
        if component is not None:
            sources = [self.components[component]] if component in self.components else []
        else:
            sources = [c for c in self.asset.components if c.componentType == 'INSTALLATION']
        rates = [self.per_step(c.emissions[name].rate) for c in sources if name in (c.emissions or {})]
        return sum(rates, np.zeros(self.n_steps))

    def variable(self, name: str) -> np.ndarray:
        """A variable of the model, e.g. '$var.gas_export_rate', in each report step."""
        variables = self.model.variables
        return self.per_step(variables.variables[name], variables.periods)


def _set_key(text: str, key: str, value: datetime) -> str:
    """The YAML text with the top-level key set to a date (added if it is not there)."""
    line = f'{key}: {pd.Timestamp(value):%Y-%m-%d %H:%M:%S}'
    if re.search(rf'(?m)^{key}:', text):
        return re.sub(rf'(?m)^{key}:.*$', line, text)
    return f'{line}\n{text}'
