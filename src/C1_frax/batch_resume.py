"""Restore conversion options from a batch's recorded contract."""
import json
import math
from pathlib import Path
import sys

from .contract import UNLIMITED_REPAIR_BUDGET


_COMMON_OPTIONS = (
    'bvh_units', 'bvh_translations', 'foot_contact', 'iterations',
    'initial_iterations', 'allow_local_slowdown', 'repair_budget',
)
_POOL_OPTIONS = _COMMON_OPTIONS + (
    'grounding', 'input_fps', 'up_axis', 'units', 'smplx_python', 'body_models',
)
_MANAGED_OPTIONS = _COMMON_OPTIONS + ('refine_flow', 'ik_block_frames')


def explicit_options(parser):
    """Identify options supplied by the caller, including argparse abbreviations."""
    actions = parser._option_string_actions
    explicit = set()
    for token in sys.argv[1:]:
        if token == '--':
            break
        if not token.startswith('--'):
            continue
        flag = token.split('=', 1)[0]
        action = actions.get(flag)
        if action is None and parser.allow_abbrev:
            matches = [candidate for name, candidate in actions.items() if name.startswith(flag)]
            if len(matches) == 1:
                action = matches[0]
        if action is not None:
            explicit.add(action.dest)
    return explicit


def recorded_options(output, use_pool):
    if use_pool:
        previous = json.loads((output/'pool_batch.json').read_text())
        options = previous['options']
        if not isinstance(options, dict) or options.keys() - set(_POOL_OPTIONS):
            raise ValueError('Invalid shared-pool conversion options')
        return {**options, 'mode': previous.get('mode', 'refine')}

    previous = json.loads((output/'batch.json').read_text())
    contract = json.loads((output/'conversion_contract.json').read_text())
    options = {name: contract[name] for name in _MANAGED_OPTIONS if name in contract}
    options['mode'] = contract['profile']
    options['segmented'] = previous.get('stage_order') == ['frax_initial', 'frax_repair']
    return options


def restore_batch_options(args, parser, *, use_pool):
    explicit = explicit_options(parser)
    try:
        stored = recorded_options(args.output, use_pool)
        if stored['mode'] not in ('fast', 'refine'):
            raise ValueError('Recorded mode is invalid')
        budget = stored['repair_budget']
        if budget is not None and budget != UNLIMITED_REPAIR_BUDGET:
            if type(budget) not in (int, float) or not math.isfinite(budget) or budget <= 0:
                raise ValueError('Recorded repair budget is invalid')

        for name, value in stored.items():
            current = getattr(args, name)
            if name == 'body_models':
                if value is not None:
                    value = Path(value).expanduser().resolve()
                if current is not None:
                    current = Path(current).expanduser().resolve()
            if name in explicit and current != value:
                flag = ('--no-allow-local-slowdown' if name == 'allow_local_slowdown' and current is False
                        else '--' + name.replace('_', '-'))
                raise ValueError(f'Resume option {flag} differs from recorded value {value!r}')
            setattr(args, name, value)
    except (AttributeError, OSError, KeyError, TypeError, ValueError) as error:
        scheduler = 'shared-pool' if use_pool else 'managed'
        parser.error(f'Cannot restore {scheduler} batch: {error}')
