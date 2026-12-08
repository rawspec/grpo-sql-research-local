"""Run archived GRPO training and record sampled rewards and actual KV-cache reuse."""

from functools import wraps
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import train_grpo

if '--output_dir' not in sys.argv:
    if '-h' in sys.argv or '--help' in sys.argv:
        train_grpo.parse_args()
    raise SystemExit('Supply --output_dir to locate the diagnostic logs.')
run_output = Path(sys.argv[sys.argv.index('--output_dir') + 1]).resolve().parent
run_output.mkdir(parents=True, exist_ok=True)
rollout_path = run_output / 'rollouts.jsonl'
cache_path = run_output / 'cache.json'
cache_stats = {'generate_calls': 0, 'eval_mode_calls': 0, 'calls_with_cache_reuse': 0}
original_enable_cache = train_grpo.enable_cached_rollouts
original_make_rewards = train_grpo.make_reward_funcs

def observe_cache(model):
    original_enable_cache(model)
    generate = model.generate

    @wraps(generate)
    def observed_generate(*args, **kwargs):
        cache_stats['generate_calls'] += 1
        reuse_observed = False
        eval_observed = False

        def observe_forward(_module, _args, forward_kwargs):
            nonlocal reuse_observed, eval_observed
            eval_observed |= not model.training
            past = forward_kwargs.get('past_key_values')
            if past is not None and past.get_seq_length() > 0:
                reuse_observed = True

        handle = model.get_base_model().register_forward_pre_hook(observe_forward, with_kwargs=True)
        try:
            return generate(*args, **kwargs)
        finally:
            handle.remove()
            cache_stats['eval_mode_calls'] += int(eval_observed)
            cache_stats['calls_with_cache_reuse'] += int(reuse_observed)
            cache_path.write_text(json.dumps(cache_stats, indent=2) + '\n', encoding='utf-8')

    model.generate = observed_generate


def observe_rewards(*args, **kwargs):
    rewards = original_make_rewards(*args, **kwargs)

    def wrap_reward(reward):
        @wraps(reward)
        def observed_reward(*args, **kwargs):
            values = reward(*args, **kwargs)
            rows = {
                'reward_name': reward.__name__, 'scores': values,
                'completions': kwargs.get('completions'), 'question': kwargs.get('question'),
                'gold_sql': kwargs.get('gold_sql'),
            }
            with rollout_path.open('a', encoding='utf-8') as output:
                output.write(json.dumps(rows, ensure_ascii=False) + '\n')
            return values

        return observed_reward

    return [wrap_reward(reward) for reward in rewards]


train_grpo.enable_cached_rollouts = observe_cache
train_grpo.make_reward_funcs = observe_rewards
train_grpo.main()
