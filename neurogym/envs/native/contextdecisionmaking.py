from typing import Any, Literal, get_args

import numpy as np

from neurogym.core import TrialEnv
from neurogym.utils import spaces
from neurogym.utils.ngym_random import TruncExp

ModalityMode = Literal['absent', 'categorical', 'graded_relevant', 'graded']
ContextMode = Literal['fixed', 'random']

MODALITY_MODES = get_args(ModalityMode)
CONTEXT_MODES = get_args(ContextMode)

class ContextDecisionMaking(TrialEnv):
    '''
    Context_dependent decision-making task after Mante et al. 2013

    Description

    Args:
    blah
    blah
    blah

    '''

    metadata = {
        'paper_link': 'https://www.nature.com/articles/nature12742',
        'paper_name': 'Context-dependent computation by recurrent dynamics in prefrontal cortex',
        'tags': ['perceptual', 'context dependent', 'two-alternative', 'supervised'],
    }

    def __init__(
            self,
            context_mode: ContextMode = 'random',
            mod1_mode: ModalityMode = 'graded',
            mod2_mode: ModalityMode = 'graded',
            relevant_modality: int = 0,
            dt: int = 100,
            use_expl_context: bool = True,
            dim_ring: int = 2,
            rewards: dict[str, float] | None = None,
            timing: dict[str, int | TruncExp] | None = None,
            sigma: float = 1.0,
            abort: bool = False,
            cohs_graded: tuple[int, ...] = (5, 15, 50),
            cohs_categorical_relevant: tuple[int, ...] = (100,),
            cohs_categorical_irrelevant: tuple[int, ...] = (0, 100),
    ) -> None:
        super().__init__(dt=dt)

        self._check_choice('context_mode', context_mode, CONTEXT_MODES)
        self._check_choice('mod1_mode', mod1_mode, MODALITY_MODES)
        self._check_choice('mod2_mode', mod2_mode, MODALITY_MODES)

        if context_mode == 'random' and not use_expl_context:
            msg = 'When the context is random it must be explicitly signalled'
            raise ValueError(msg)
        if any(c == 0 for c in cohs_categorical_relevant):
            msg = 'Coherences for the relevant modality must not contain 0'
            raise ValueError(msg)

        self.context_mode = context_mode
        self.mod_modes = (mod1_mode, mod2_mode)
        self.dt = dt
        self.use_expl_context = use_expl_context
        self.dim_ring = dim_ring
        self.sigma = sigma / np.sqrt(dt)
        self.cohs_graded = tuple(cohs_graded)
        self.cohs_categorical_relevant = tuple(cohs_categorical_relevant)
        self.cohs_categorical_irrelevant = tuple(cohs_categorical_irrelevant)

        self.set_relevant_modality(relevant_modality)
        self._setup_spaces()

        self.rewards: dict[str, float] = {'abort': -0.1,
                                          'correct': +1.0}
        if rewards:
            self.rewards.update(rewards)

        self.timing: dict[str, int | TruncExp] = {
            'fixation': 300,
            'stimulus': 750,
            'delay': TruncExp(600, 300, 1500),
            'decision': 100,
        }
        if timing:
            self.timing.update(timing)

        self.abort = abort

    @staticmethod
    def _check_choice(name: str, value: str, allowed: tuple[str, ...]) -> None:
        '''
        Check if the inputted parameters are among allowed options.
        '''
        if value not in allowed:
            msg = f'{name} must be one of {allowed}.'
            raise ValueError(msg)

    def set_relevant_modality(self, relevant_modality: int) -> None:
        '''
        Set the relevant modality when the context is fixed,
        assign context pools accordingly.
        '''

        if relevant_modality not in (0, 1):
            msg = 'relevant modality must be 0 or 1'
            raise ValueError(msg)

        # Note to self: revisit the question of number of modalities in relation to number of choices

        self.relevant_modality = relevant_modality

        if self.context_mode == 'random':
            self.contexts = [0,1]
        else:
            self.contexts = [relevant_modality]

        for context in self.contexts:
            if self.mod_modes[context] == 'absent':
                msg = f'Modality {context + 1} can\'t be both absent and relevant'
                raise ValueError(msg)

    def _sample_cohs(self, mode: str, is_relevant: bool) -> int:
        '''
        Samples coherences for each modality based on its mode and relevance.
        '''

        if mode == 'absent':
            pool: tuple[int, ...] = (0,)
        elif mode == 'graded' or (mode == 'graded_relevant' and is_relevant):
            pool = self.cohs_graded
        elif is_relevant: # mode is categorical and modality is relevant
            pool = self.cohs_categorical_relevant
        else:# mode is categorical and modality is irrelevant, or mode is graded-relevant and modality is irrelevant
            pool = self.cohs_categorical_irrelevant

        return int(self.rng.choice(pool))

    def _setup_spaces(self) -> None:
        '''
        Observation and action spaces using ring representation.
        '''

        self.theta = np.linspace(0, 2 * np.pi, self.dim_ring + 1)[:-1]
        self.choices = np.arange(1, self.dim_ring + 1)

        names = {
            'fixation': 0,
            **{f'stim{i + 1}_mod1': 1 + i for i in range(self.dim_ring)},
            **{f'stim{i + 1}_mod2': 1 + self.dim_ring + i for i in range(self.dim_ring)}
        }

        if self.use_expl_context:
            idx = 1 + 2 * self.dim_ring
            names.update({'context1': idx, 'context2': idx +1})

        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(len(names),), dtype=np.float32, name=names)
        self.action_space = spaces.Discrete(
            n = 1 + self.dim_ring,
            name={'fixation': 0, 'choice': list(self.choices)},
        )

    def _new_trial(self, **kwargs: Any) -> dict[str, Any]: # type: ignore[override]
        context = int(kwargs.get('context', self.rng.choice(self.contexts)))
        trial = {
            'ground_truth': int(self.rng.choice(self.choices)),
            'other_choice': int(self.rng.choice(self.choices)),
            'context': context,
            'coh_1': self._sample_cohs(self.mod_modes[0], is_relevant = context == 0),
            'coh_2': self._sample_cohs(self.mod_modes[1], is_relevant = context == 1),
        }

        trial.update(kwargs)
        trial['congruent'] = trial['ground_truth'] == trial['other_choice']

        ground_truth = trial['ground_truth']
        other_choice = trial['other_choice']
        context = trial['context']
        coh_1, coh_2 = trial['coh_1'], trial['coh_2']

        choice_1, choice_2 = ground_truth, other_choice
        if context == 1: #mod2 is relevant
            choice_1, choice_2 = choice_2, choice_1

        periods = ['fixation', 'stimulus', 'delay', 'decision']
        self.add_period(periods)

        self.add_ob(1, period=['fixation', 'stimulus', 'delay'], where='fixation')

        self._set_observations(choice_1, choice_2, coh_1, coh_2)

        if self.use_expl_context:
            self.add_ob(1, where=f'context{trial['context'] + 1}')

        self.set_groundtruth(trial['ground_truth'], 'decision')
        return trial

    def _set_observations(self, choice_1, choice_2, coh_1, coh_2):
        '''
        Set observations for ring representation.
        '''

        stim_theta_1 = self.theta[choice_1 - 1]
        stim_theta_2 = self.theta[choice_2 - 1]

        stim_mod1 = np.cos(self.theta - stim_theta_1) * (coh_1 / 200) + 0.5
        stim_mod2 = np.cos(self.theta - stim_theta_2) * (coh_2 / 200) + 0.5

        for i in range(self.dim_ring):
            self.add_ob(stim_mod1[i], 'stimulus', where=f'stim{i + 1}_mod1')
            self.add_ob(stim_mod2[i], 'stimulus', where=f'stim{i + 1}_mod2')
            self.add_randn(
                0,
                self.sigma,
                period='stimulus',
                where=f'stim{i + 1}_mod1',
            )
            self.add_randn(
                0,
                self.sigma,
                period='stimulus',
                where=f'stim{i + 1}_mod2',
            )

        self.set_ob(0, 'decision')

    def _step(self, action: int) -> tuple:  # type: ignore[override]
        """Execute one timestep within the environment."""
        ob = self.ob_now
        gt = self.gt_now

        new_trial = False
        terminated = False
        truncated = False
        reward = 0.0

        if self.in_period('fixation') and action != 0:
            new_trial = self.abort
            reward = self.rewards['abort']
        elif self.in_period('decision') and action != 0:
            new_trial = True
            if action == gt:
                reward = self.rewards['correct']
                self.performance = 1

        return ob, reward, terminated, truncated, {'new_trial': new_trial, 'gt': gt}
